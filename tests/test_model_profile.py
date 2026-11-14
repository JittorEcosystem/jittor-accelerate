"""Model changes must preserve matching inputs and deterministic parity probes."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from model_profile import (disable_stochastic_layers, install_compiled_features,
                           install_tokenizer_selection, numerical_model_options)


@pytest.mark.parametrize('family', ['gpt2', 't5'])
def test_numerical_probe_disables_functional_and_module_dropout(family):
    torch = pytest.importorskip('torch')
    if not str(getattr(torch._C, '__file__', '')).endswith(('.so', '.pyd', '.dylib')):
        pytest.skip('independent native Torch is required for this model contract')
    transformers = pytest.importorskip('transformers')
    if family == 'gpt2':
        config = transformers.GPT2Config(vocab_size=32, n_positions=8, n_embd=16,
                                         n_layer=1, n_head=2, num_labels=2,
                                         pad_token_id=0, eos_token_id=1,
                                         resid_pdrop=.5, embd_pdrop=.5, attn_pdrop=.5,
                                         use_cache=False)
    else:
        config = transformers.T5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=32,
                                      num_layers=1, num_decoder_layers=1, num_heads=2,
                                      num_labels=2, pad_token_id=0, eos_token_id=1,
                                      decoder_start_token_id=0, dropout_rate=.5, use_cache=False)
    for name, value in numerical_model_options(config).items():
        setattr(config, name, value)
    # Probability overrides must preserve architecture and classifier settings.
    assert config.vocab_size == 32 and config.num_labels == 2
    model = transformers.AutoModelForSequenceClassification.from_config(config).train()
    disable_stochastic_layers(model, torch)
    x = torch.tensor([[2, 3, 1], [4, 5, 1]])
    a = model(input_ids=x, labels=torch.tensor([0, 1]))
    b = model(input_ids=x, labels=torch.tensor([0, 1]))
    torch.testing.assert_close(a.logits, b.logits, rtol=0, atol=0)
    a.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_selected_tokenizer_keeps_pretrained_vocabulary_and_replaces_official_name():
    class Tokenizer:
        eos_token = '<eos>'
        eos_token_id = 7
        model_input_names = ['input_ids', 'attention_mask']

        def __init__(self):
            self._pad_token = None

        @property
        def pad_token_id(self):
            return 7 if self._pad_token == self.eos_token else None

        @property
        def pad_token(self):
            return self._pad_token

        @pad_token.setter
        def pad_token(self, value):
            self._pad_token = value

    calls = []

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls.append((name, kwargs))
            return Tokenizer()

    observations = install_tokenizer_selection(AutoTokenizer, 'selected-decoder', 'fixed-sha')
    tokenizer = AutoTokenizer.from_pretrained('bert-base-cased', use_fast=True)
    assert calls == [('selected-decoder', dict(revision='fixed-sha', use_fast=True))]
    assert tokenizer.pad_token == '<eos>' and tokenizer.pad_token_id == 7
    assert observations[0]['model_input_names'] == ['input_ids', 'attention_mask']


def test_model_without_padding_or_eos_is_rejected_before_training():
    class NoPadding:
        pad_token_id = eos_token_id = None

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return NoPadding()

    install_tokenizer_selection(AutoTokenizer, 'missing-padding')
    with pytest.raises(ValueError, match='neither padding nor EOS'):
        AutoTokenizer.from_pretrained('bert-base-cased')


def test_vit_feature_wrapper_forwards_mask_and_keeps_head_trainable():
    torch = pytest.importorskip('torch')
    if not str(getattr(torch._C, '__file__', '')).endswith(('.so', '.pyd', '.dylib')):
        pytest.skip('independent native Torch is required for this model contract')
    timm = pytest.importorskip('timm')
    from types import SimpleNamespace

    calls, compilations = [], []

    def compile_method(method, **options):
        compilations.append(options)

        def run(*args, **kwargs):
            calls.append(kwargs)
            return method(*args, **kwargs)
        return run

    backend = SimpleNamespace(compile=compile_method, no_grad=torch.no_grad,
                              compiler=SimpleNamespace(cudagraph_mark_step_begin=lambda: None))
    model = timm.create_model('vit_tiny_patch16_224', pretrained=False, img_size=32, num_classes=3)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.get_classifier().parameters():
        parameter.requires_grad_(True)
    runners = install_compiled_features(model, backend)
    inputs = torch.randn(2, 3, 32, 32)
    model.train()
    output = model(inputs, attn_mask=None)
    assert output.shape == (2, 3) and output.requires_grad
    output.sum().backward()
    assert model.get_classifier().weight.grad is not None
    assert all(p.grad is None for name, p in model.named_parameters() if not name.startswith('head.'))
    model.eval()
    assert model(inputs, attn_mask=None).shape == (2, 3)
    model.train()
    model(inputs, attn_mask=None)
    assert len(compilations) == len(runners) == 2
    assert all('attn_mask' in kwargs and kwargs['attn_mask'] is None for kwargs in calls)
