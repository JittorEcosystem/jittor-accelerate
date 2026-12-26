import hashlib
import json
import sys
from pathlib import Path

import pytest
import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from bench_nlp import main as bench_main, select_indices, summarize_steps, steps_per_rank
from compare_nlp import check_gradient_names, compare_files, main as compare_main
from model_profile import initial_state_digest
from nlp_step_loop import training_step


def test_shared_snapshot_buffers_preserve_preupdate_values_across_shapes():
    from types import SimpleNamespace
    import torch
    assert not hasattr(torch, '_torch_compat_install_context')

    class AliasClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scores = torch.nn.Parameter(torch.tensor([1., 2.]))

        def forward(self, inputs, labels):
            return SimpleNamespace(loss=self.scores.square().sum() / 2,
                                   logits=self.scores.expand(inputs.shape[0], -1))

    model = AliasClassifier()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    buffers = (torch.zeros_like(model.scores),)
    step = training_step(model, optimizer, SimpleNamespace(backward=lambda loss: loss.backward()),
                         tuple(model.parameters()), True, snapshot_buffers=buffers)
    for size in (2, 5, 2, 5):
        before = model.scores.detach().clone()
        loss, gradients, logits = step(inputs=torch.zeros(size, 1), labels=torch.zeros(size, dtype=torch.long))
        torch.testing.assert_close(loss, before.square().sum() / 2)
        assert gradients == ()
        torch.testing.assert_close(buffers[0], before, atol=0, rtol=0)
        torch.testing.assert_close(logits, before.expand(size, -1), atol=0, rtol=0)
        assert buffers[0].data_ptr() != model.scores.data_ptr()
        assert not buffers[0].requires_grad


def test_gradient_coverage_checks_names_even_when_counts_match(tmp_path):
    grad, param = tmp_path/'grad.safetensors', tmp_path/'param.safetensors'
    tensor = np.ones(2, dtype='float32')
    save_file({'weight': tensor}, str(param))
    save_file({'bias': tensor}, str(grad))
    with pytest.raises(ValueError, match='every NLP parameter'):
        check_gradient_names(grad, param)
    check_gradient_names(param, param)
    save_file({}, str(grad))
    with pytest.raises(ValueError, match='every NLP parameter'):
        check_gradient_names(grad, grad)


@pytest.mark.parametrize('options,reason', [
    (['--batch-size', '17'], 'caps --batch-size at 16'),
    (['--parity', '--parity-shared-snapshots'], 'requires step-eager or compiled-step'),
])
def test_official_loop_rejects_unsupported_options_before_launch(tmp_path, monkeypatch, capsys, options, reason):
    output = tmp_path/'run'
    monkeypatch.setattr(sys, 'argv', ['bench_nlp', '--backend', 'torch', '--checkout', str(tmp_path),
                                     '--output', str(output), *options])
    with pytest.raises(SystemExit) as error:
        bench_main()
    assert error.value.code == 2 and reason in capsys.readouterr().err
    assert not output.exists()


def test_exported_nlp_weights_match_their_reuse_in_parity(tmp_path, monkeypatch):
    reference, candidate = tmp_path/'reference', tmp_path/'candidate'
    reference.mkdir()
    candidate.mkdir()
    initial = reference/'initial.safetensors'
    weights = {'weight': np.ones(2, dtype='float32')}
    save_file(weights, str(initial))
    expected = hashlib.sha256(initial.read_bytes()).hexdigest()
    assert initial_state_digest(None, candidate) is None
    for directory, backend, supplied in ((reference, 'torch', None), (candidate, 'jittor', initial)):
        digest = initial_state_digest(supplied, directory)
        assert digest == expected
        receipt = dict(backend=backend, completed=True, parity=True, fallback=0, requested_steps=1,
                       initial_state_sha256=digest, records=[dict(loss=.5, shape=[16, 32], batch_sha256='a'*64)])
        (directory/'result.json').write_text(json.dumps(receipt))
        for kind in ('grad', 'param'):
            save_file(weights, str(directory/f'{kind}-0.safetensors'))
    output = tmp_path/'comparison.json'
    monkeypatch.setattr(sys, 'argv', ['compare_nlp', '--reference', str(reference),
                                     '--candidate', str(candidate), '--output', str(output)])
    assert compare_main() == 0 and json.loads(output.read_text())['passed']
    original = json.loads((candidate/'result.json').read_text())
    for key, value in [('initial_state_sha256', '0'*64), ('rank', 1), ('world_size', 2), ('local_batch_size', 8)]:
        (candidate/'result.json').write_text(json.dumps({**original, key: value}))
        with pytest.raises(ValueError, match=key):
            compare_main()


def test_short_benchmark_covers_lengths_without_repeating_examples():
    lengths = list(range(1, 301))
    selected = select_indices(lengths, 3, 16)
    assert selected == select_indices(lengths, 3, 16)
    assert len(selected) == len(set(selected)) == 48
    for bucket in range(3):
        assert all(bucket * 100 <= index < (bucket + 1) * 100
                   for index in selected[bucket * 16:(bucket + 1) * 16])


def test_short_benchmark_refuses_insufficient_data():
    with pytest.raises(ValueError, match='not enough'):
        select_indices([10] * 47, 3, 16)


@pytest.mark.parametrize('batches,cycles', [(3, 1), (3, 2), (3, 3)])
def test_requested_rank_steps_match_accelerate_drop_last_sharding(batches, cycles):
    torch = pytest.importorskip('torch')
    sampler = pytest.importorskip('accelerate.data_loader').BatchSamplerShard
    raw = torch.utils.data.BatchSampler(
        torch.utils.data.SequentialSampler(range(batches*cycles*16)), 16, True)
    for rank in range(2):
        shard = sampler(raw, num_processes=2, process_index=rank)
        assert steps_per_rank(batches, cycles, 2) == len(shard) == len(list(shard))


def test_long_windows_exclude_warmup_and_profile_and_keep_partial_window():
    rows = [dict(step=i, total=(i + 1) / 1000, loss=1 / (i + 1)) for i in range(9)]
    summary = summarize_steps(rows, warmup_steps=2, profile_step=4, window_steps=4)
    assert summary['measured_steps'] == 6
    assert summary['steady_median_ms'] == pytest.approx(6.5)
    first, last = summary['windows']
    assert (first['first_step'], first['last_step'], first['count']) == (2, 6, 4)
    assert first['median_ms'] == pytest.approx(5)
    assert first['steps_per_second'] == pytest.approx(200)
    assert (last['first_step'], last['last_step'], last['count']) == (7, 8, 2)
    assert last['loss_last'] == rows[-1]['loss']


def test_no_measured_steps_does_not_publish_latency():
    assert summarize_steps([], 0) == dict(measured_steps=0, windows=[], steady_median_ms=None)
    assert summarize_steps([dict(step=0, total=1, loss=1)], 1)['windows'] == []


def test_parity_checks_every_tensor_and_rejects_nonfinite(tmp_path):
    a, b = tmp_path/'a.safetensors', tmp_path/'b.safetensors'
    data = {'weight': np.ones((2, 3), dtype='float32'), 'bias': np.zeros(2, dtype='float32')}
    save_file(data, str(a))
    save_file(dict(data, bias=np.array([0, np.nan], dtype='float32')), str(b))
    result = compare_files(a, b, 1e-4, 1e-3)
    assert result['tensors'] == 2 and result['elements'] == 8
    assert [item['name'] for item in result['failed']] == ['bias']
    assert result['relative_l2'] is None
    save_file({'weight': data['weight']}, str(b))
    with pytest.raises(ValueError, match='Tensor names differ'):
        compare_files(a, b, 1e-4, 1e-3)


def test_error_norms_include_differences_that_pass_pointwise_tolerances(tmp_path):
    a, b = tmp_path/'a.safetensors', tmp_path/'b.safetensors'
    save_file({'x': np.array([3., 4.], dtype='float32'),
               'y': np.array([0.], dtype='float32')}, str(a))
    save_file({'x': np.array([3., 4.5], dtype='float32'),
               'y': np.array([.5], dtype='float32')}, str(b))
    result = compare_files(a, b, 1., 0.)
    assert not result['failed']
    assert result['reference_l2'] == pytest.approx(5.)
    assert result['error_l2'] == pytest.approx(np.sqrt(.5))
    assert result['relative_l2'] == pytest.approx(np.sqrt(.5)/5.)


@pytest.mark.parametrize('device,compiled', [('cpu', False), ('cuda', False), ('cuda', True)])
@pytest.mark.parametrize('parity', [False, True])
def test_nlp_step_observes_forward_logits_and_preupdate_gradients(device, compiled, parity):
    import copy
    from types import SimpleNamespace
    import torch
    assert not hasattr(torch, '_torch_compat_install_context')
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('Independent native Torch CUDA is required')

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 2)

        def forward(self, inputs, labels):
            logits = self.linear(inputs)
            return SimpleNamespace(logits=logits,
                                   loss=torch.nn.functional.cross_entropy(logits, labels))

    torch.manual_seed(73)
    model = Classifier().to(device)
    reference = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.03, capturable=compiled)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=.03)
    accelerator = SimpleNamespace(backward=lambda loss: loss.backward())
    step = training_step(model, optimizer, accelerator, tuple(model.parameters()), parity)
    if compiled:
        step = torch.compile(step, mode='reduce-overhead', dynamic=False)
    for _ in range(4):
        inputs = torch.randn(5, 3, device=device)
        labels = torch.tensor([0, 1, 0, 1, 0], device=device)
        expected = reference(inputs, labels)
        expected.loss.backward()
        gradients = [p.grad.clone() for p in reference.parameters()]
        reference_optimizer.step()
        reference_optimizer.zero_grad()
        if compiled:
            torch.compiler.cudagraph_mark_step_begin()
        loss, observed, logits = step(inputs=inputs, labels=labels)
        torch.testing.assert_close(loss, expected.loss)
        if parity:
            torch.testing.assert_close(logits, expected.logits)
            assert not logits.requires_grad
            for a, b in zip(observed, gradients):
                torch.testing.assert_close(a, b)
            assert not torch.allclose(logits, model(inputs, labels).logits)
        else:
            assert observed == logits == ()
        for a, b in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(a, b, atol=2e-6 if compiled else 0,
                                       rtol=1e-5 if compiled else 0)
