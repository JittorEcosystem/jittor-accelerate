"""Whole-step compilation boundaries retain the original training semantics."""
import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from cv_training_step import advance_scheduler, native_schedule_tensors, training_step


def test_logits_snapshot_preserves_an_output_alias_before_parameter_update():
    from types import SimpleNamespace
    import torch
    assert not hasattr(torch, '_torch_compat_install_context')

    class BiasOnly(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scores = torch.nn.Parameter(torch.tensor([.1, .2, .3]))

        def forward(self, inputs):
            return self.scores.expand(inputs.shape[0], -1)

    model = BiasOnly()
    optimizer = torch.optim.SGD(model.parameters(), lr=.2)
    accelerator = SimpleNamespace(backward=lambda loss: loss.backward())
    inputs = torch.zeros(2, 1)
    expected = model(inputs).detach().clone()
    step = training_step(model, optimizer, accelerator, torch, snapshot=True, return_logits=True)
    _, gradients, logits = step(inputs, torch.tensor([0, 1]))
    torch.testing.assert_close(logits, expected, atol=0, rtol=0)
    assert not logits.requires_grad and len(gradients) == 1
    assert not torch.equal(logits, model(inputs))


def test_step_snapshots_preupdate_gradients_and_preserves_frozen_backbone():
    import torch
    assert not hasattr(torch, '_torch_compat_install_context')
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(4, 5), torch.nn.BatchNorm1d(5), torch.nn.Linear(5, 3))
    for parameter in model[0].parameters():
        parameter.requires_grad_(False)
    reference = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0012)
    reference_optimizer = torch.optim.Adam(reference.parameters(), lr=.0012)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.03, total_steps=12)
    reference_scheduler = torch.optim.lr_scheduler.OneCycleLR(reference_optimizer, max_lr=.03, total_steps=12)
    class Accelerator:
        @staticmethod
        def backward(loss):
            loss.backward()
    step = training_step(model, optimizer, Accelerator(), torch, snapshot=True)
    frozen = [p.detach().clone() for p in model[0].parameters()]
    for index in range(8):
        x = torch.randn(6, 4); y = torch.tensor([0, 1, 2, 0, 1, 2])
        expected = torch.nn.functional.cross_entropy(reference(x), y)
        expected.backward()
        gradients = [p.grad.clone() for p in reference.parameters() if p.requires_grad]
        reference_optimizer.step(); reference_optimizer.zero_grad(); reference_scheduler.step()
        loss, observed = step(x, y); scheduler.step()
        torch.testing.assert_close(loss, expected)
        for a, b in zip(observed, gradients):
            torch.testing.assert_close(a, b)
        assert all(p.grad is None for p in model.parameters())
        for a, b in zip(model.state_dict().values(), reference.state_dict().values()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert optimizer.param_groups[0]['lr'] == reference_optimizer.param_groups[0]['lr']
        assert optimizer.param_groups[0]['betas'] == reference_optimizer.param_groups[0]['betas']
    for before, after in zip(frozen, model[0].parameters()):
        torch.testing.assert_close(before, after, atol=0, rtol=0)


def test_native_cuda_schedule_tensors_preserve_adam_trajectory():
    import torch
    assert not hasattr(torch, '_torch_compat_install_context')
    if not torch.cuda.is_available():
        pytest.skip('Independent native Torch CUDA is required')
    torch.manual_seed(17)
    model = torch.nn.Linear(4, 3, device='cuda')
    reference = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0012)
    reference_optimizer = torch.optim.Adam(reference.parameters(), lr=.0012)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.03, total_steps=12)
    reference_scheduler = torch.optim.lr_scheduler.OneCycleLR(reference_optimizer, max_lr=.03, total_steps=12)
    handles = native_schedule_tensors(optimizer, torch, torch.device('cuda'))
    assert handles
    for _ in range(12):
        x = torch.randn(6, 4, device='cuda')
        y = torch.tensor([0, 1, 2, 0, 1, 2], device='cuda')
        for network, update in ((model, optimizer), (reference, reference_optimizer)):
            torch.nn.functional.cross_entropy(network(x), y).backward()
            update.step()
            update.zero_grad()
        advance_scheduler(scheduler, handles)
        reference_scheduler.step()
        group, ordinary = optimizer.param_groups[0], reference_optimizer.param_groups[0]
        assert group['lr'] is handles[0][1]
        assert float(group['lr']) == pytest.approx(ordinary['lr'], abs=1e-15)
        assert tuple(map(float, group['betas'])) == pytest.approx(ordinary['betas'], abs=1e-15)
        for a, b in zip(model.parameters(), reference.parameters()):
            assert a.device.type == b.device.type == 'cuda'
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
