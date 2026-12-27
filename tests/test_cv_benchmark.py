"""Timing contracts: include input cost and use the slowest distributed rank."""
import json
import sys
from pathlib import Path

import pytest
import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from bench_cv import summarize
from bench_distributed import aggregate
from compare_cv import compare, main as compare_main


@pytest.mark.parametrize('key,left,right', [
    ('mixed_precision', 'no', 'bf16'),
    ('attention_reference', 'math', 'flash'),
    ('attention_configuration', [dict(module='attn', fused=True)], [dict(module='attn', fused=False)]),
    ('local_batch_size', 64, 32),
])
def test_comparison_rejects_different_compute_protocols(tmp_path, monkeypatch, key, left, right):
    paths = [tmp_path/'reference', tmp_path/'candidate']
    for path, backend, value in zip(paths, ('torch', 'jittor'), (left, right)):
        path.mkdir()
        (path/'result.json').write_text(json.dumps(dict(backend=backend, model='resnet50d', **{key: value})))
    output = tmp_path/'comparison.json'
    monkeypatch.setattr(sys, 'argv', ['compare_cv.py', '--reference', str(paths[0]),
                                     '--candidate', str(paths[1]), '--output', str(output)])
    with pytest.raises(ValueError, match=key):
        compare_main()
    assert not output.exists()


def test_cv_steady_and_tail_keep_fetch_cost_and_exclude_only_warmup():
    rows = [dict(total=value / 1000, data=2 / 1000) for value in (900, 10, 20, 30, 40)]
    result = summarize(rows, 1, 64, 2)
    assert result['measured_steps'] == 4
    assert result['steady_mean_ms'] == pytest.approx(25)
    assert result['tail_mean_ms'] == pytest.approx(35)
    assert result['data_wait_mean_ms'] == pytest.approx(2)
    assert result['global_samples_per_second'] == pytest.approx(5120)


def test_distributed_step_uses_maximum_and_preserves_warmup_alignment():
    ranks = [dict(completed=True, local_batch_size=64, records=[dict(total=x) for x in values])
             for values in ((9, .01, .04), (8, .03, .02))]
    result = aggregate(ranks, 1)
    assert result['steady_mean_ms'] == pytest.approx(35)
    assert result['max_rank_mean_ms'] == pytest.approx(25)
    assert result['global_batch_size'] == 128
    assert result['global_samples_per_second'] == pytest.approx(128 / .035)


def test_distributed_profiles_are_excluded_from_latency_and_processed_samples():
    ranks = [dict(completed=True, local_batch_size=16, profile_step=profile,
                  records=[dict(total=value, batch_size=count) for value, count in rows])
             for profile, rows in [(1, [(9, 16), (5, 16), (.02, 8), (8, 16)]),
                                   (3, [(9, 16), (5, 16), (.03, 8), (8, 16)])]]
    result = aggregate(ranks, 1)
    assert result['measured_steps'] == 1
    assert result['excluded_profile_steps'] == [1, 3]
    assert result['steady_mean_ms'] == pytest.approx(30)
    assert result['max_rank_mean_ms'] == pytest.approx(30)
    assert result['global_samples_per_second'] == pytest.approx(16/.03)


def test_distributed_incomplete_or_misaligned_runs_do_not_publish_throughput():
    a = dict(completed=True, records=[dict(total=.01)])
    with pytest.raises(ValueError, match='same number'):
        aggregate([a, dict(completed=True, records=[])], 0)
    with pytest.raises(ValueError, match='same number'):
        aggregate([a, dict(completed=False, records=a['records'])], 0)
    with pytest.raises(ValueError, match='No measured'):
        aggregate([a], 1)


def test_partial_batches_use_the_number_of_processed_samples():
    rows = [dict(total=.01, data=.001, batch_size=32)]
    assert summarize(rows, 0, 64, 2)['global_samples_per_second'] == pytest.approx(6400)
    rank = dict(completed=True, local_batch_size=64, records=rows)
    assert aggregate([rank, rank], 0)['global_samples_per_second'] == pytest.approx(6400)


def test_cv_comparison_rejects_nonfinite_values_and_requires_exact_counters(tmp_path):
    a, b = tmp_path/'a.safetensors', tmp_path/'b.safetensors'
    save_file({'counter': np.array(8, dtype='int64'), 'weight': np.ones(2, dtype='float32')}, str(a))
    save_file({'counter': np.array(9, dtype='int64'), 'weight': np.array([1, np.nan], dtype='float32')}, str(b))
    result = compare(a, b, atol=1, rtol=1)
    assert {entry['name'] for entry in result['failed']} == {'counter', 'weight'}


def test_cv_comparison_rejects_matching_infinities_and_empty_snapshots(tmp_path):
    path = tmp_path/'snapshot.safetensors'
    save_file({'weight': np.array([np.inf], dtype='float32')}, str(path))
    result = compare(path, path)
    assert result['failed'] == [dict(name='weight', max_abs=None)]
    assert result['max_abs'] is None
    save_file({}, str(path))
    with pytest.raises(ValueError, match='Empty CV snapshot'):
        compare(path, path)


def test_cv_comparison_requires_observations_and_finite_losses(tmp_path, monkeypatch):
    output = tmp_path/'comparison.json'
    reference, candidate = tmp_path/'torch', tmp_path/'jittor'
    monkeypatch.setattr(sys, 'argv', ['compare_cv', '--reference', str(reference),
                                     '--candidate', str(candidate), '--output', str(output)])
    for directory in (reference, candidate):
        directory.mkdir()
        receipt = dict(backend=directory.name, completed=True, frozen_unchanged=True,
                       rank=0, world_size=1, fallback=0, records=[])
        (directory/'result.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='nonempty'):
        compare_main()
    for directory in (reference, candidate):
        receipt = json.loads((directory/'result.json').read_text())
        receipt['records'] = [dict(step=0, batch_index=0, learning_rate=.01,
                                   betas=[.9, .999], loss=float('inf'))]
        (directory/'result.json').write_text(json.dumps(receipt))
        save_file({'logits': np.ones((1, 2), dtype='float32'), 'labels': np.array([0])},
                  str(directory/'logits-0.safetensors'))
        for kind in ('grad', 'state'):
            save_file({'weight': np.ones(2, dtype='float32')}, str(directory/f'{kind}-0.safetensors'))
    with pytest.raises(SystemExit) as error:
        compare_main()
    assert error.value.code == 1
    result = json.loads(output.read_text())
    assert not result['passed'] and result['steps'][0]['loss_abs'] is None


@pytest.mark.parametrize('mismatch', [None, 'logits', 'labels'])
def test_cv_comparison_checks_predictions_even_when_loss_matches(tmp_path, monkeypatch, mismatch):
    output = tmp_path/'comparison.json'
    monkeypatch.setattr(sys, 'argv', ['compare_cv', '--reference', str(tmp_path/'torch'),
                                     '--candidate', str(tmp_path/'jittor'), '--output', str(output)])
    for backend in ('torch', 'jittor'):
        directory = tmp_path/backend
        directory.mkdir()
        record = dict(step=0, batch_index=0, learning_rate=.01, betas=[.9, .999], loss=1.)
        receipt = dict(backend=backend, completed=True, frozen_unchanged=True,
                       rank=0, world_size=1, fallback=0, records=[record])
        (directory/'result.json').write_text(json.dumps(receipt))
        for kind in ('grad', 'state'):
            save_file({'weight': np.ones(2, dtype='float32')}, str(directory/f'{kind}-0.safetensors'))
        observations = {'logits': np.array([[1., 2.]], dtype='float32'), 'labels': np.array([0])}
        if backend == 'jittor' and mismatch:
            observations[mismatch] += 1
        save_file(observations, str(directory/'logits-0.safetensors'))
    if mismatch:
        with pytest.raises(SystemExit) as error:
            compare_main()
        assert error.value.code == 1
    else:
        compare_main()
    result = json.loads(output.read_text())
    assert result['passed'] is (mismatch is None)
    expected = [dict(name=mismatch, max_abs=1.)] if mismatch else []
    assert result['steps'][0]['logits']['failed'] == expected


@pytest.mark.parametrize('observations', [
    {'labels': np.array([0])},
    {'logits': np.empty((0, 2)), 'labels': np.empty(0, dtype='int64')},
    {'logits': np.ones((1, 2)), 'labels': np.array([0.])},
])
def test_cv_comparison_rejects_matching_malformed_predictions(tmp_path, observations):
    path = tmp_path/'logits-0.safetensors'
    save_file(observations, str(path))
    with pytest.raises(ValueError, match='logits'):
        compare(path, path, predictions=True)
