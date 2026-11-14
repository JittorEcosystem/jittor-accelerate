"""Timing contracts: include input cost and use the slowest distributed rank."""
import sys
from pathlib import Path

import pytest
import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from bench_cv import summarize
from bench_distributed import aggregate
from compare_cv import compare


@pytest.mark.parametrize('key,left,right', [
    ('mixed_precision', 'no', 'bf16'),
    ('attention_reference', 'math', 'flash'),
])
def test_comparison_rejects_different_compute_protocols(tmp_path, monkeypatch, key, left, right):
    import json
    import compare_cv
    paths = [tmp_path/'reference', tmp_path/'candidate']
    for path, backend, value in zip(paths, ('torch', 'jittor'), (left, right)):
        path.mkdir()
        (path/'result.json').write_text(json.dumps(dict(backend=backend, model='resnet50d', **{key: value})))
    output = tmp_path/'comparison.json'
    monkeypatch.setattr(sys, 'argv', ['compare_cv.py', '--reference', str(paths[0]),
                                     '--candidate', str(paths[1]), '--output', str(output)])
    with pytest.raises(ValueError, match=key):
        compare_cv.main()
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
