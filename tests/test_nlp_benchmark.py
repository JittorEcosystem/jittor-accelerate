import sys
from pathlib import Path

import pytest
import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from bench_nlp import select_indices, summarize_steps, steps_per_rank
from compare_nlp import check_gradient_names, compare_files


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
    save_file({'weight': data['weight']}, str(b))
    with pytest.raises(ValueError, match='Tensor names differ'):
        compare_files(a, b, 1e-4, 1e-3)
