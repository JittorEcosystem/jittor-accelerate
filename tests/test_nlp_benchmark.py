import sys
from pathlib import Path

import pytest
import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from bench_nlp import select_indices
from compare_nlp import compare_files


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
