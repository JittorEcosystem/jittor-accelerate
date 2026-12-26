"""Example launches retain the caller's selected CUDA toolkit."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools'))
import example_runtime


def test_cuda_example_preserves_explicit_toolkit_configuration(tmp_path, monkeypatch):
    toolkit = tmp_path / 'cuda-12.8'
    compiler = str(toolkit / 'bin' / 'nvcc')
    libraries = str(toolkit / 'lib64')
    monkeypatch.setenv('CUDA_HOME', str(toolkit))
    monkeypatch.setenv('JT_BUILD_NVCC_PATH', compiler)
    monkeypatch.setenv('LD_LIBRARY_PATH', libraries)
    # Other discoverable installations cannot override an explicit choice.
    monkeypatch.setattr(pathlib.Path, 'is_dir', lambda self: True)
    env = example_runtime.environment('jittor', 'cuda', tmp_path / 'cache', tmp_path / 'report')
    assert env['CUDA_HOME'] == str(toolkit)
    assert env['JT_BUILD_NVCC_PATH'] == compiler
    assert env['LD_LIBRARY_PATH'] == libraries
