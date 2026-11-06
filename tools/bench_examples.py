#!/usr/bin/env python3
"""Measure one official accelerate example on CUDA with per-step timings.

The example itself is executed unchanged from a clean pinned checkout.  A
timer prelude (``tools/bench_step_timer.py``) records synchronization-aware
optimizer-step intervals and the framework identity; this driver records the
subprocess wall time, device placement and fallback count, and writes a JSON
record outside the repository.

Example configurations follow the official scripts:

* ``nlp``   - examples/nlp_example.py, GLUE/MRPC, BERT-base, batch 16, 3 epochs
* ``cv``    - examples/cv_example.py, Oxford-IIIT Pets, ResNet50d, batch 64
* ``pippy`` - examples/inference/pippy/bert.py, BERT-base MLM inference.  The
  example hard-codes a measured batch equal to the number of pipeline ranks
  (2); on the single benchmark GPU the input dimension is capped at the world
  size (1) in both backends so the native pipeline accepts it.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import socket
import subprocess
import time

import example_runtime as er
from runtime import ROOT, external_output


EXAMPLES = {
    'nlp': dict(script='examples/nlp_example.py', batch=16),
    'cv': dict(script='examples/cv_example.py', batch=64),
    'pippy': dict(script='examples/inference/pippy/bert.py', batch=1),
}
DEFAULT_STATE = pathlib.Path.home() / '.local/state/jittor-accelerate'
PIPPY_FIRST = re.compile(r'^Time of first pass:\s*([0-9.eE+-]+)$', re.M)
PIPPY_AVERAGE = re.compile(r'^Average time per batch:\s*([0-9.eE+-]+)$', re.M)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', required=True, choices=['jittor', 'torch'])
    parser.add_argument('--example', required=True, choices=sorted(EXAMPLES))
    parser.add_argument('--python', required=True, help='Interpreter of the backend environment')
    parser.add_argument('--checkout', required=True, help='Clean checkout of the pinned upstream commit')
    parser.add_argument('--output', required=True, help='JSON record outside the repository')
    parser.add_argument('--log', required=True, help='Raw example log outside the repository')
    parser.add_argument('--cache-root', help='Jittor compilation cache (Jittor backend only)')
    parser.add_argument('--data-dir', help='Oxford-IIIT Pets directory for the cv example')
    parser.add_argument('--hf-home', help='HF_HOME override (the pippy checkpoint cache)')
    parser.add_argument('--variant', default='', help='Label for a diagnostic configuration')
    parser.add_argument('--num-workers', type=int, help='Override DataLoader num_workers')
    parser.add_argument('--eager-attention', action='store_true',
                        help='Select transformers eager attention in both backends')
    parser.add_argument('--dynamo', choices=['none', 'default', 'reduce-overhead'], default='none',
                        help='torch.compile mode: native Inductor, or Jittor replay for reduce-overhead')
    parser.add_argument('--dynamo-dynamic', action='store_true',
                        help='Compile with dynamic shapes (--dynamo_use_dynamic)')
    parser.add_argument('--time-data', action='store_true', help='Record per-batch DataLoader wait time')
    parser.add_argument('--warmup', type=int, default=5, help='Step intervals excluded from steady state')
    parser.add_argument('--timeout', type=float, default=7200)
    parser.add_argument('--slurm-job-id', default=os.environ.get('SLURM_JOB_ID', ''))
    parser.add_argument('--gpu', default=os.environ.get('CUDA_VISIBLE_DEVICES', ''))
    parser.add_argument('--env', action='append', default=[], help='KEY=VALUE for the example process')
    return parser.parse_args()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(args, report_dir):
    state = pathlib.Path(os.environ.get('STATE', DEFAULT_STATE))
    shim = state / 'shim'
    extra = [shim] if args.backend == 'jittor' and shim.is_dir() else []
    env = er.environment(args.backend, 'cuda', args.cache_root or state / 'jittor-bench',
                         report_dir, extra_paths=extra)
    env['PYTHONUNBUFFERED'] = '1'
    # The shim fabricates unknown torch submodules on import probes, so
    # accelerate would otherwise detect torch_xla and place the run on XLA.
    env['USE_TORCH_XLA'] = '0'
    if args.backend == 'jittor':
        env['JT_CUDA_KERNEL_MATH'] = 'strict'
    env['NVIDIA_TF32_OVERRIDE'] = '0'
    if args.example == 'pippy':
        # One process still needs a default process group for the native
        # torch pipeline; the compatibility shim accepts the same variables.
        env.update(LOCAL_RANK='0', RANK='0', WORLD_SIZE='1',
                   MASTER_ADDR='127.0.0.1', MASTER_PORT=str(free_port()))
    if args.hf_home:
        env['HF_HOME'] = str(pathlib.Path(args.hf_home).resolve())
    for item in args.env:
        key, separator, value = item.partition('=')
        if not separator or not key:
            raise ValueError('Environment overrides must be KEY=VALUE')
        env[key] = value
    return env


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(('', 0))
        return handle.getsockname()[1]


def script_args(args):
    if args.example == 'nlp':
        return ['--mixed_precision', 'no']
    if args.example == 'cv':
        if not args.data_dir:
            raise ValueError('--data-dir is required for the cv example')
        return ['--data_dir', str(pathlib.Path(args.data_dir).resolve()), '--mixed_precision', 'no']
    return []


def parse_pippy(text):
    first = PIPPY_FIRST.search(text)
    average = PIPPY_AVERAGE.search(text)
    if not first or not average:
        return {}
    first_seconds = float(first.group(1))
    average_seconds = float(average.group(1))
    return {'pippy_first_pass_seconds': first_seconds,
            'pippy_average_batch_seconds': average_seconds,
            'pippy_batches_per_second': 1.0 / average_seconds if average_seconds else None}


def main():
    args = parse_args()
    example = EXAMPLES[args.example]
    checkout = pathlib.Path(args.checkout).resolve()
    _, config = er.checkout_identity(checkout)
    out = external_output(args.output)
    log_path = pathlib.Path(args.log).expanduser().resolve()
    if log_path.exists():
        raise ValueError('Choose a new log path: ' + str(log_path))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir = out.parent / ('reports-' + out.stem)
    prelude = pathlib.Path(__file__).resolve().with_name('bench_step_timer.py')
    script = checkout / example['script']
    bench_out = out.parent / (out.stem + '.timer.json')
    if bench_out.exists():
        raise ValueError('Choose a new output path: ' + str(bench_out))

    env = environment(args, report_dir)
    env.update(BENCH_OUT=str(bench_out), BENCH_EXAMPLE=args.example,
               BENCH_VARIANT=args.variant, BENCH_BACKEND=args.backend,
               BENCH_BATCH=str(example['batch']), BENCH_WARMUP=str(args.warmup))
    if args.time_data:
        env['BENCH_TIME_DATA'] = '1'
    if args.eager_attention:
        env['BENCH_EAGER_ATTENTION'] = '1'
    if args.dynamo != 'none':
        env['BENCH_COMPILE_MODE'] = args.dynamo
    if args.example == 'pippy':
        env['BENCH_PIPPY_SINGLE_RANK'] = '1'
    if args.num_workers is not None:
        env['BENCH_NUM_WORKERS'] = str(args.num_workers)
        env['BENCH_FORCE_NUM_WORKERS'] = '1'

    accelerate = pathlib.Path(args.python).with_name('accelerate')
    dynamo = [] if args.dynamo == 'none' else [
        '--dynamo_backend', 'inductor', '--dynamo_mode', args.dynamo]
    if args.dynamo != 'none' and args.dynamo_dynamic:
        dynamo.append('--dynamo_use_dynamic')
    command = [str(accelerate), 'launch', '--num_processes', '1',
               '--mixed_precision', 'no', *dynamo, str(prelude), str(script), *script_args(args)]
    start = time.perf_counter()
    with open(log_path, 'w') as log:
        try:
            completed = subprocess.run(command, cwd=checkout, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, timeout=args.timeout)
            exit_code = completed.returncode
        except subprocess.TimeoutExpired:
            exit_code = -9
    wall = time.perf_counter() - start
    log_text = log_path.read_text(errors='replace')
    payloads = er.reports(report_dir / 'reports') if (report_dir / 'reports').is_dir() else []
    fallbacks = [item['fallback'] for item in payloads if item.get('fallback') is not None]
    fallback_delta = sum(fallbacks) if fallbacks else (-1 if args.backend == 'jittor' else None)
    placed = er.placement('cuda', log_text, payloads)
    timer = json.loads(bench_out.read_text()) if bench_out.is_file() else {}

    record = {
        'schema': 'jittor-accelerate-bench/1',
        'example': args.example,
        'variant': args.variant,
        'backend': args.backend,
        'device': 'cuda',
        'dynamo': args.dynamo,
        'dynamo_dynamic': args.dynamo_dynamic,
        'script': example['script'],
        'script_sha256': sha256(script),
        'upstream_commit': config['commit'],
        'checkout': str(checkout),
        'hostname': os.uname().nodename,
        'slurm_job_id': args.slurm_job_id,
        'gpu': args.gpu,
        'command': command,
        'environment': {item.partition('=')[0]: item.partition('=')[2]
                        for item in args.env},
        'runtime_environment': {key: env.get(key) for key in (
            'JT_BACKEND', 'JT_USE_CUDA', 'use_cuda', 'JT_CUDA_KERNEL_MATH',
            'JT_USE_PARALLEL_OP_COMPILER', 'JT_BUILD_USE_NCCL', 'JITTOR_HOME',
            'JITTOR_TORCH_SHIM', 'USE_TORCH_XLA', 'OMP_NUM_THREADS',
            'NVIDIA_TF32_OVERRIDE', 'HF_HOME')},
        'exit_code': exit_code,
        'subprocess_wall_seconds': wall,
        'log_path': str(log_path),
        'log_sha256': sha256(log_path),
        'placement': placed,
        'fallback_delta': fallback_delta,
        'reports': payloads,
        'timer': timer,
        'max_memory_allocated': max((item.get('cuda_memory') or 0 for item in payloads), default=0),
    }
    record.update(parse_pippy(log_text))
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    summary = {
        'example': args.example, 'variant': args.variant, 'backend': args.backend,
        'exit_code': exit_code, 'placement': placed, 'fallback_delta': fallback_delta,
        'wall_seconds': round(wall, 3),
        'first_step_seconds': timer.get('first_step_seconds'),
        'median_ms': (timer.get('steady') or {}).get('median_ms'),
        'p90_ms': (timer.get('steady') or {}).get('p90_ms'),
    }
    if 'pippy_average_batch_seconds' in record:
        summary['pippy_average_ms'] = 1000.0 * record['pippy_average_batch_seconds']
    print(json.dumps(summary))
    passed = exit_code == 0 and placed == ['cuda']
    if args.backend == 'jittor' and fallback_delta != 0:
        passed = False
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
