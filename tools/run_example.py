#!/usr/bin/env python3
"""Execute one pinned official example and capture an auditable evidence record."""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys

import example_runtime as er
from runtime import ROOT, external_output
from task_groups import GROUPS


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', required=True, choices=['jittor', 'torch'])
    parser.add_argument('--device', default='cpu', choices=list(er.DEVICES))
    parser.add_argument('--task', required=True, help='Key in support/tasks.json')
    parser.add_argument('--script', help='Official example path; defaults to the task key')
    parser.add_argument('--checkout', required=True, help='Clean checkout of the pinned upstream commit')
    parser.add_argument('--output', required=True)
    parser.add_argument('--log', required=True)
    parser.add_argument('--cache-root', required=True, help='Jittor cache outside the checkout')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--launcher', default='accelerate', choices=['accelerate', 'python'])
    parser.add_argument('--num-processes', type=int, default=1)
    parser.add_argument('--mixed-precision', default='no')
    parser.add_argument('--launch-arg', action='append', default=[], help='Extra accelerate launch argument')
    parser.add_argument('--manual-launch', action='store_true',
                        help='Do not add automatic device/process launch flags')
    parser.add_argument('--timeout', type=float, default=7200)
    parser.add_argument('--slurm-job-id')
    parser.add_argument('--gpu')
    parser.add_argument('--env', action='append', default=[], help='KEY=VALUE for the example process')
    parser.add_argument('--framework-patch',
                        help='Declared compat patch manifest (Jittor backend only)')
    parser.add_argument('--note',
                        help='Declared scope or limitation stored with the run record')
    parser.add_argument('--repeat', type=int, default=0,
                        help='Repeat index for stability runs of the same configuration')
    parser.add_argument('--wrapper',
                        help='Local prelude script that runs the official example (python launcher only)')
    parser.add_argument('script_args', nargs=argparse.REMAINDER)
    return parser.parse_args()


def main():
    args = parse_args()
    script = args.script or args.task
    if args.task not in GROUPS or script not in GROUPS[args.task]:
        raise ValueError('Task and script must belong to the reviewed official task catalog')
    checkout, config = er.checkout_identity(args.checkout)
    core = er.core_commit() if args.backend == 'jittor' else None
    if core is not None:
        er.require_allowed_core(config, core)
    declared_patch = None
    if args.framework_patch:
        if args.backend != 'jittor':
            raise ValueError('Declared framework patches apply to the Jittor backend only')
        declared_patch = er.patch_manifest(args.framework_patch, config)
    if er.installed_version(args.python, config['library']) != config['version']:
        raise ValueError('Installed upstream library differs from the pin')
    out = external_output(args.output)
    log = pathlib.Path(args.log).expanduser().resolve()
    if log.exists() or ROOT in log.parents or log.is_relative_to(ROOT):
        raise ValueError('Choose a new log path outside the repository')
    report_dir = out.parent / ('reports-' + out.stem)
    if report_dir.exists():
        shutil.rmtree(report_dir)
    env = er.environment(args.backend, args.device, args.cache_root, report_dir,
                         extra_paths=[pathlib.Path.home() / '.local/state/jittor-accelerate/shim']
                         if args.backend == 'jittor' else [])
    overrides = {}
    for item in args.env:
        key, separator, value = item.partition('=')
        if not separator or not key:
            raise ValueError('Environment overrides must be KEY=VALUE')
        overrides[key] = value
    env.update(overrides)
    extra_env = dict(environment=overrides) if overrides else {}
    script_args = list(args.script_args)
    if script_args[:1] == ['--']:
        script_args = script_args[1:]
    wrapper = None
    wrapper_digest = None
    if args.wrapper:
        wrapper = pathlib.Path(args.wrapper).expanduser().resolve()
        if not wrapper.is_file():
            raise ValueError('Missing wrapper prelude: ' + str(wrapper))
        if wrapper.is_relative_to(checkout) or ROOT in wrapper.parents:
            raise ValueError('The wrapper prelude must live outside the pinned checkout')
        wrapper_digest = er.sha256(wrapper)
    if args.launcher == 'accelerate':
        executable = pathlib.Path(args.python).with_name('accelerate')
        command = [str(executable), 'launch']
        if not args.manual_launch:
            if args.device == 'cpu':
                command += ['--cpu']
            elif args.num_processes > 1:
                command += ['--multi_gpu']
        if wrapper is not None:
            command += ['--no_python']
        tail = [str(wrapper), script, *script_args] if wrapper is not None \
            else [script, *script_args]
        command += ['--num_processes', str(args.num_processes),
                    '--mixed_precision', args.mixed_precision, *args.launch_arg,
                    *tail]
    elif wrapper is not None:
        command = [args.python, str(wrapper), script, *script_args]
    else:
        command = [args.python, script, *script_args]
    try:
        exit_code, duration, log = er.execute(command, checkout, env, log, args.timeout)
    except subprocess.TimeoutExpired:
        exit_code, duration = -9, args.timeout
    payloads = er.reports(report_dir / 'reports')
    fallbacks = [payload['fallback'] for payload in payloads if payload.get('fallback') is not None]
    fallback_delta = sum(fallbacks) if fallbacks else (-1 if args.backend == 'jittor' else None)
    extra = dict(slurm_job_id=args.slurm_job_id, gpu=args.gpu,
                 mixed_precision=args.mixed_precision, checkout=str(checkout),
                 note=args.note, **extra_env)
    if args.repeat:
        extra['repeat'] = args.repeat
    if wrapper is not None:
        extra['wrapper'] = str(wrapper)
        extra['wrapper_sha256'] = wrapper_digest
    if declared_patch is not None:
        extra['framework_patch'] = declared_patch
    record = er.record(args.backend, args.device, args.task, script, checkout, config, command,
                       exit_code, duration, log, payloads, fallback_delta, core,
                       args.num_processes, args.mixed_precision, extra)
    out.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({key: record.get(key) for key in ('script', 'backend', 'device', 'world_size',
                                                      'outcome', 'exit_code', 'duration_seconds',
                                                      'fallback_delta', 'placement')}))
    return 0 if record['outcome'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
