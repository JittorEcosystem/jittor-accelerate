#!/usr/bin/env python3
"""Compare independently executed Jittor and native Torch official examples."""
import argparse
import ast
import json
import math
import pathlib
import re

DICT_LINE = re.compile(r"epoch\s+\d+:\s*(\{[^\n]*\})")


def observations(log_path):
    """Numeric end-of-epoch metrics printed by the official example."""
    found = {}
    for match in DICT_LINE.finditer(pathlib.Path(log_path).read_text(errors='replace')):
        try:
            payload = ast.literal_eval(match.group(1))
        except (SyntaxError, ValueError):
            continue
        if isinstance(payload, dict):
            for name, value in payload.items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    found[str(name)] = float(value)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--oracle', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--atol', type=float, default=1e-4)
    parser.add_argument('--rtol', type=float, default=1e-3)
    args = parser.parse_args()
    candidate = json.loads(pathlib.Path(args.candidate).read_text())
    oracle = json.loads(pathlib.Path(args.oracle).read_text())
    for key in ('task', 'script', 'device', 'world_size', 'precision', 'upstream_commit'):
        if candidate[key] != oracle[key]:
            raise ValueError('Configuration mismatch: ' + key)
    if candidate['backend'] != 'jittor' or oracle['backend'] != 'torch':
        raise ValueError('Independent Jittor and native Torch records are required')
    if candidate['outcome'] != 'passed' or oracle['outcome'] != 'passed':
        raise ValueError('Both example executions must pass')
    if candidate.get('fallback_delta') != 0:
        raise ValueError('Jittor example requires zero backend fallback')
    measured = observations(candidate['log_path'])
    reference = observations(oracle['log_path'])
    if not measured or set(measured) != set(reference):
        raise ValueError('Logs do not contain the same end-of-epoch observations')
    metrics = {}
    worst = 0.0
    for name in sorted(measured):
        delta = abs(measured[name] - reference[name])
        if delta > args.atol + args.rtol * abs(reference[name]):
            raise ValueError('Metric tolerance exceeded: ' + name)
        metrics[name] = dict(candidate=measured[name], oracle=reference[name], abs_delta=delta)
        worst = max(worst, delta)
    result = dict(task=candidate['task'], device=candidate['device'], backend_pair=['jittor', 'torch'],
                  upstream_commit=candidate['upstream_commit'], atol=args.atol, rtol=args.rtol,
                  status='passed', candidate_log_sha256=candidate['log_sha256'],
                  oracle_log_sha256=oracle['log_sha256'], metrics=metrics, max_abs_delta=worst)
    output = pathlib.Path(args.output).expanduser().resolve()
    if output.exists():
        raise ValueError('Choose a new comparison output path')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
