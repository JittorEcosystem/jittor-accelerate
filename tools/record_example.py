#!/usr/bin/env python3
"""Import validated official example executions into the maintained support record."""
import argparse
import fcntl
import hashlib
import json
import pathlib
import subprocess

from runtime import ROOT, verify_sources
from support_matrix import validate
from task_groups import GROUPS


def read(path):
    raw = pathlib.Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def verify_run(run, config):
    checkout = pathlib.Path(run.get('checkout', '')).resolve()
    if not (checkout / 'examples').is_dir():
        raise ValueError('Example record must name the pinned checkout')
    head = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if head != config['commit']:
        raise ValueError('Example checkout differs from the pin')
    dirty = subprocess.check_output(['git', '-C', str(checkout), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    if dirty:
        raise ValueError('Example checkout must be clean')
    if run['task'] not in GROUPS or run['script'] not in GROUPS[run['task']]:
        raise ValueError('Example is outside the reviewed task catalog')
    script = (checkout / run['script']).resolve()
    if hashlib.sha256(script.read_bytes()).hexdigest() != run['script_sha256']:
        raise ValueError('Example source differs from the recorded digest')
    log = pathlib.Path(run['log_path']).expanduser().resolve()
    if ROOT in log.parents or log.is_relative_to(ROOT) or not log.is_file():
        raise ValueError('Example log must exist outside the repository')
    if hashlib.sha256(log.read_bytes()).hexdigest() != run['log_sha256']:
        raise ValueError('Example log digest differs from the record')
    if run['backend'] == 'jittor':
        allowed = (config['core_commit'], *config.get('previous_core_commits', []))
        source = run.get('framework_source_commit', run.get('core_commit'))
        if source not in allowed:
            raise ValueError('Example framework source is not an approved pin')
        if run.get('core_commit') != source:
            raise ValueError('Example record names conflicting framework sources')


def key(run):
    return (run['task'], run['script'], run['backend'], run['device'], run['world_size'],
            run['precision'], run.get('repeat', 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', default=[])
    parser.add_argument('--comparison', action='append', default=[])
    args = parser.parse_args()
    if not args.run and not args.comparison:
        parser.error('Provide at least one example run or comparison')
    config = verify_sources()
    path = ROOT / 'support/results.json'
    # Concurrent task runs record independently; serialize the read-modify-write
    # so two executions cannot interleave and corrupt the evidence file.
    with open(path, 'r+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        results = json.load(handle)
        results.setdefault('examples', [])
        results.setdefault('example_comparisons', [])
        for item in args.run:
            run, _ = read(item)
            verify_run(run, config)
            existing = {key(record): index for index, record in enumerate(results['examples'])}
            if key(run) in existing:
                results['examples'][existing[key(run)]] = run
            else:
                results['examples'].append(run)
        for item in args.comparison:
            comparison, _ = read(item)
            results['example_comparisons'] = [record for record in results['example_comparisons']
                                              if (record['task'], record['device']) != (comparison['task'], comparison['device'])]
            results['example_comparisons'].append(comparison)
        validate(results, config)
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(results, indent=2) + '\n')
        handle.flush()
        fcntl.flock(handle, fcntl.LOCK_UN)


if __name__ == '__main__':
    main()
