#!/usr/bin/env python3
"""Import validated first-step L2 parity records into the support record."""
import argparse
import fcntl
import hashlib
import json
import pathlib

from runtime import ROOT, verify_sources
from support_matrix import validate
from task_groups import GROUPS


def read(path):
    raw = pathlib.Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parity', required=True)
    parser.add_argument('--task', action='append', required=True, help='Task key covered by the parity probe')
    args = parser.parse_args()
    config = verify_sources()
    record, _ = read(args.parity)
    record['upstream_commit'] = config['commit']
    record.setdefault('core_commit', config['core_commit'])
    record.setdefault('framework_source_commit', record['core_commit'])
    allowed = (config['core_commit'], *config.get('previous_core_commits', []))
    if record['framework_source_commit'] not in allowed or record['core_commit'] != record['framework_source_commit']:
        raise ValueError('Parity framework source is not an approved pin')
    path = ROOT / 'support/results.json'
    with open(path, 'r+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        results = json.load(handle)
        results.setdefault('example_parity', [])
        for task in args.task:
            if task not in GROUPS:
                raise ValueError('Unknown task: ' + task)
            results['example_parity'] = [
                item for item in results['example_parity']
                if (item['task'], item['device']) != (task, record['device'])]
            entry = dict(record)
            entry['task'] = task
            results['example_parity'].append(entry)
        validate(results, config)
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(results, indent=2) + '\n')
        handle.flush()
        fcntl.flock(handle, fcntl.LOCK_UN)
    print('recorded parity for: ' + ', '.join(args.task))


if __name__ == '__main__':
    main()
