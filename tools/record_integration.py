"""Import local training/scaler protocols without promoting official tasks."""
import argparse
import hashlib
import json
from pathlib import Path

from runtime import ROOT, verify_sources
from support_matrix import validate_integration_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path, nargs='+')
    parser.add_argument('--finding', help='Required when importing a failed diagnostic run')
    args = parser.parse_args()
    incoming = []
    for path in args.evidence:
        raw = path.read_bytes()
        run = json.loads(raw)
        run['raw_sha256'] = hashlib.sha256(raw).hexdigest()
        run['status'] = 'passed' if run.get('exit_code') == 0 else 'failed'
        if run['status'] == 'failed':
            run['finding'] = args.finding
        for key in ('torch_file', 'library_file', 'jittor_file', 'visible_devices'):
            run.pop(key, None)
        for report in run.get('reports', []):
            detail = report.pop('detail', '')
            if report['outcome'] == 'failed':
                report['assertion'] = next((line[1:].strip() for line in reversed(detail.splitlines())
                                            if line.startswith('> ')), '')
                report['error'] = next((line[1:].strip() for line in detail.splitlines()
                                        if line.startswith('E ')), 'Failed')
        incoming.append(run)
    path = ROOT / 'support/results.json'
    results = json.loads(path.read_text())
    def key(run):
        return run['backend'], run['device'], run.get('cuda_launch_blocking', '0')
    replaced = {key(run) for run in incoming}
    results['integration_runs'] = [run for run in results.get('integration_runs', [])
                                   if key(run) not in replaced] + incoming
    validate_integration_runs(results['integration_runs'], verify_sources())
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
