#!/usr/bin/env python3
"""Run pinned official tests with their original collection configuration."""
import argparse
import json
import os
from pathlib import Path
from contextlib import nullcontext

from runtime import ROOT, external_output, initialize, verify_sources


class Records:
    def __init__(self):
        self.reports = []
        self.collected = []
        self.collection_errors = []

    def pytest_collection_finish(self, session):
        self.collected = [item.nodeid for item in session.items]

    def pytest_collectreport(self, report):
        if report.failed:
            self.collection_errors.append(str(report.longrepr))

    def pytest_runtest_logreport(self, report):
        self.reports.append(dict(nodeid=report.nodeid, phase=report.when, outcome=report.outcome, xfail=bool(getattr(report, 'wasxfail', False)), detail=str(report.longrepr) if report.failed else ''))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', required=True, choices=['jittor','torch'])
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--node', action='append', help='Pinned official node; repeat to select several')
    args = parser.parse_args()
    out = external_output(args.output)
    config = verify_sources()
    nodes = args.node or config['official_nodes']
    for node in nodes:
        if node.split('::')[0] not in config['files'] or not node.split('::')[0].endswith('.py'):
            raise ValueError('Node must belong to the locked official snapshot')
    torch, identity = initialize(args.backend, args.device)
    from accelerate.test_utils import torch_device
    if torch.device(torch_device).type != args.device:
        raise RuntimeError('Accelerate test device differs from requested device')
    if config['library'] == 'ray':
        import ray
        # Ray wheels omit ray.tests; load its unchanged official fixture package.
        ray.__path__.append(str(ROOT/'upstream/snapshot/python/ray'))
    import pytest
    records = Records()
    context = nullcontext()
    before = 0
    if args.backend == 'jittor':
        import jittor
        context = jittor.runtime.scope(use_cuda=int(args.device == 'cuda'), backend_fallback='error')
        before = int(jittor.core.backend_fallback_count())
    with context:
        result = pytest.main(['-q', '-p', 'pytest_timeout', '-c', str(ROOT/'upstream/snapshot'/config['pytest_config']), '--confcutdir', str(ROOT/'upstream/snapshot'), *[str(ROOT/'upstream/snapshot'/node) for node in nodes]], plugins=[records])
    identity['fallback_delta'] = int(jittor.core.backend_fallback_count())-before if args.backend == 'jittor' else None
    if args.backend == 'jittor' and identity['fallback_delta'] != 0:
        raise RuntimeError('Unexpected backend fallback')
    identity.update(kind='official-tests', selected=nodes, collected=records.collected, reports=records.reports, collection_errors=records.collection_errors, exit_code=int(result), test_source_sha256={n.split('::')[0]:config['files'][n.split('::')[0]] for n in nodes})
    out.write_text(json.dumps(identity, indent=2)+'\n')
    return int(result)


if __name__ == '__main__':
    os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
    raise SystemExit(main())
