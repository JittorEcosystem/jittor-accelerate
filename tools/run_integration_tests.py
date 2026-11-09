"""Execute migrated training/scaler contracts in a selected runtime and device."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path

from runtime import ROOT, external_output, initialize
from run_upstream_tests import Records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('torch', 'jittor'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = external_output(args.output)
    os.environ.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
                      JITTOR_TEST_DEVICES=args.device, JITTOR_REQUIRE_ACCELERATE='1')
    torch, identity = initialize(args.backend, args.device)
    identity['cuda_launch_blocking'] = os.environ.get('CUDA_LAUNCH_BLOCKING', '0')
    paths = sorted((ROOT / 'tools/validation').glob('test_*.py'))
    if not paths:
        raise RuntimeError('no integration tests selected')
    identity['test_sources_sha256'] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    context = nullcontext()
    before = None
    if args.backend == 'jittor':
        import jittor
        before = int(jittor.core.backend_fallback_count())
        context = jittor.runtime.scope(use_cuda=int(args.device == 'cuda'), backend_fallback='error')
    import pytest
    records = Records()
    with context:
        result = int(pytest.main(['-q', '-c', str(ROOT / 'pyproject.toml'),
                                 *map(str, paths)], plugins=[records]))
    after = int(jittor.core.backend_fallback_count()) if before is not None else None
    if before is not None and after != before:
        result = 1
    calls = [row for row in records.reports if row['phase'] == 'call']
    if not any(row['outcome'] == 'passed' for row in calls):
        result = 1
    identity.update(kind='integration-tests', exit_code=result,
                    fallback_before=before, fallback_after=after,
                    collected=records.collected, reports=records.reports,
                    collection_errors=records.collection_errors)
    output.write_text(json.dumps(identity, indent=2)+'\n')
    return result


if __name__ == '__main__':
    raise SystemExit(main())
