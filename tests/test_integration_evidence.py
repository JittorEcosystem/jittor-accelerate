"""Reject incomplete or misleading local training protocol records."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from runtime import measurement_hashes, payload_digest, verify_sources
from support_matrix import validate_integration_runs


def record():
    config = verify_sources()
    return dict(kind='integration-tests', backend='jittor', device='cpu', hardware='fixture',
        core_commit=config['core_commit'], test_sources_sha256={
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / 'tools/validation').glob('test_*.py')},
        measurement_sha256=measurement_hashes(), upstream_commit=config['commit'],
        runtime_payload_digest=payload_digest(config), raw_sha256='a'*64,
        fallback_before=0, fallback_after=0, collected=['node'], collection_errors=[],
        reports=[dict(nodeid='node', phase=phase, outcome='passed')
                 for phase in ('setup', 'call', 'teardown')], exit_code=0, status='passed')


@pytest.mark.parametrize('mutation', ('phase', 'source', 'fallback', 'empty', 'xfail', 'hidden-failure'))
def test_invalid_protocol_cannot_be_accepted(mutation):
    run = deepcopy(record())
    if mutation == 'phase': run['reports'].pop()
    elif mutation == 'source': run['test_sources_sha256'] = {}
    elif mutation == 'fallback': run['fallback_after'] = 1
    elif mutation == 'empty': run['collected'] = []
    elif mutation == 'xfail': run['reports'][1]['xfail'] = True
    else: run['reports'][1]['outcome'] = 'failed'
    with pytest.raises(ValueError):
        validate_integration_runs([run], verify_sources())


def test_failed_diagnostic_requires_a_finding_and_retains_failure():
    run = record()
    run['reports'][1]['outcome'] = 'failed'
    run.update(exit_code=1, status='failed')
    with pytest.raises(ValueError, match='finding'):
        validate_integration_runs([run], verify_sources())
    run['finding'] = 'Explicit diagnostic; does not grant official support.'
    validate_integration_runs([run], verify_sources())


def test_protocol_pair_requires_same_host_and_selection():
    candidate = dict(record(), host='node')
    oracle = dict(record(), host='node', backend='torch')
    validate_integration_runs([candidate,oracle], verify_sources())
    with pytest.raises(ValueError, match='Physical device'):
        validate_integration_runs([candidate,dict(oracle,host='other')], verify_sources())
    oracle['collected'] = ['other']
    for row in oracle['reports']:
        row['nodeid'] = 'other'
    with pytest.raises(ValueError, match='selection'):
        validate_integration_runs([candidate,oracle], verify_sources())
