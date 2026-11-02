"""Evidence, source and documentation contracts without importing runtimes."""
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from runtime import verify_sources, external_output, measurement_hashes, payload_digest
from support_matrix import render, passed_nodes, state, tasks, validate
from compare import compare


def test_sources_and_generated_pages():
    config=verify_sources();results=json.loads((ROOT/'support/results.json').read_text())
    for en in [False,True]:
        for kind,text in zip(['support','validation'],render(config,results,en)):
            assert text==(ROOT/('docs/'+kind+('.en' if en else '')+'.md')).read_text()


def test_test_suite_first_and_unique_task_anchors():
    rows=tasks(verify_sources());assert rows[0]['id']=='unit-tests'
    assert len({r['id'] for r in rows})==len(rows)
    assert all(r['paths'] for r in rows)


def test_no_hardware_claim_from_cpu_or_empty_records():
    results={'runs':[],'comparison':None}
    for task in tasks(verify_sources()):
        for device in ['CPU','CUDA','ROCm','Ascend']:assert state(task,device,results)=='unverified'


@pytest.mark.parametrize('phase',['setup','call','teardown'])
@pytest.mark.parametrize('outcome',['failed','skipped'])
def test_negative_phase_cannot_pass(phase,outcome):
    run={'exit_code':0,'collection_errors':[],'collected':['node'],'reports':[{'nodeid':'node','phase':p,'outcome':'passed','xfail':False} for p in ['setup','call','teardown']]}
    assert passed_nodes(run)==['node']
    next(r for r in run['reports'] if r['phase']==phase)['outcome']=outcome
    assert passed_nodes(run)==[]


def test_xfail_and_collection_errors_cannot_pass():
    run={'exit_code':0,'collection_errors':['broken'],'collected':['node'],'reports':[]}
    assert passed_nodes(run)==[]
    run.update(collection_errors=[],reports=[dict(nodeid='node',phase=p,outcome='passed',xfail=True) for p in ['setup','call','teardown']])
    assert passed_nodes(run)==[]


def test_reject_internal_and_existing_outputs(tmp_path):
    with pytest.raises(ValueError):external_output(ROOT/'result.json')
    path=tmp_path/'existing';path.write_text('x')
    with pytest.raises(ValueError):external_output(path)
    assert external_output(tmp_path/'new')==tmp_path/'new'


def test_bilingual_local_links_and_anchors():
    for p in [*ROOT.glob('README*.md'),*(ROOT/'docs').glob('*.md')]:
        peer=p.with_name(p.name.replace('.en.md','.md')) if p.name.endswith('.en.md') else p.with_name(p.stem+'.en.md')
        assert peer.exists()
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' in link:continue
            name,_,anchor=link.partition('#');target=p.parent/name if name else p
            assert target.exists(),(p,link)
            if anchor:assert 'id="'+anchor+'"' in target.read_text(),(p,link)


def records():
    config=verify_sources();step={'output':[[1.]],'loss':1.,'input_grad':[[1.,2.]],'parameter_grad':{'weight':[[1.,2.]],'bias':[1.]},'parameters':{'weight':[[.2,.3]],'bias':[.1]}}
    candidate=dict(measurement_sha256=measurement_hashes(),core_commit=config['core_commit'],backend='jittor',device='cpu',torch_file='candidate/torch',library_version=config['version'],upstream_commit=config['commit'],runtime_payload_digest=payload_digest(config),batch=1,width=2,dtype='float32',kind='example',case='offline-training',fallback_delta=0,steps=[deepcopy(step) for _ in range(3)],checkpoint_parameters=step['parameters'])
    oracle=deepcopy(candidate);oracle.update(backend='torch',torch_file='native/torch',fallback_delta=None)
    return candidate,oracle


def test_full_numerical_record_passes():
    assert compare(*records())['status']=='passed'


@pytest.mark.parametrize('corruption',['self_oracle','gradient','nan','fallback','version','missing_step','missing_parameter'])
def test_numerical_record_rejects_invalid_evidence(corruption):
    c,o=records()
    if corruption=='self_oracle':o['backend']='jittor'
    elif corruption=='gradient':c['steps'][0]['input_grad'][0][0]+=1
    elif corruption=='nan':c['steps'][0]['loss']=float('nan')
    elif corruption=='fallback':c['fallback_delta']=1
    elif corruption=='version':c['upstream_commit']='wrong'
    elif corruption=='missing_step':c['steps'].pop()
    else:del c['steps'][0]['parameter_grad']['bias']
    with pytest.raises(ValueError):compare(c,o)


def test_mixed_suite_preserves_passes_and_failure():
    run=dict(backend='jittor',kind='official-tests',exit_code=1,collection_errors=[],collected=['passed','failed'],reports=[dict(nodeid=n,phase=p,outcome='failed' if n=='failed' and p=='call' else 'passed',xfail=False) for n in ['passed','failed'] for p in ['setup','call','teardown']])
    assert passed_nodes(run)==['passed']
    assert state({'id':'unit-tests'},'CPU',{'runs':[run]})=='partial'
    run['backend']='torch'
    assert state({'id':'unit-tests'},'CPU',{'runs':[run]})=='unverified'


def test_recorded_framework_identity_cannot_be_relabelled():
    config=verify_sources();results=json.loads((ROOT/'support/results.json').read_text())
    candidate=next(r for r in results['runs'] if r['backend']=='jittor')
    candidate['core_commit']='not-the-pinned-framework'
    with pytest.raises(ValueError):validate(results,config)
