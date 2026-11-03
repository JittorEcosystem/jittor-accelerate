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


def test_official_tasks_use_real_sources_and_cover_every_script():
    config=verify_sources();rows=tasks(config)[1:]
    assigned=[path for row in rows for path in row['paths']]
    assert sorted(assigned)==sorted(config['examples'])
    assert len(assigned)==len(set(assigned))
    for row in rows:
        key=row['directory']
        if key in config['examples']:
            assert '/blob/' in row['url'] and key in row['paths']
        else:
            assert '/tree/' in row['url'] and all(path.startswith(key+'/') for path in row['paths'])
    groups={row['directory']:row['paths'] for row in rows}
    assert len(groups['examples/by_feature/gradient_accumulation.py'])==3
    assert len(groups['examples/nlp_example.py'])==2
    assert 'examples/by_feature/checkpointing.py' in groups
    changed=dict(config,examples=config['examples']+['examples/by_feature/new_algorithm.py'])
    with pytest.raises(ValueError,match='classification'):
        tasks(changed)


def test_template_three_links_and_preserved_cpu_comparison():
    config=verify_sources();results=json.loads((ROOT/'support/results.json').read_text())
    for en in (False,True):
        support,ledger=render(config,results,en)
        links=re.findall(r'validation(?:\.en)?\.md#([^)]*)',support)
        anchors=re.findall(r'<a id="([^"]+)"></a>',ledger)
        assert len(links)==3*len(tasks(config)) and set(links)<=set(anchors)
        assert 'offline-training' not in support and 'id="offline-training"' in ledger
        assert 'L3; max abs error=' in ledger
        for item in results.get('limitations',[]):
            assert item['node'] in ledger
        for node in config['official_nodes']:
            assert node in ledger
        assert all(state(row,'CPU',results)=='unverified' for row in tasks(config)[1:])


def test_missing_or_invented_task_names_fail(monkeypatch):
    original=Path.read_text
    def missing(path,*args,**kwargs):
        value=original(path,*args,**kwargs)
        if path==ROOT/'support/tasks.json':
            names=json.loads(value);names.pop(next(iter(names)));return json.dumps(names)
        return value
    monkeypatch.setattr(Path,'read_text',missing)
    with pytest.raises(ValueError,match='exactly cover'):
        tasks(verify_sources())


@pytest.mark.parametrize('en',[False,True])
def test_example_sections_omit_empty_cpu_rows(en):
    config=verify_sources();results=json.loads((ROOT/'support/results.json').read_text())
    _,ledger=render(config,results,en)
    for task in tasks(config)[1:]:
        section=ledger.split('<a id="'+task['id']+'"></a>')[1].split('<a id="',1)[0]
        assert '| CPU |' not in section
    assert '| CPU |' in ledger.split('<a id="'+tasks(config)[1]['id']+'"></a>')[0]


def test_module_level_pipeline_examples_are_included():
    config=verify_sources()
    examples=set(config['examples'])
    assert {'examples/config_yaml_templates/run_me.py','examples/inference/pippy/llama.py',
            'examples/inference/distributed/phi2.py'} <= examples
    pipeline=next(t for t in tasks(config) if t.get('directory')=='examples/inference/pippy')
    assert len(pipeline['paths'])==4
