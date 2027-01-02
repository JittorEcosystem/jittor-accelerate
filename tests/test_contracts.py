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


def example_record(config):
    return dict(task='examples/nlp_example.py', script='examples/nlp_example.py', backend='jittor',
                device='cpu', world_size=1, precision='no',
                command=['accelerate','launch','--cpu','examples/nlp_example.py'],
                exit_code=0, outcome='passed', upstream_commit=config['commit'],
                library_version=config['version'], script_sha256='0'*64, log_sha256='1'*64,
                log_path='/tmp/example.log', duration_seconds=1.0, hostname='host',
                placement=['cpu'], core_commit=config['core_commit'], fallback_delta=0)


def test_example_evidence_requires_pin_fallback_and_placement(monkeypatch):
    config=verify_sources();results={'runs':[],'comparison':None,'examples':[example_record(config)],'example_comparisons':[]}
    validate(results,config)
    for change in [dict(fallback_delta=1), dict(upstream_commit='0'*40), dict(outcome='failed'), dict(placement=['cuda']), dict(script_sha256='0')]:
        broken=deepcopy(results);broken['examples'][0].update(change)
        with pytest.raises(ValueError):validate(broken,config)


def test_example_state_requires_recorded_execution(monkeypatch):
    from support_matrix import tasks
    config=verify_sources();results={'runs':[],'comparison':None,'examples':[],'example_comparisons':[]}
    task=[item for item in tasks(config)[1:] if item['directory']=='examples/nlp_example.py'][0]
    assert state(task,'CPU',results)=='unverified'
    results['examples']=[example_record(config)]
    assert state(task,'CPU',results)=='verified'
    results['examples'][0]['outcome']='failed';results['examples'][0]['error']='boom'
    assert state(task,'CPU',results)=='blocked'


def patched_record(config):
    record=example_record(config)
    record['framework_patch']=dict(base_commit=config['core_commit'],
        source='https://github.com/Jittor/jittor/pull/18069',
        files=[dict(path='compat/torch/installers/compiler.py',sha256='a'*64,base_sha256='b'*64)],
        manifest_sha256='c'*64)
    return record


def test_declared_patch_records_multiple_sources_and_the_source_commit():
    config=verify_sources();record=example_record(config)
    record['framework_patch']=dict(base_commit=config['core_commit'],
        sources=['https://github.com/Jittor/jittor/pull/18087','https://github.com/Jittor/jittor/pull/18089',
                 'https://github.com/uyzhang/jittor/pull/4'],
        patched_from='be95f87fce45372ca601cfed515b6f00f4c23809',
        files=[dict(path='compat/torch/installers/data.py',sha256='a'*64,base_sha256='b'*64,**{'from':'d'*40}),
               dict(path='compat/torch/fx.py',sha256='e'*64,base_sha256=None,**{'from':'d'*40})],
        manifest_sha256='c'*64)
    results={'runs':[],'comparison':None,'examples':[record],'example_comparisons':[]}
    validate(results,config)
    task=[item for item in tasks(config)[1:] if item['directory']=='examples/nlp_example.py'][0]
    assert state(task,'CPU',results)=='verified'
    for en in (False,True):
        _,ledger=render(config,results,en)
        assert 'https://github.com/Jittor/jittor/pull/18087' in ledger
        assert 'https://github.com/Jittor/jittor/pull/18089' in ledger
        assert 'https://github.com/uyzhang/jittor/pull/4' in ledger
    broken=deepcopy(results);broken['examples'][0]['framework_patch']['patched_from']='xyz'
    with pytest.raises(ValueError):validate(broken,config)
    broken=deepcopy(results);broken['examples'][0]['framework_patch']['sources']=[]
    with pytest.raises(ValueError):validate(broken,config)
    broken=deepcopy(results);broken['examples'][0]['framework_patch']['sources']=['https://example.com/fix']
    with pytest.raises(ValueError):validate(broken,config)
    broken=deepcopy(results);broken['examples'][0]['framework_patch']['files'][0]['base_sha256']='not-a-digest'
    with pytest.raises(ValueError):validate(broken,config)


def test_large_declared_patch_renders_compact_source_note_and_record_note():
    config=verify_sources();record=example_record(config)
    record['note']='stock Zero-2 config on the CPU backend; optional shm op declared out of scope'
    record['framework_patch']=dict(base_commit=config['core_commit'],
        sources=['https://github.com/uyzhang/jittor/pull/1','https://github.com/uyzhang/jittor/pull/4'],
        patched_from='3a4a6e5e8fdf1d183d9e1e8f8eaee55e2c73fd40',
        files=[dict(path='compat/torch/mod%d.py'%index,sha256='a'*64,base_sha256=None)
               for index in range(9)],
        manifest_sha256='c'*64)
    results={'runs':[],'comparison':None,'examples':[record],'example_comparisons':[]}
    validate(results,config)
    for en in (False,True):
        _,ledger=render(config,results,en)
        assert '3a4a6e5e8fdf1d183d9e1e8f8eaee55e2c73fd40' in ledger
        assert '9 files' in ledger or '9 个文件' in ledger
        assert 'stock Zero-2 config on the CPU backend' in ledger


def test_declared_patch_pass_is_verified_with_the_fix_named():
    config=verify_sources();results={'runs':[],'comparison':None,'examples':[patched_record(config)],'example_comparisons':[]}
    validate(results,config)
    task=[item for item in tasks(config)[1:] if item['directory']=='examples/nlp_example.py'][0]
    assert state(task,'CPU',results)=='verified'
    for en in (False,True):
        _,ledger=render(config,results,en)
        assert 'https://github.com/Jittor/jittor/pull/18069' in ledger


def test_historical_patch_stays_bound_to_its_recorded_base_after_repin():
    config=deepcopy(verify_sources())
    record=patched_record(config)
    old=config['core_commit']
    config['core_commit']='f'*40
    config['previous_core_commits']=[old]
    results={'runs':[],'comparison':None,'examples':[record],'example_comparisons':[]}
    validate(results,config)
    record['framework_patch']['base_commit']=config['core_commit']
    with pytest.raises(ValueError,match='different base commit'):
        validate(results,config)


def test_superseded_patch_caveat_clears_after_unpatched_repin():
    config=deepcopy(verify_sources())
    old_record=patched_record(config)
    old=config['core_commit']
    config['core_commit']='f'*40
    config['previous_core_commits']=[old]
    new_record=example_record(config)
    new_record['log_sha256']='2'*64
    results={'runs':[],'comparison':None,'examples':[old_record],'example_comparisons':[]}
    _,ledger_before=render(config,results,True)
    assert 'Bounded by pending Jittor fix' in ledger_before
    results['examples'].append(new_record)
    _,ledger_after=render(config,results,True)
    assert 'Bounded by pending Jittor fix' not in ledger_after
    assert old_record['log_sha256'] in ledger_after and new_record['log_sha256'] in ledger_after


@pytest.mark.parametrize('new_outcome,expected', [('passed', 'verified'), ('failed', 'blocked')])
def test_current_example_supersedes_prior_pin_per_device(new_outcome, expected):
    config = verify_sources()
    current = example_record(config)
    prior = dict(current, core_commit=config['previous_core_commits'][0], log_sha256='2'*64)
    failed = current if new_outcome == 'failed' else prior
    failed.update(outcome='failed', exit_code=1, error='boom')
    task = next(t for t in tasks(config)[1:] if t['directory'] == current['task'])
    results = {'runs': [], 'examples': [prior, dict(current, device='cuda', placement=['cuda']),
                                       dict(current, backend='torch')]}
    assert state(task, 'CPU', results) == ('verified' if new_outcome == 'failed' else 'blocked')
    results['examples'].insert(0, current)
    validate(results, config)
    assert state(task, 'CPU', results) == expected
    results['examples'].append(dict(current))
    with pytest.raises(ValueError, match='Duplicate example'):
        validate(results, config)


def test_example_summary_uses_lock_order_and_keeps_all_run_details():
    config = verify_sources()
    older = example_record(config)
    newer = dict(older, core_commit='a'*40, outcome='failed', exit_code=1, error='boom', log_sha256='2'*64)
    config.update(core_commit='f'*40, previous_core_commits=[newer['core_commit'], older['core_commit']])
    parity = parity_record(dict(config, core_commit=older['core_commit']))
    results = {'runs': [], 'example_parity': [parity]}
    for en in (False, True):
        for runs in ([older, newer], [newer, older]):
            results['examples'] = runs
            _, ledger = render(config, results, en)
            row = next(line for line in ledger.splitlines() if line.startswith('| CPU |'))
            assert ('Blocked' if en else '阻塞') in row
            assert 'Jittor `aaaaaaaaaaaa` 0/1' in row and '`ffffffffffff`' in row
            assert older['core_commit'][:12] not in row
            assert ('per-step parity' if en else '首步数值对拍') not in row
            assert all(run['log_sha256'] in ledger for run in runs)
    config['previous_core_commits'].remove(newer['core_commit'])
    with pytest.raises(ValueError, match='not an approved pin'):
        render(config, results, False)


@pytest.mark.parametrize('change',[dict(base_commit='0'*40),dict(source='https://example.com/fix'),
                                   dict(manifest_sha256='0'),dict(files=[])])
def test_declared_patch_must_be_complete_and_on_the_pinned_base(change):
    config=verify_sources();record=patched_record(config);record['framework_patch'].update(change)
    results={'runs':[],'comparison':None,'examples':[record],'example_comparisons':[]}
    with pytest.raises(ValueError):validate(results,config)


def parity_record(config, task='examples/nlp_example.py'):
    return dict(task=task, device='cpu', backend_pair=['jittor', 'torch'],
                upstream_commit=config['commit'], core_commit=config['core_commit'],
                atol=1e-5, rtol=1e-4, status='passed', parameters=199, input_grad=True,
                batch_sha256='a'*64, init_digest='b'*64,
                candidate_artifact_sha256='c'*64, oracle_artifact_sha256='d'*64,
                observations={'loss': dict(scale=0.7, abs_delta=5.9e-8, within=True),
                              'grad/classifier.weight': dict(scale=1.0, abs_delta=4.7e-7, within=True)},
                max_abs_delta=4.7e-7)


def test_first_step_parity_makes_a_pinned_run_verified():
    config=verify_sources()
    results={'runs':[],'comparison':None,'examples':[example_record(config)],
             'example_comparisons':[],'example_parity':[parity_record(config)]}
    validate(results,config)
    task=[item for item in tasks(config)[1:] if item['directory']=='examples/nlp_example.py'][0]
    assert state(task,'CPU',results)=='verified'
    for en in (False,True):
        _,ledger=render(config,results,en)
        assert ('Per-step parity' if en else '首步数值对拍') in ledger


def test_parity_requires_a_passing_pinned_run_and_declared_tolerance():
    config=verify_sources()
    base={'runs':[],'comparison':None,'examples':[],'example_comparisons':[],'example_parity':[parity_record(config)]}
    with pytest.raises(ValueError):validate(base,config)
    base['examples']=[example_record(config)]
    validate(base,config)
    broken=deepcopy(base);broken['example_parity'][0]['observations']['loss']['abs_delta']=1.0;broken['example_parity'][0]['max_abs_delta']=1.0
    with pytest.raises(ValueError):validate(broken,config)
    broken=deepcopy(base);broken['example_parity'][0]['core_commit']=config['previous_core_commits'][0]
    with pytest.raises(ValueError, match='passing example run'):validate(broken,config)
    broken=deepcopy(base);broken['example_parity'][0]['core_commit']='0'*40
    with pytest.raises(ValueError):validate(broken,config)
    broken=deepcopy(base);broken['example_parity'][0]['input_grad']=False
    with pytest.raises(ValueError):validate(broken,config)


def test_functional_state_parity_verifies_the_config_task():
    config=verify_sources()
    run=example_record(config);run.update(task='examples/config_yaml_templates',
        script='examples/config_yaml_templates/run_me.py',
        command=['accelerate','launch','examples/config_yaml_templates/run_me.py'])
    item=dict(task='examples/config_yaml_templates',device='cpu',backend_pair=['jittor','torch'],
              upstream_commit=config['commit'],core_commit=config['core_commit'],status='passed',
              kind='functional-state',fields=['Device','Num processes'],
              observations={'Device':dict(abs_delta=0.0,within=True),'Num processes':dict(abs_delta=0.0,within=True)},
              candidate_output_sha256='a'*64,oracle_output_sha256='a'*64)
    results={'runs':[],'comparison':None,'examples':[run],'example_comparisons':[],'example_parity':[item]}
    validate(results,config)
    task=[row for row in tasks(config)[1:] if row['directory']=='examples/config_yaml_templates'][0]
    assert state(task,'CPU',results)=='verified'
    for en in (False,True):
        _,ledger=render(config,results,en)
        assert ('Functional parity' if en else '功能对拍') in ledger
    broken=deepcopy(results);broken['example_parity'][0]['observations']['Device']['within']=False
    with pytest.raises(ValueError):validate(broken,config)
    broken=deepcopy(results);broken['example_parity'][0]['oracle_output_sha256']='b'*64
    with pytest.raises(ValueError):validate(broken,config)


def records():
    config=verify_sources();step={'output':[[1.]],'loss':1.,'input_grad':[[1.,2.]],'parameter_grad':{'weight':[[1.,2.]],'bias':[1.]},'parameters':{'weight':[[.2,.3]],'bias':[.1]}}
    candidate=dict(measurement_sha256=measurement_hashes(),core_commit=config['core_commit'],backend='jittor',device='cpu',torch_file='candidate/torch',library_version=config['version'],upstream_commit=config['commit'],runtime_payload_digest=payload_digest(config),batch=1,width=2,dtype='float32',kind='example',case='offline-training',fallback_delta=0,steps=[deepcopy(step) for _ in range(3)],checkpoint_parameters=step['parameters'])
    candidate.update(host='test-host',hardware='test-cpu')
    oracle=deepcopy(candidate);oracle.update(backend='torch',torch_file='native/torch',fallback_delta=None)
    return candidate,oracle


def test_full_numerical_record_passes():
    assert compare(*records())['status']=='passed'


@pytest.mark.parametrize('field', ['host','hardware','gpu_uuid','tf32','device'])
def test_cuda_training_requires_matching_physical_device_and_math(field):
    candidate,oracle=records()
    for record in (candidate,oracle):
        record.update(device='cuda',gpu_uuid='test-gpu',hardware='GPU',tf32=False)
    assert compare(candidate,oracle)['device']=='cuda'
    oracle[field]=True if field=='tf32' else 'different'
    with pytest.raises(ValueError):
        compare(candidate,oracle)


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
    run=dict(backend='jittor',core_commit=verify_sources()['core_commit'],kind='official-tests',exit_code=1,collection_errors=[],collected=['passed','failed'],reports=[dict(nodeid=n,phase=p,outcome='failed' if n=='failed' and p=='call' else 'passed',xfail=False) for n in ['passed','failed'] for p in ['setup','call','teardown']])
    run['device']='cpu'
    assert passed_nodes(run)==['passed']
    assert state({'id':'unit-tests'},'CPU',{'runs':[run]})=='partial'
    assert state({'id':'unit-tests'},'CUDA',{'runs':[run]})=='unverified'
    run['device']='cuda'
    assert state({'id':'unit-tests'},'CUDA',{'runs':[run]})=='partial'
    assert state({'id':'unit-tests'},'CPU',{'runs':[run]})=='unverified'
    assert state({'id':'unit-tests'},'CUDA',{'runs':[run]},current_core='f'*40)=='unverified'
    run['backend']='torch'
    assert state({'id':'unit-tests'},'CUDA',{'runs':[run]})=='unverified'


def test_recorded_framework_identity_cannot_be_relabelled():
    config=verify_sources();results=json.loads((ROOT/'support/results.json').read_text())
    candidate=next(r for r in results['runs'] if r['backend']=='jittor')
    candidate['core_commit']='not-the-pinned-framework'
    with pytest.raises(ValueError):validate(results,config)


@pytest.mark.parametrize('corruption',['missing-oracle','gpu','measurement','phase','exit','tolerance','observations','history'])
def test_official_evidence_is_paired_and_pin_scoped(corruption):
    config=verify_sources()
    results=json.loads((ROOT/'support/results.json').read_text())
    candidate=next(run for run in results['runs'] if run['backend']=='jittor' and run['device']=='cuda')
    if corruption=='missing-oracle':
        results['runs']=[run for run in results['runs'] if not (run['backend']=='torch' and run['device']=='cuda')]
    elif corruption=='gpu':candidate['gpu_uuid']='another-device'
    elif corruption=='measurement':candidate['measurement_sha256']={}
    elif corruption=='phase':candidate['reports'].pop()
    elif corruption=='exit':candidate['exit_code']=2
    elif corruption=='tolerance':results['offline_comparisons']['cuda']['rtol']=0.01
    elif corruption=='observations':results['offline_comparisons']['cpu']['scalar_observations']-=1
    else:results['official_history'][0]['runs'][0]['core_commit']=config['core_commit']
    with pytest.raises(ValueError):validate(results,config)


@pytest.mark.parametrize('field',['raw_sha256','max_abs_error','median_ms','first_ms'])
def test_offline_timing_rejects_missing_measurements(field):
    results=json.loads((ROOT/'support/results.json').read_text())
    del results['offline_comparisons']['cpu']['timing']['torch_compile'][field]
    with pytest.raises(ValueError,match='timing'):
        validate(results,verify_sources())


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
        cuda_tasks = {r['task'] for r in results['examples'] if r['device'] == 'cuda' and r['backend'] == 'jittor'}
        assert all((state(row, 'CUDA', results) != 'unverified') == (row['directory'] in cuda_tasks)
                   for row in tasks(config)[1:])


def test_support_page_shows_accelerator_columns_from_the_same_state():
    config=verify_sources();results=json.loads((ROOT/'support/results.json').read_text())
    labels={'verified':('已验证','Verified'),'blocked':('阻塞','Blocked'),
            'partial':('部分验证','Partially verified'),'unverified':('未验证','Unverified')}
    for en in (False,True):
        support,_=render(config,results,en)
        header=('| Task | NVIDIA / CUDA | AMD / ROCm | Ascend |' if en
                else '| 任务 | NVIDIA / CUDA | AMD / ROCm | Ascend |')
        assert header in support
        for row in tasks(config):
            title=row['en' if en else 'zh']
            line=next(item for item in support.splitlines() if item.startswith('| [') and title in item)
            cells=[cell.strip() for cell in line.strip('|').split('|')]
            assert len(cells)==4
            for index,device in enumerate(('CUDA','ROCm','Ascend'),start=1):
                label=labels[state(row,device,results)][1 if en else 0]
                assert '['+label+']' in cells[index]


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
    from support_matrix import example_runs
    for task in tasks(config)[1:]:
        section=ledger.split('<a id="'+task['id']+'"></a>')[1].split('<a id="',1)[0]
        assert ('| CPU |' in section)==bool(example_runs(task,'CPU',results))
    assert '| CPU |' in ledger.split('<a id="'+tasks(config)[1]['id']+'"></a>')[0]


def test_module_level_pipeline_examples_are_included():
    config=verify_sources()
    examples=set(config['examples'])
    assert {'examples/config_yaml_templates/run_me.py','examples/inference/pippy/llama.py',
            'examples/inference/distributed/phi2.py'} <= examples
    pipeline=next(t for t in tasks(config) if t.get('directory')=='examples/inference/pippy')
    assert len(pipeline['paths'])==4
