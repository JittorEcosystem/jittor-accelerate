#!/usr/bin/env python3
"""Generate task support and readable validation records in both languages."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from runtime import ROOT, lock, verify_sources, measurement_hashes, payload_digest
from compare import check_device


EVIDENCE_DEVICES = ('CPU', 'CUDA', 'ROCm', 'Ascend')
DISPLAY_DEVICES = ('CUDA', 'ROCm', 'Ascend')
EXAMPLE_DEVICES = ('cpu', 'cuda', 'rocm', 'ascend')
OUTCOMES = ('passed', 'failed', 'skipped')
# Fix PRs live either in the upstream repository or in the campaign fork while
# the integration branch is being assembled.
FIX_SOURCE = re.compile(r'^https://github\.com/(?:Jittor|uyzhang)/jittor/pull/\d+$')

def tasks(config):
    from task_groups import GROUPS
    assigned = [path for paths in GROUPS.values() for path in paths]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(config['examples']):
        raise ValueError('Official examples require complete, unique semantic task classification')
    groups = GROUPS
    names=json.loads((ROOT/'support/tasks.json').read_text())
    if set(names)!=set(groups):
        raise ValueError('Task names must exactly cover official example directories')
    result=[dict(id='unit-tests',en='Unit tests',zh='单测',paths=config['official_nodes'],url='testing')]
    for key in names:
        paths=groups[key]
        title=names[key]
        if not isinstance(title,dict) or set(title)!={'zh','en'} or any(not isinstance(v,str) or not v.strip() or len(v)>100 or any(c in v for c in '\n|[]<>') for v in title.values()):
            raise ValueError('Tasks require concise bilingual semantic names')
        result.append(dict(id='task-'+hashlib.sha256(key.encode()).hexdigest()[:12],en=title['en'],zh=title['zh'],paths=paths,directory=key,url=config['upstream']+('/blob/' if key in config['examples'] else '/tree/')+config['commit']+'/'+key))
    return result


def passed_nodes(run):
    if run.get('exit_code') not in (0,1) or run.get('collection_errors') or not run.get('collected'):return []
    return [n for n in run['collected'] if all(any(x['nodeid']==n and x['phase']==p and x['outcome']=='passed' and not x.get('xfail') for x in run['reports']) for p in ('setup','call','teardown'))]


def allowed_core_commits(config):
    """Current pin first, then approved earlier pins in newest-first lock order."""
    return (config['core_commit'], *config.get('previous_core_commits', []))


def record_core_commit(item, config, label):
    source = item.get('framework_source_commit', item.get('core_commit'))
    if source not in allowed_core_commits(config):
        raise ValueError(label + ' framework source is not an approved pin')
    if item.get('core_commit') != source:
        raise ValueError(label + ' names conflicting framework sources')
    return source


def source_note(item, en):
    """Framework source for evidence lines that do not print the full record."""
    commit = item.get('framework_source_commit', item.get('core_commit'))
    if not commit:
        return ''
    return ('; framework source `' if en else '；Jittor 来源 `') + str(commit)[:12] + '`'


def pin_suffix(item, en):
    """Name the repeat index and framework source on every record that has one."""
    parts = []
    if item.get('repeat'):
        parts.append(('run ' if en else '第 ') + str(item['repeat']) + ('' if en else ' 次运行'))
    commit = item.get('framework_source_commit', item.get('core_commit'))
    if commit:
        parts.append(('framework source `' if en else 'Jittor 来源 `') + str(commit)[:12] + '`')
    if not parts:
        return ''
    return (', ' if en else '，') + (', ' if en else '，').join(parts)


def validate_official(results,config,historical=False):
    pairs = {}
    for run in results['runs']:
        if run['upstream_commit']!=config['commit'] or run['library_version']!=config['version']:raise ValueError('Stale runtime evidence')
        if not historical and run.get('measurement_sha256')!=measurement_hashes():raise ValueError('Stale measurement code')
        if run['runtime_payload_digest']!=payload_digest(config):raise ValueError('Runtime source mismatch')
        if run['kind']!='official-tests' or run['device'] not in ('cpu','cuda') or run['backend'] not in ['jittor','torch']:raise ValueError('Unknown runtime identity')
        pair = pairs.setdefault(run['device'], {})
        if run['backend'] in pair:raise ValueError('Duplicate official execution')
        pair[run['backend']] = run
        if run['backend']=='jittor':
            source=record_core_commit(run,config,'Official test')
            if historical and source==config['core_commit']:raise ValueError('Current pin in official history')
            if run.get('fallback_delta')!=0:raise ValueError('Framework identity or fallback evidence missing')
        if run['selected']!=config['official_nodes'] or run['collected']!=run['selected'] or run['collection_errors']:raise ValueError('Official selection differs')
        phases = {}
        for row in run['reports']:
            node = row['nodeid']
            reports = phases.setdefault(node, {})
            if node not in run['collected'] or row['outcome'] not in OUTCOMES or row['phase'] in reports:
                raise ValueError('Invalid official report')
            reports[row['phase']] = row['outcome']
        for node in run['collected']:
            observed = phases.get(node, {})
            expected = {'setup','teardown'}
            if observed.get('setup') == 'passed':
                expected.add('call')
            if set(observed) != expected:
                raise ValueError('Incomplete official phases')
        if run['exit_code'] != int(any(row['outcome']=='failed' for row in run['reports'])):
            raise ValueError('Official outcome mismatch')
        if any(run['test_source_sha256'].get(n.split('::')[0])!=config['files'][n.split('::')[0]] for n in run['selected']):raise ValueError('Official test source differs')
        if not _digest(run.get('raw_sha256')):raise ValueError('Raw evidence hash missing')
    for pair in pairs.values():
        if set(pair)!={'jittor','torch'}:raise ValueError('Incomplete official pair')
        candidate,oracle=pair['jittor'],pair['torch']
        if not candidate.get('measurement_sha256') or candidate['measurement_sha256']!=oracle.get('measurement_sha256'):
            raise ValueError('Inconsistent official measurement identity')
        if not historical:
            check_device(candidate,oracle)
    comp=results.get('comparison')
    if comp:
        if comp['status']!='passed' or comp['device']!='cpu' or comp['upstream_commit']!=config['commit'] or comp['level']!='L3':raise ValueError('Invalid comparison')
        if set(comp['input_sha256'])!={'candidate','oracle'} or comp['scalar_observations']<=0:raise ValueError('Incomplete comparison')
    for device,comp in results.get('offline_comparisons',{}).items():
        if device not in pairs or comp['device']!=device or comp['level']!='L3' or comp['status']!='passed' or comp['upstream_commit']!=config['commit']:
            raise ValueError('Invalid offline comparison')
        run=pairs[device]['jittor']
        check_device(comp,run)
        if record_core_commit(comp,config,'Offline training')!=run['core_commit'] or comp['fallback_delta']!=0:
            raise ValueError('Invalid offline framework identity')
        expected=3*(comp['batch']*(1+comp['width'])+1+2*(comp['width']+1))
        if (comp['dtype']!='float32' or comp['atol']!=1e-6 or comp['rtol']!=1e-5 or comp['scalar_observations']!=expected
                or not _finite(comp['max_abs_error']) or comp['max_abs_error']<0 or set(comp['input_sha256'])!={'candidate','oracle'}
                or not all(_digest(value) for value in comp['input_sha256'].values())):
            raise ValueError('Incomplete offline comparison')
        if 'timing' in comp:
            timing = comp['timing']
            if not _digest(timing.get('runner_sha256')) or any(type(timing.get(key)) is not int or timing[key] <= 0
                    for key in ('warmup_steps','blocks','steps_per_block')):
                raise ValueError('Invalid timing configuration')
            for mode in ('jittor','torch_eager','torch_compile'):
                sample = timing.get(mode,{})
                if not _digest(sample.get('raw_sha256')) or any(not _finite(sample.get(key)) or sample[key] <= 0
                        for key in ('first_ms','median_ms')):
                    raise ValueError('Missing timing evidence')
                if mode != 'jittor' and (not _finite(sample.get('max_abs_error')) or sample['max_abs_error'] < 0):
                    raise ValueError('Missing timing parity')


def validate(results,config):
    validate_integration_runs(results.get('integration_runs', []), config)
    validate_official(results,config)
    for history in results.get('official_history',[]):
        validate_official(history,config,historical=True)
    validate_examples(results,config)
    validate_parity(results,config)


def validate_integration_runs(runs, config):
    """Local protocols retain their own source/device scope and failed findings."""
    expected = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (ROOT / 'tools/validation').glob('test_*.py')}
    pairs = {}
    for run in runs:
        if run.get('kind') != 'integration-tests' or run.get('backend') not in ('jittor', 'torch'):
            raise ValueError('Unknown local protocol runtime')
        if run.get('device') not in ('cpu', 'cuda') or not run.get('hardware'):
            raise ValueError('Missing local protocol device identity')
        pair = pairs.setdefault((run['device'], run.get('cuda_launch_blocking','0')), {})
        if run['backend'] in pair:
            raise ValueError('Duplicate local protocol execution')
        pair[run['backend']] = run
        if run.get('test_sources_sha256') != expected or run.get('measurement_sha256') != measurement_hashes():
            raise ValueError('Stale local protocol source')
        if run.get('upstream_commit') != config['commit'] or run.get('runtime_payload_digest') != payload_digest(config):
            raise ValueError('Stale local protocol upstream')
        if not _digest(run.get('raw_sha256')):
            raise ValueError('Missing raw local protocol evidence')
        if run['backend'] == 'jittor':
            record_core_commit(run, config, 'Local protocol')
            if run.get('fallback_before') != run.get('fallback_after') or run.get('fallback_before') is None:
                raise ValueError('Local protocol fallback evidence missing')
        collected = run.get('collected', [])
        reports = run.get('reports', [])
        if not collected or len(collected) != len(set(collected)) or run.get('collection_errors'):
            raise ValueError('Incomplete local protocol collection')
        failed = False
        for node in collected:
            phases = {row['phase']: row for row in reports if row['nodeid'] == node}
            if set(phases) != {'setup', 'call', 'teardown'}:
                # A fixture skip has setup/teardown but no call.
                if set(phases) != {'setup', 'teardown'} or phases['setup']['outcome'] != 'skipped':
                    raise ValueError('Incomplete local protocol phases')
            if any(row['outcome'] not in OUTCOMES or row.get('xfail') for row in phases.values()):
                raise ValueError('Unknown local protocol outcome')
            failed |= any(row['outcome'] == 'failed' for row in phases.values())
        if run.get('exit_code') != int(failed) or run.get('status') != ('failed' if failed else 'passed'):
            raise ValueError('Local protocol outcome mismatch')
        if failed and not run.get('finding'):
            raise ValueError('Failed local protocol requires an explicit finding')
    for pair in pairs.values():
        if len(pair) == 2:
            check_device(pair['jittor'],pair['torch'])
            if pair['jittor']['collected'] != pair['torch']['collected']:
                raise ValueError('Local protocol selection mismatch')


def example_parity(task, device, results):
    return [item for item in results.get('example_parity', [])
            if item['task'] == task['directory'] and item['device'] == device.lower()
            and item['status'] == 'passed']


def validate_parity(results, config):
    from task_groups import GROUPS
    items = results.get('example_parity', [])
    if not isinstance(items, list):
        raise ValueError('Parity evidence must be a list')
    seen = set()
    for item in items:
        kind = item.get('kind', 'first-step')
        if kind == 'functional-state':
            for key in ('task', 'device', 'backend_pair', 'upstream_commit', 'core_commit', 'status',
                        'kind', 'fields', 'observations', 'candidate_output_sha256', 'oracle_output_sha256'):
                if key not in item:
                    raise ValueError('Missing functional parity field: ' + key)
            if item['task'] not in GROUPS or item['device'] not in EXAMPLE_DEVICES:
                raise ValueError('Parity is outside the reviewed task catalog')
            if item['backend_pair'] != ['jittor', 'torch'] or item['status'] != 'passed':
                raise ValueError('Parity requires independent Jittor and native Torch evidence')
            if item['upstream_commit'] != config['commit']:
                raise ValueError('Parity evidence is stale')
            record_core_commit(item, config, 'Parity')
            if not isinstance(item['fields'], list) or not item['fields'] or len(set(item['fields'])) != len(item['fields']):
                raise ValueError('Functional parity must list distinct fields')
            if set(item['observations']) != set(item['fields']):
                raise ValueError('Functional parity observations must cover the fields')
            for name, values in item['observations'].items():
                if set(values) != {'abs_delta', 'within'} or values['within'] is not True or float(values['abs_delta']) != 0.0:
                    raise ValueError('Functional parity field did not match: ' + name)
            if not _digest(item['candidate_output_sha256']) or item['candidate_output_sha256'] != item['oracle_output_sha256']:
                raise ValueError('Functional parity requires equal output digests')
        elif kind == 'first-step':
            for key in ('task', 'device', 'backend_pair', 'upstream_commit', 'core_commit', 'atol', 'rtol',
                        'status', 'parameters', 'input_grad', 'batch_sha256', 'init_digest',
                        'candidate_artifact_sha256', 'oracle_artifact_sha256', 'observations', 'max_abs_delta'):
                if key not in item:
                    raise ValueError('Missing parity field: ' + key)
            if item['task'] not in GROUPS or item['device'] not in EXAMPLE_DEVICES:
                raise ValueError('Parity is outside the reviewed task catalog')
            if item['backend_pair'] != ['jittor', 'torch'] or item['status'] != 'passed':
                raise ValueError('Parity requires independent Jittor and native Torch evidence')
            if item['upstream_commit'] != config['commit']:
                raise ValueError('Parity evidence is stale')
            record_core_commit(item, config, 'Parity')
            if not _finite(float(item['atol'])) or not _finite(float(item['rtol'])) or item['atol'] <= 0 or item['rtol'] <= 0:
                raise ValueError('Parity requires declared tolerances')
            if not isinstance(item['parameters'], int) or item['parameters'] < 1 or item['input_grad'] is not True:
                raise ValueError('Parity must compare parameters and input gradients')
            for key in ('batch_sha256', 'init_digest', 'candidate_artifact_sha256', 'oracle_artifact_sha256'):
                if not _digest(item[key]):
                    raise ValueError('Parity requires source digests: ' + key)
            if not isinstance(item['observations'], dict) or not item['observations']:
                raise ValueError('Parity requires numeric observations')
            worst = 0.0
            for name, values in item['observations'].items():
                if set(values) != {'scale', 'abs_delta', 'within'}:
                    raise ValueError('Incomplete parity observation: ' + name)
                if not all(_finite(float(values[key])) for key in ('scale', 'abs_delta')):
                    raise ValueError('Invalid parity observation: ' + name)
                if values['within'] is not True:
                    raise ValueError('Parity observation is not within tolerance: ' + name)
                if float(values['abs_delta']) > float(item['atol']) + float(item['rtol']) * max(float(values['scale']), 1e-12):
                    raise ValueError('Parity tolerance exceeded: ' + name)
                worst = max(worst, float(values['abs_delta']))
            if abs(worst - float(item['max_abs_delta'])) > 1e-12:
                raise ValueError('Parity maximum delta is inconsistent')
        else:
            raise ValueError('Unknown parity kind: ' + str(kind))
        passing = example_runs({'directory': item['task']}, item['device'], results)
        if not any(run['core_commit'] == item['core_commit'] and run['outcome'] == 'passed'
                   and not run.get('framework_patch') for run in passing):
            raise ValueError('Parity requires a recorded passing example run at the pinned framework')
        key = (item['task'], item['device'])
        if key in seen:
            raise ValueError('Duplicate parity record')
        seen.add(key)


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def example_runs(task, device, results):
    return [run for run in results.get('examples', [])
            if run['task'] == task['directory'] and run['device'] == device.lower()
            and run['backend'] == 'jittor']


def example_comparisons(task, device, results):
    return [item for item in results.get('example_comparisons', [])
            if item['task'] == task['directory'] and item['device'] == device.lower()]


def example_key(run):
    # Repeating a configuration on a new pin must preserve the prior execution.
    return (run['task'], run['script'], run['backend'], run['device'], run['world_size'],
            run['precision'], run.get('repeat', 0), run.get('core_commit') if run['backend'] == 'jittor' else None)


def validate_examples(results, config):
    from task_groups import GROUPS
    runs = results.get('examples', [])
    comparisons = results.get('example_comparisons', [])
    if not isinstance(runs, list) or not isinstance(comparisons, list):
        raise ValueError('Example evidence must be lists')
    seen = set()
    for run in runs:
        for key in ('task', 'script', 'backend', 'device', 'world_size', 'precision', 'command',
                    'exit_code', 'outcome', 'upstream_commit', 'library_version', 'script_sha256',
                    'log_sha256', 'log_path', 'duration_seconds', 'hostname', 'placement'):
            if key not in run:
                raise ValueError('Missing example field: ' + key)
        if run['task'] not in GROUPS or run['script'] not in GROUPS[run['task']]:
            raise ValueError('Example is outside the reviewed task catalog')
        if run['backend'] not in ('jittor', 'torch') or run['device'] not in EXAMPLE_DEVICES:
            raise ValueError('Unknown example runtime identity')
        if run['outcome'] not in OUTCOMES:
            raise ValueError('Unknown example outcome')
        if run['upstream_commit'] != config['commit'] or run['library_version'] != config['version']:
            raise ValueError('Stale example evidence')
        if not _digest(run['script_sha256']) or not _digest(run['log_sha256']):
            raise ValueError('Example evidence requires source and log digests')
        if run.get('wrapper_sha256') is not None:
            if not isinstance(run.get('wrapper'), str) or not _digest(run['wrapper_sha256']):
                raise ValueError('Example wrapper evidence requires its path and digest')
        if not isinstance(run['command'], list) or not run['command'] or not all(isinstance(item, str) for item in run['command']):
            raise ValueError('Example evidence requires the executed command')
        if run['script'] not in ' '.join(run['command']):
            raise ValueError('Recorded command does not execute the example')
        if not isinstance(run['world_size'], int) or run['world_size'] < 1:
            raise ValueError('Example world size must be positive')
        if not isinstance(run['exit_code'], int) or not isinstance(run['duration_seconds'], (int, float)) or run['duration_seconds'] <= 0:
            raise ValueError('Example evidence requires a real execution')
        if run['outcome'] == 'failed' and not run.get('error'):
            raise ValueError('Failed example requires a recorded error')
        if run['backend'] == 'jittor':
            record_core_commit(run, config, 'Example')
            if not isinstance(run.get('fallback_delta'), int):
                raise ValueError('Example fallback evidence missing')
            if run['outcome'] == 'passed' and run['fallback_delta'] != 0:
                raise ValueError('Passing example requires zero backend fallback')
            patch = run.get('framework_patch')
            if patch is not None:
                for key in ('base_commit', 'files', 'manifest_sha256'):
                    if key not in patch:
                        raise ValueError('Declared framework patch is missing ' + key)
                if patch['base_commit'] != record_core_commit(run, config, 'Patched example'):
                    raise ValueError('Declared framework patch has a different base commit')
                sources = patch.get('sources') or ([patch['source']] if patch.get('source') else [])
                if not isinstance(sources, list) or not sources or not all(
                        isinstance(item, str) and FIX_SOURCE.match(item)
                        for item in sources):
                    raise ValueError('Declared framework patch must name the upstream fix pull requests')
                if 'patched_from' in patch and not re.match(r'^[0-9a-f]{40}$', str(patch['patched_from'])):
                    raise ValueError('Declared framework patch records an invalid source commit')
                if not _digest(patch['manifest_sha256']):
                    raise ValueError('Declared framework patch requires a manifest digest')
                if not isinstance(patch['files'], list) or not patch['files']:
                    raise ValueError('Declared framework patch must list patched files')
                paths = set()
                for item in patch['files']:
                    required = {'path', 'sha256', 'base_sha256'}
                    if not required <= set(item) or set(item) - required - {'from'}:
                        raise ValueError('Declared framework patch file is incomplete')
                    if 'from' in item and not re.match(r'^[0-9a-f]{40}$', str(item['from'])):
                        raise ValueError('Declared framework patch records an invalid file commit')
                    if not item['path'] or item['path'] in paths:
                        raise ValueError('Declared framework patch paths must be unique and non-empty')
                    paths.add(item['path'])
                    if not _digest(item['sha256']) or not (
                            item['base_sha256'] is None or _digest(item['base_sha256'])):
                        raise ValueError('Declared framework patch requires patched digests and a base digest or add marker')
        if run['device'] == 'cpu':
            if run['placement'] != ['cpu']:
                raise ValueError('CPU example must report CPU placement')
        elif run['outcome'] == 'passed' and run['device'] not in run['placement']:
            raise ValueError('Accelerator example must report its device placement')
        key = example_key(run)
        if key in seen:
            raise ValueError('Duplicate example execution record')
        seen.add(key)
    for item in comparisons:
        for key in ('task', 'device', 'backend_pair', 'upstream_commit', 'atol', 'rtol',
                    'status', 'candidate_log_sha256', 'oracle_log_sha256', 'metrics', 'max_abs_delta'):
            if key not in item:
                raise ValueError('Missing comparison field: ' + key)
        if item['backend_pair'] != ['jittor', 'torch'] or item['device'] not in EXAMPLE_DEVICES:
            raise ValueError('Comparison requires independent Jittor and native Torch runs')
        if item['task'] not in GROUPS or item['upstream_commit'] != config['commit']:
            raise ValueError('Comparison is outside the pinned task catalog')
        if item['status'] != 'passed' or not _finite(item['max_abs_delta']):
            raise ValueError('Invalid comparison result')
        for backend, digest in (('jittor', item['candidate_log_sha256']), ('torch', item['oracle_log_sha256'])):
            matching = [run for run in runs if run['task'] == item['task'] and run['device'] == item['device']
                        and run['backend'] == backend and run['log_sha256'] == digest and run['outcome'] == 'passed']
            if not matching:
                raise ValueError('Comparison requires recorded passing runs')
        if not isinstance(item['metrics'], dict) or not item['metrics']:
            raise ValueError('Comparison requires numeric observations')
        for name, values in item['metrics'].items():
            if set(values) != {'candidate', 'oracle', 'abs_delta'}:
                raise ValueError('Incomplete comparison metric: ' + name)
            if not all(_finite(float(values[key])) for key in ('candidate', 'oracle', 'abs_delta')):
                raise ValueError('Invalid comparison metric: ' + name)
            expected = abs(float(values['candidate']) - float(values['oracle']))
            if abs(expected - float(values['abs_delta'])) > 1e-12:
                raise ValueError('Comparison delta is inconsistent: ' + name)
            if expected > item['atol'] + item['rtol'] * abs(float(values['oracle'])):
                raise ValueError('Comparison tolerance exceeded: ' + name)


def task_evidence(task, device, results, config):
    """Return the status and the runs behind it, scoped to one device and pin."""
    if task['id'] == 'unit-tests':
        runs = [r for r in results['runs'] if r['kind'] == 'official-tests' and r['device'] == device.lower()]
        candidates = [r for r in runs if r['backend'] == 'jittor'
                      and r.get('framework_source_commit', r.get('core_commit')) == config['core_commit']]
        if not candidates:
            return 'unverified', []
        return ('partial' if any(passed_nodes(r) for r in candidates) else 'blocked'), runs

    runs = example_runs(task, device, results)
    for pin in allowed_core_commits(config):
        selected = [r for r in runs if r.get('framework_source_commit', r.get('core_commit')) == pin]
        if selected:
            return ('verified' if any(r['outcome'] == 'passed' for r in selected) else 'blocked'), selected
    return 'unverified', []


def state(task, device, results, current_core=None):
    config = lock()
    if current_core is not None:
        config['core_commit'] = current_core
    return task_evidence(task, device, results, config)[0]


def official_summary(run, en):
    skipped = {row['nodeid'] for row in run['reports'] if row['outcome']=='skipped'}
    failed = {row['nodeid'] for row in run['reports'] if row['outcome']=='failed'}
    counts = f"{len(passed_nodes(run))}/{len(run['collected'])}"
    if en:
        return f"{run['backend']}: {counts} passed, {len(skipped)} skipped, {len(failed)} failed"
    return f"{run['backend']}：{counts} 通过，{len(skipped)} 跳过，{len(failed)} 失败"


def render(config,results,en):
    validate(results,config);items=tasks(config);suffix='.en' if en else '';states={'unverified':'Unverified' if en else '未验证','partial':'Partially verified' if en else '部分验证','verified':'Verified' if en else '已验证','blocked':'Blocked' if en else '阻塞'}
    support = [
        '# Function and device support' if en else '# 功能与芯片支持', '',
        '[中文](support.md) · [English](support.en.md)', '',
        ('Tasks are listed by recommended implementation priority. Each example shows the result for the latest Jittor commit tested on each device. Click a status to see the tested Jittor commit and configuration.' if en else
         '任务按建议实施优先级排序。每个示例按设备显示最近实测的 Jittor 提交对应的结果。点击状态查看实测的 Jittor 提交和配置。'), '',
        (f'[Testing](testing{suffix}.md) · [Validation](validation{suffix}.md) · [Official examples](upstream-guide{suffix}.md)' if en else
         '[测试验收](testing.md) · [验证记录](validation.md) · [官方示例](upstream-guide.md)'), '',
        '| Task | NVIDIA / CUDA | AMD / ROCm | Ascend |' if en else '| 任务 | NVIDIA / CUDA | AMD / ROCm | Ascend |',
        '|---|---|---|---|',
    ]
    validation=[('# Validation records' if en else '# 验证记录'),'','[中文](validation.md) · [English](validation.en.md)','',('Ordered by recommended implementation priority; complete the tasks above first.' if en else '按建议实施优先级排序，优先完成上方任务。'),'',(f'[Support](support{suffix}.md) · [Acceptance criteria](testing{suffix}.md#acceptance-criteria)' if en else '[功能支持](support.md) · [验收标准](testing.md#acceptance-criteria)'),'']
    for task in items:
        title = task['en' if en else 'zh']
        url = f'testing{suffix}.md' if task['url'] == 'testing' else task['url']
        selected = {d: task_evidence(task, d, results, config) for d in EVIDENCE_DEVICES}
        cells = [f"[{states[selected[d][0]]}](validation{suffix}.md#{task['id']})" for d in DISPLAY_DEVICES]
        support.append(f"| [{title}]({url}) | " + " | ".join(cells) + " |")
        validation += ['<a id="'+task['id']+'"></a>','',f'## {title}','',('| Device | Selected scope | Result | Evidence | Not covered |' if en else '| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |'),'|---|---|---|---|---|']
        for d, (status, runs) in selected.items():
            if d == 'CPU' and not runs:
                continue
            scope='—';evidence='—';uncovered='Other configurations' if en else '其他配置'
            if task['id']=='unit-tests' and runs:
                scope=f"{len(config['official_nodes'])} selected official nodes" if en else f"{len(config['official_nodes'])} 个官方节点"
                evidence='; '.join(official_summary(run,en) for run in runs)
                uncovered='Remaining official tests and distributed workers' if en else '其余官方测试及分布式 worker'
            elif runs:
                pin = runs[0]['core_commit']
                passed = [r for r in runs if r['outcome'] == 'passed']
                logs = {r['log_sha256'] for r in passed}
                compared = [c for c in example_comparisons(task, d, results) if c['candidate_log_sha256'] in logs]
                scripts=sorted({r['script'] for r in runs});worlds=sorted({r['world_size'] for r in runs});precisions=sorted({r['precision'] for r in runs})
                scope=('; '.join([f"{len(scripts)} official example"+('s' if len(scripts)>1 else '')+f", world_size {','.join(map(str,worlds))}, precision {','.join(precisions)}"] if en else [f"{len(scripts)} 个官方示例，world_size {','.join(map(str,worlds))}，精度 {','.join(precisions)}"]))
                evidence = f"Jittor `{pin[:12]}` {len(passed)}/{len(runs)}" + (' passed' if en else ' 通过')
                if compared:evidence+=('; native Torch max abs delta '+f"{max(item['max_abs_delta'] for item in compared):.3g}" if en else '；原生 Torch 最大绝对误差 '+f"{max(item['max_abs_delta'] for item in compared):.3g}")
                parity = [p for p in example_parity(task, d, results) if p['core_commit'] == pin]
                numeric_parity=[item for item in parity if item.get('kind','first-step')=='first-step']
                functional_parity=[item for item in parity if item.get('kind')=='functional-state']
                if numeric_parity:evidence+=('; per-step parity max abs delta '+f"{max(item['max_abs_delta'] for item in numeric_parity):.3g}" if en else '；首步数值对拍最大绝对误差 '+f"{max(item['max_abs_delta'] for item in numeric_parity):.3g}")
                if functional_parity:evidence+=('; functional parity '+str(sum(len(item['fields']) for item in functional_parity))+' state fields' if en else '；功能对拍 '+str(sum(len(item['fields']) for item in functional_parity))+' 个状态字段')
                if numeric_parity:evidence+=('; epoch accuracy/f1 not compared (different RNG streams)' if en else '；epoch accuracy/f1 未对比（RNG 流不同）')
                uncovered='Other variants and configurations' if en else '其他变体与配置'
                if pin != config['core_commit']:
                    current = config['core_commit'][:12]
                    uncovered = f"Pending rerun on `{current}`" if en else f"待在 `{current}` 复验"
            elif d!='CPU':uncovered='Hardware execution pending' if en else '待目标硬件执行'
            validation.append(f'| {d} | {scope} | {states[status]} | {evidence} | {uncovered} |')
        if task['id']=='unit-tests':
            validation += ['',('Selected nodes: ' if en else '选定节点：')+', '.join('`'+p+'`' for p in task['paths']),'']
            if any(run['device']=='cuda' for run in results['runs']):
                validation += [('CUDA identifies the test environment. Upstream CPU tensors stay on CPU; the CPU-only optimizer test is skipped.' if en else 'CUDA 指测试环境。官方测试显式创建的 CPU 张量仍在 CPU 上；仅限 CPU 的优化器测试跳过。'),'']
        else:
            validation += ['', '['+('Official example' if en else '官方示例')+']('+url+')', '']
            records=[r for r in results.get('examples',[]) if r['task']==task['directory']]
            if records:
                validation += [('Recorded runs:' if en else '执行记录：'), '']
                for r in records:
                    command=' '.join(r['command'])
                    detail=''
                    if r['outcome']!='passed' and r.get('detail'):
                        text=r['detail'].replace('`','').replace('|','/')[:200]
                        detail='; error `'+text+'`'
                    note=''
                    if r.get('note'):
                        text=str(r['note']).replace('`','').replace('|','/')[:400]
                        note=('; note: `'+text+'`') if en else ('；说明：`'+text+'`')
                    validation += [f"- `{r['script']}` ({r['backend']}, {r['device']}, world_size {r['world_size']}, {r['precision']}{pin_suffix(r,en)}): **{r['outcome']}**; {r['duration_seconds']:.1f}s; log `{r['log_sha256']}`{detail}{note}; `{command}`"]
                validation += ['']
            for item in [c for c in results.get('example_comparisons',[]) if c['task']==task['directory']]:
                validation += ['- '+('Native Torch comparison '+item['device']+': max abs delta '+f"{item['max_abs_delta']:.3g}"+f"; atol {item['atol']}, rtol {item['rtol']}" if en else '原生 Torch 对拍 '+item['device']+'：最大绝对误差 '+f"{item['max_abs_delta']:.3g}"+f"；atol {item['atol']}，rtol {item['rtol']}"), '']
            for item in [c for c in results.get('example_parity',[]) if c['task']==task['directory']]:
                if item.get('kind')=='functional-state':
                    validation += ['- '+('Functional parity on '+item['device']+' (Accelerator state from the same launch config): '+str(len(item['fields']))+' fields matched, output digest '+item['candidate_output_sha256'] if en else '功能对拍（'+item['device']+'，同一启动配置的 Accelerator 状态）：'+str(len(item['fields']))+' 个字段一致，输出摘要 '+item['candidate_output_sha256'])+source_note(item,en), '']
                else:
                    validation += ['- '+('Per-step parity on '+item['device']+' (identical weights and batch, '+str(item['parameters'])+' parameter tensors and input gradient): max abs delta '+f"{item['max_abs_delta']:.3g}"+f"; atol {item['atol']}, rtol {item['rtol']}" if en else '首步数值对拍（'+item['device']+'，相同权重与批次，'+str(item['parameters'])+' 个参数梯度及输入梯度）：最大绝对误差 '+f"{item['max_abs_delta']:.3g}"+f"；atol {item['atol']}，rtol {item['rtol']}")+source_note(item,en), '']
            task_parity=[c for c in results.get('example_parity',[]) if c['task']==task['directory']]
            if any(item.get('kind','first-step')=='first-step' for item in task_parity):
                validation += ['- '+('Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.' if en else '说明：两个框架的随机初始化分类头与打乱顺序来自不同的 RNG 流，因此不对 epoch 级 accuracy/f1 做数值对比；上方首步对拍已在声明容差内证明数值等价。'), '']
            patches={}
            compact=[]
            active_runs=[r for _,(_,runs) in selected.items() for r in runs]
            for r in active_runs:
                patch=r.get('framework_patch')
                if patch:
                    sources=[source for source in (patch.get('sources') or [patch.get('source')]) if source]
                    files=[item['path'] for item in patch['files']]
                    if len(files)>8 or len(sources)>3:
                        compact.append((patch,sources,len(files),
                                        sum(1 for item in patch['files'] if item.get('base_sha256') is None)))
                    else:
                        for source in sources:
                            patches.setdefault(source,set()).update(files)
            for source,paths in sorted(patches.items()):
                if en:
                    validation += ['- Bounded by pending Jittor fix '+source+' (patched: '+', '.join(sorted(paths))+'); re-pin and rerun after merge.', '']
                else:
                    validation += ['- 受限：依赖待合并的 Jittor 修复 '+source+'（补丁：'+', '.join(sorted(paths))+'）；合并后需重新固定并重跑。', '']
            for patch,sources,count,added in compact:
                origin=patch.get('patched_from')
                origin_text=('`'+origin+'`') if origin else ('the fork integration head' if en else 'fork 集成分支')
                source_text=', '.join(sources)
                if en:
                    validation += ['- Bounded by the declared Jittor compat patch from '+origin_text+' (sources: '+source_text+'); '
                                   +str(count)+' files ('+str(added)+' added); re-pin and rerun after the upstream integration merges.', '']
                else:
                    validation += ['- 受限：声明式 Jittor compat 补丁，取自 '+origin_text+'（来源：'+source_text+'）；共 '
                                   +str(count)+' 个文件（新增 '+str(added)+' 个）；上游集成合并后需重新固定并重跑。', '']
        if task['id']=='unit-tests' and results.get('limitations'):
            for item in results['limitations']:
                validation += ['- `'+item['node']+'`: ['+item['en' if en else 'zh']+']('+item['url']+')']
            validation += ['']
    if results.get('offline_comparisons'):
        validation += ['<a id="offline-training"></a>', '', ('## Local training comparison' if en else '## 本地训练对拍'), '',
                       '[examples/offline_training.py](../examples/offline_training.py)', '',
                       ('| Device | Selected configuration | Result | Evidence | Not covered |' if en else '| 芯片 | 选定配置 | 结果 | 证据 | 未覆盖 |'), '|---|---|---|---|---|']
        for device,c in results['offline_comparisons'].items():
            validation += [f"| {device.upper()} | float32, batch={c['batch']}, width={c['width']}, 3 steps | "+('Partially verified' if en else '部分验证')+f" | L3; max abs error={c['max_abs_error']:.3g}; atol={c['atol']}, rtol={c['rtol']}; fallback={c['fallback_delta']}; `{c['core_commit'][:12]}` | "+('Distributed execution and other sizes/dtypes' if en else '分布式执行及其他规模/精度')+' |']
        validation += ['']
        for device,comparison in results['offline_comparisons'].items():
            timing=comparison.get('timing')
            if not timing:
                continue
            scope=f"{timing['blocks']} × {timing['steps_per_block']}"
            validation += [(f"{device.upper()}: synchronized steps, {timing['warmup_steps']} warmups, median of {scope} steps. Compilation covers forward and loss only." if en else
                            f"{device.upper()}：逐步同步，预热 {timing['warmup_steps']} 步，取 {scope} 步的分组均值中位数。仅编译前向和损失计算。"), '',
                           ('| Runtime | First step (ms) | Steady (ms/step) | Max abs error vs Jittor |' if en else '| 运行时 | 首步 (ms) | 稳态 (ms/步) | 与 Jittor 的最大绝对误差 |'), '|---|---|---|---|']
            for mode in ('jittor','torch_eager','torch_compile'):
                sample=timing[mode]
                error='—' if mode=='jittor' else f"{sample['max_abs_error']:.3g}"
                validation += [f"| {mode} | {sample['first_ms']:.3f} | {sample['median_ms']:.3f} | {error} |"]
            validation += ['']
    if results.get('integration_runs'):
        validation += ['<a id="training-protocols"></a>', '',
                       ('## Local training and scaler protocols' if en else '## 本地训练与 scaler 协议'), '',
                       ('These local contracts do not grant official example support.' if en else '这些本地契约不授予官方示例支持状态。'), '',
                       ('| Runtime | Device | Passed / skipped / failed | CUDA launch blocking | Framework source | Evidence |' if en else '| 运行时 | 芯片 | 通过 / 跳过 / 失败 | CUDA 同步配置 | 框架来源 | 证据 |'),
                       '|---|---|---|---|---|---|']
        for run in results['integration_runs']:
            counts = {outcome: sum(row['phase'] == 'call' and row['outcome'] == outcome
                                  for row in run['reports']) for outcome in OUTCOMES}
            counts['skipped'] += sum(row['phase'] == 'setup' and row['outcome'] == 'skipped'
                                     for row in run['reports'])
            validation += [f"| {run['backend']} | {run['device']} | {counts['passed']} / {counts['skipped']} / {counts['failed']} | {run.get('cuda_launch_blocking', '0')} | `{run.get('core_commit', 'native')}` | `{run['raw_sha256']}` |"]
        validation += ['']
        for run in results['integration_runs']:
            if run.get('finding'):
                validation += [f"- {run['backend']} {run['device'].upper()}: {run['finding']}"]
                for row in run['reports']:
                    if row['outcome']=='failed':
                        validation += [f"  - `{row['nodeid'].split('::')[-1]}`: `{row.get('assertion','')}` → `{row.get('error','Failed')}`"]
                validation += ['']
    validation+=['<a id="execution-results"></a>','',('## Execution evidence' if en else '## 执行证据'),'']
    for r in results['runs']:
        validation += [f"- {r['device'].upper()} {official_summary(r,en)}; upstream {config['version']}; framework {r['torch_version']} `{r.get('core_commit','native')}`; {r['hardware']} {r.get('gpu_uuid',r['host'])}; SHA256 `{r['raw_sha256']}`."]
        for report in r['reports']:
            if report['outcome']=='failed' and report['nodeid'] not in {item['node'] for item in results.get('limitations',[])}:
                validation += ['  - `'+report['nodeid']+'`: '+report.get('error','Failed')]
    for history in results.get('official_history',[]):
        validation += ['', ('Earlier results (excluded from current status):' if en else '历史结果（不计入当前状态）：'), '']
        for run in history['runs']:
            validation += [f"- {run['device'].upper()} {official_summary(run,en)}; `{run.get('core_commit','native')}`; SHA256 `{run['raw_sha256']}`."]
        for item in history.get('limitations',[]):
            validation += ['- `'+item['node']+'`: ['+item['en' if en else 'zh']+']('+item['url']+')']
    return '\n'.join(support)+'\n','\n'.join(validation)+'\n'


def main():
    p=argparse.ArgumentParser();p.add_argument('--update',action='store_true');a=p.parse_args();config=verify_sources();results=json.loads((ROOT/'support/results.json').read_text())
    for en in [False,True]:
        for kind,text in zip(['support','validation'],render(config,results,en)):
            path=ROOT/('docs/'+kind+('.en' if en else '')+'.md')
            if a.update:path.write_text(text)
            elif not path.exists() or path.read_text()!=text:raise ValueError('Generated document is stale: '+str(path))
    print('Official source hashes, evidence and bilingual pages verified')


if __name__=='__main__':main()
