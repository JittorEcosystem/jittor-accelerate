#!/usr/bin/env python3
"""Generate task support and readable validation records in both languages."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from runtime import ROOT, verify_sources, measurement_hashes, payload_digest


EVIDENCE_DEVICES = ('CPU', 'CUDA', 'ROCm', 'Ascend')
DISPLAY_DEVICES = ('CUDA', 'ROCm', 'Ascend')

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


def validate(results,config):
    for run in results['runs']:
        if run['upstream_commit']!=config['commit'] or run['library_version']!=config['version']:raise ValueError('Stale runtime evidence')
        if run.get('measurement_sha256')!=measurement_hashes():raise ValueError('Stale measurement code')
        if run['runtime_payload_digest']!=payload_digest(config):raise ValueError('Runtime source mismatch')
        if run['device']!='cpu' or run['backend'] not in ['jittor','torch']:raise ValueError('Unknown runtime identity')
        if run['backend']=='jittor' and (run.get('fallback_delta')!=0 or run.get('core_commit')!=config['core_commit']):raise ValueError('Framework identity or fallback evidence missing')
        if run['selected']!=config['official_nodes']:raise ValueError('Official selection differs')
        if any(run['test_source_sha256'].get(n.split('::')[0])!=config['files'][n.split('::')[0]] for n in run['selected']):raise ValueError('Official test source differs')
        if len(run.get('raw_sha256',''))!=64:raise ValueError('Raw evidence hash missing')
    comp=results.get('comparison')
    if comp:
        if comp['status']!='passed' or comp['device']!='cpu' or comp['upstream_commit']!=config['commit'] or comp['level']!='L3':raise ValueError('Invalid comparison')
        if set(comp['input_sha256'])!={'candidate','oracle'} or comp['scalar_observations']<=0:raise ValueError('Incomplete comparison')


def state(task,device,results):
    if device!='CPU':return 'unverified'
    if task['id']=='unit-tests':
        candidates=[r for r in results['runs'] if r['backend']=='jittor' and r['kind']=='official-tests']
        if any(passed_nodes(r) for r in candidates):return 'partial'
        if candidates:return 'blocked'
    return 'unverified'


def render(config,results,en):
    validate(results,config);items=tasks(config);suffix='.en' if en else '';states={'unverified':'Unverified' if en else '未验证','partial':'Partially verified' if en else '部分验证','blocked':'Blocked' if en else '阻塞'}
    support=[('# Function and device support' if en else '# 功能与芯片支持'),'','[中文](support.md) · [English](support.en.md)','',('Click a device status for tested configurations and results. Ordered by recommended implementation priority; complete the tasks above first.' if en else '点击芯片状态查看已测配置与结果。按建议实施优先级排序，优先完成上方任务。'),'',(f'[Testing](testing{suffix}.md) · [Validation](validation{suffix}.md) · [Official examples](upstream-guide{suffix}.md)' if en else '[测试验收](testing.md) · [验证记录](validation.md) · [官方示例](upstream-guide.md)'),'',('| Task | NVIDIA / CUDA | AMD / ROCm | Ascend |' if en else '| 任务 | NVIDIA / CUDA | AMD / ROCm | Ascend |'),'|---|---|---|---|']
    validation=[('# Validation records' if en else '# 验证记录'),'','[中文](validation.md) · [English](validation.en.md)','',('Ordered by recommended implementation priority; complete the tasks above first.' if en else '按建议实施优先级排序，优先完成上方任务。'),'',(f'[Support](support{suffix}.md) · [Acceptance criteria](testing{suffix}.md#acceptance-criteria)' if en else '[功能支持](support.md) · [验收标准](testing.md#acceptance-criteria)'),'']
    for task in items:
        title=task['en' if en else 'zh'];url=f'testing{suffix}.md' if task['url']=='testing' else task['url'];support.append('| ['+title+']('+url+') | '+' | '.join('['+states[state(task,d,results)]+'](validation'+suffix+'.md#'+task['id']+')' for d in DISPLAY_DEVICES)+' |')
        validation += ['<a id="'+task['id']+'"></a>','',f'## {title}','',('| Device | Selected scope | Result | Evidence | Not covered |' if en else '| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |'),'|---|---|---|---|---|']
        for d in EVIDENCE_DEVICES:
            if d=='CPU' and (task['id']!='unit-tests' or not any(run.get('device')=='cpu' and run.get('kind')=='official-tests' for run in results['runs'])):
                continue
            status=state(task,d,results);scope='—';evidence='—';uncovered='Other configurations' if en else '其他配置'
            if d=='CPU' and task['id']=='unit-tests':
                runs=[r for r in results['runs'] if r['kind']=='official-tests'];scope=f"{len(config['official_nodes'])} selected official nodes" if en else f"{len(config['official_nodes'])} 个官方节点";evidence='; '.join(r['backend']+': '+str(len(passed_nodes(r)))+'/'+str(len(r['collected']))+(' passed' if en else ' 通过') for r in runs) or '—';uncovered='Remaining official tests and distributed workers' if en else '其余官方测试及分布式 worker'
            elif d!='CPU':uncovered='Hardware execution pending' if en else '待目标硬件执行'
            validation.append(f'| {d} | {scope} | {states[status]} | {evidence} | {uncovered} |')
        if task['id']=='unit-tests':
            validation += ['',('Selected nodes: ' if en else '选定节点：')+', '.join('`'+p+'`' for p in task['paths']),'']
        else:
            validation += ['', '['+('Official example' if en else '官方示例')+']('+url+')', '']
        if task['id']=='unit-tests' and results.get('limitations'):
            for item in results['limitations']:
                validation += ['- `'+item['node']+'`: ['+item['en' if en else 'zh']+']('+item['url']+')']
            validation += ['']
    if results.get('comparison'):
        c=results['comparison']
        validation += ['<a id="offline-training"></a>', '', ('## Local training comparison' if en else '## 本地训练对拍'), '',
                       '[examples/offline_training.py](../examples/offline_training.py)', '',
                       ('| Device | Selected configuration | Result | Evidence | Not covered |' if en else '| 芯片 | 选定配置 | 结果 | 证据 | 未覆盖 |'), '|---|---|---|---|---|',
                       f"| CPU | float32, batch={c['batch']}, width={c['width']}, 3 steps | "+('Partially verified' if en else '部分验证')+f" | L3; max abs error={c['max_abs_error']:.3g}; atol={c['atol']}, rtol={c['rtol']} | "+('Distributed execution and other sizes/dtypes' if en else '分布式执行及其他规模/精度')+' |', '']
    validation+=['<a id="execution-results"></a>','',('## Execution evidence' if en else '## 执行证据'),'']
    for r in results['runs']:
        validation += [f"- {r['backend']} CPU: {len(passed_nodes(r))}/{len(r['collected'])} "+('official nodes passed' if en else '官方节点通过')+f"; upstream {config['version']}; framework {r['torch_version']}; {r['hardware']}; SHA256 `{r['raw_sha256']}`."]
        for report in r['reports']:
            if report['outcome']=='failed' and report['nodeid'] not in {item['node'] for item in results.get('limitations',[])}:
                validation += ['  - `'+report['nodeid']+'`: '+report.get('error','Failed')]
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
