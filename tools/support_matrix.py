#!/usr/bin/env python3
"""Generate task support and readable validation records in both languages."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from runtime import ROOT, verify_sources, measurement_hashes, payload_digest


def tasks(config):
    groups = {}
    for path in config['examples']:
        p=Path(path)
        if config['library']=='accelerate':
            if p.parent.as_posix()=='examples':
                name=p.stem.removeprefix('complete_');key='examples/'+name
            else:key=p.parent.as_posix()+'/'+p.stem
            key=key.replace('automatic_gradient_accumulation','gradient_accumulation')
        else:
            if '/examples/' in path:
                base,tail=path.split('/examples/',1);parts=Path(tail).parts
                key=base+'/examples/'+(parts[0] if len(parts)>1 else p.stem)
            else:key=p.parent.as_posix()+'/'+p.stem
        groups.setdefault(key,[]).append(path)
    result=[dict(id='unit-tests',en='Unit tests',zh='单测',paths=config['official_nodes'],url='testing'),dict(id='offline-training',en='Offline training' if config['library']=='accelerate' else 'Training and checkpoint',zh='离线训练' if config['library']=='accelerate' else '训练与 checkpoint',paths=['examples/offline_training.py'],url='../examples/offline_training.py')]
    for key,paths in sorted(groups.items()):
        title=key.split('/')[-1].replace('_',' ').replace('-',' ')
        topic=next((x for x in ['data','train','tune','serve','rllib','collective'] if x in key.split('/')),'Accelerate')
        label=f'{topic.title()} · {title}'
        link=paths[0] if len(paths)==1 else key
        result.append(dict(id='task-'+hashlib.sha256(key.encode()).hexdigest()[:12],en=label,zh={'data':'数据','train':'训练','tune':'调参','serve':'服务','rllib':'强化学习','collective':'集合通信','Accelerate':'加速训练'}[topic]+' · '+title,paths=paths,url=config['upstream']+('/blob/' if link in paths else '/tree/')+config['commit']+'/'+link))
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
    if task['id']=='offline-training' and results.get('comparison'):return 'partial'
    return 'unverified'


def render(config,results,en):
    validate(results,config);items=tasks(config);suffix='.en' if en else '';states={'unverified':'Unverified' if en else '未验证','partial':'Partially verified' if en else '部分验证','blocked':'Blocked' if en else '阻塞'}
    support=[('# Function and device support' if en else '# 功能与芯片支持'),'','[中文](support.md)' if en else '[English](support.en.md)','',('Each row is a test suite or task. Select a device status for the tested configuration.' if en else '每行对应单测或一项任务。点击芯片状态查看实测配置。'),'',(f'[Testing](testing{suffix}.md) · [Validation](validation{suffix}.md) · [Official examples](upstream-guide{suffix}.md)' if en else '[测试验收](testing.md) · [验证记录](validation.md) · [官方示例](upstream-guide.md)'),'',('| Task | CPU | CUDA | ROCm | Ascend |' if en else '| 任务 | CPU | CUDA | ROCm | Ascend |'),'|---|---|---|---|---|']
    validation=[('# Validation records' if en else '# 验证记录'),'','[中文](validation.md)' if en else '[English](validation.en.md)','',(f'[Support](support{suffix}.md) · [Acceptance criteria](testing{suffix}.md#acceptance-criteria)' if en else '[功能支持](support.md) · [验收标准](testing.md#acceptance-criteria)'),'']
    for task in items:
        title=task['en' if en else 'zh'];url=f'testing{suffix}.md' if task['url']=='testing' else task['url'];support.append('| ['+title+']('+url+') | '+' | '.join('['+states[state(task,d,results)]+'](validation'+suffix+'.md#'+task['id']+')' for d in ['CPU','CUDA','ROCm','Ascend'])+' |')
        validation += ['<a id="'+task['id']+'"></a>','',f'## {title}','',('| Device | Selected scope | Result | Evidence | Not covered |' if en else '| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |'),'|---|---|---|---|---|']
        for d in ['CPU','CUDA','ROCm','Ascend']:
            status=state(task,d,results);scope='—';evidence='—';uncovered='Other configurations' if en else '其他配置'
            if d=='CPU' and task['id']=='unit-tests':
                runs=[r for r in results['runs'] if r['kind']=='official-tests'];scope=f"{len(config['official_nodes'])} selected official nodes" if en else f"{len(config['official_nodes'])} 个官方节点";evidence='; '.join(r['backend']+': '+str(len(passed_nodes(r)))+'/'+str(len(r['collected']))+(' passed' if en else ' 通过') for r in runs) or '—';uncovered='Remaining official tests and distributed workers' if en else '其余官方测试及分布式 worker'
            elif d=='CPU' and task['id']=='offline-training' and results.get('comparison'):
                c=results['comparison'];scope=f"float32, batch={c['batch']}, width={c['width']}, 3 steps";evidence=f"L3; max abs error={c['max_abs_error']:.3g}; atol={c['atol']}, rtol={c['rtol']}";uncovered='Distributed execution and other sizes/dtypes' if en else '分布式执行及其他规模/精度'
            elif d!='CPU':uncovered='Hardware execution pending' if en else '待目标硬件执行'
            validation.append(f'| {d} | {scope} | {states[status]} | {evidence} | {uncovered} |')
        validation += ['',('Entry points: ' if en else '入口：')+', '.join('`'+p+'`' for p in task['paths']),'']
        if task['id']=='unit-tests' and results.get('limitations'):
            for item in results['limitations']:
                validation += ['- `'+item['node']+'`: ['+item['en' if en else 'zh']+']('+item['url']+')']
            validation += ['']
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
