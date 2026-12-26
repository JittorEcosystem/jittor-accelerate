"""Import validated external executions into the maintained support record."""
import argparse
import hashlib
import json
from pathlib import Path
from runtime import ROOT, verify_sources
from compare import check_device, compare
from support_matrix import validate


def read(path):
    raw=Path(path).read_bytes()
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate-tests',required=True);p.add_argument('--oracle-tests',required=True)
    p.add_argument('--candidate-example');p.add_argument('--oracle-example');a=p.parse_args()
    config=verify_sources()
    results=json.loads((ROOT/'support/results.json').read_text())
    incoming=[]
    for backend,path in [('jittor',a.candidate_tests),('torch',a.oracle_tests)]:
        run,digest=read(path)
        if run['backend']!=backend or run['kind']!='official-tests':raise ValueError('Wrong official execution role')
        if backend=='jittor':
            source=run.get('framework_source_commit',run.get('core_commit'))
            if source!=config['core_commit']:raise ValueError('Wrong framework source')
            if run.get('core_commit')!=source:raise ValueError('Conflicting framework sources')
        if run['selected']!=config['official_nodes']:raise ValueError('Expected default selected official nodes')
        for node in run['selected']:
            name=node.split('::')[0]
            if run['test_source_sha256'].get(name)!=config['files'][name]:raise ValueError('Test source mismatch')
        for key in ['torch_file','library_file','jittor_file','visible_devices']:run.pop(key,None)
        for report in run['reports']:
            detail=report.pop('detail','')
            if report['outcome']=='failed':
                report['error']=next((line[2:].strip() for line in reversed(detail.splitlines()) if line.startswith('E ')), 'Failed').split('; running it')[0]
        run['raw_sha256']=digest;incoming.append(run)
    check_device(*incoming)
    device=incoming[0]['device']
    if any(run['backend']=='jittor' and run['core_commit']!=config['core_commit'] for run in results['runs']):
        history={key:results.pop(key) for key in ('runs','limitations','comparison','offline_comparisons') if key in results}
        results.setdefault('official_history',[]).append(history)
        results['runs']=[]
    results['runs']=[run for run in results['runs'] if run['device']!=device]+incoming
    if bool(a.candidate_example)!=bool(a.oracle_example):raise ValueError('Both example records required')
    if a.candidate_example:
        candidate,cd=read(a.candidate_example);oracle,od=read(a.oracle_example)
        check_device(candidate,incoming[0])
        if candidate['core_commit']!=config['core_commit']:raise ValueError('Wrong example framework source')
        comparison=compare(candidate,oracle)
        comparison['input_sha256']={'candidate':cd,'oracle':od}
        comparisons=results.setdefault('offline_comparisons',{})
        if comparisons.get(device,{}).get('input_sha256')!=comparison['input_sha256']:
            comparisons[device]=comparison
    validate(results,config)
    (ROOT/'support/results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':main()
