"""Import validated external executions into the maintained support record."""
import argparse
import hashlib
import json
from pathlib import Path
from runtime import ROOT, verify_sources
from compare import compare
from support_matrix import validate


def read(path):
    raw=Path(path).read_bytes()
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate-tests',required=True);p.add_argument('--oracle-tests',required=True)
    p.add_argument('--candidate-example');p.add_argument('--oracle-example');a=p.parse_args()
    config=verify_sources();previous=json.loads((ROOT/'support/results.json').read_text());results={'runs':[],'comparison':None,'limitations':previous.get('limitations',[]),'examples':previous.get('examples',[]),'example_comparisons':previous.get('example_comparisons',[]),'example_parity':previous.get('example_parity',[]),'framework_payloads':previous.get('framework_payloads',{}),'integration_runs':previous.get('integration_runs',[])}
    for backend,path in [('jittor',a.candidate_tests),('torch',a.oracle_tests)]:
        run,digest=read(path)
        if run['backend']!=backend or run['kind']!='official-tests':raise ValueError('Wrong official execution role')
        if backend=='jittor':
            allowed=(config['core_commit'],*config.get('previous_core_commits',[]))
            source=run.get('framework_source_commit',run.get('core_commit'))
            if source not in allowed:raise ValueError('Wrong framework source')
            if run.get('core_commit')!=source:raise ValueError('Conflicting framework sources')
        if run['selected']!=config['official_nodes']:raise ValueError('Expected default selected official nodes')
        for node in run['selected']:
            name=node.split('::')[0]
            if run['test_source_sha256'].get(name)!=config['files'][name]:raise ValueError('Test source mismatch')
        for key in ['torch_file','library_file','jittor_file']:run.pop(key,None)
        for report in run['reports']:
            detail=report.pop('detail','')
            if report['outcome']=='failed':
                report['error']=next((line[2:].strip() for line in reversed(detail.splitlines()) if line.startswith('E ')), 'Failed').split('; running it')[0]
        run['raw_sha256']=digest;results['runs'].append(run)
    if bool(a.candidate_example)!=bool(a.oracle_example):raise ValueError('Both example records required')
    if a.candidate_example:
        candidate,cd=read(a.candidate_example);oracle,od=read(a.oracle_example)
        allowed=(config['core_commit'],*config.get('previous_core_commits',[]))
        source=candidate.get('framework_source_commit',candidate.get('core_commit'))
        if source not in allowed or candidate.get('core_commit')!=source:raise ValueError('Wrong example framework source')
        comparison=compare(candidate,oracle);comparison['input_sha256']={'candidate':cd,'oracle':od};results['comparison']=comparison
    validate(results,config)
    (ROOT/'support/results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main()
