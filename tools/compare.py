"""Compare independently executed training records."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from runtime import external_output, lock, measurement_hashes, payload_digest


def check_device(candidate, oracle):
    device = candidate['device']
    if device not in ('cpu', 'cuda') or oracle['device'] != device:
        raise ValueError('Device mismatch')
    for key in ('host', 'hardware'):
        if not candidate.get(key) or candidate[key] != oracle.get(key):
            raise ValueError('Physical device mismatch: '+key)
    if device == 'cuda':
        if not candidate.get('gpu_uuid') or candidate['gpu_uuid'] != oracle.get('gpu_uuid'):
            raise ValueError('GPU UUID mismatch')
        if any(run.get('tf32') is not False for run in (candidate, oracle)):
            raise ValueError('Expected TF32 disabled')


def compare(candidate, oracle, atol=1e-6, rtol=1e-5):
    if candidate['backend'] != 'jittor' or oracle['backend'] != 'torch' or candidate['torch_file'] == oracle['torch_file']:
        raise ValueError('Independent Jittor and native Torch records are required')
    for key in ('device','library_version','upstream_commit','batch','width','dtype','kind','case'):
        if candidate[key] != oracle[key]:
            raise ValueError('Configuration mismatch: '+key)
    check_device(candidate, oracle)
    if candidate['fallback_delta'] != 0 or candidate['dtype'] != 'float32':
        raise ValueError('Float32 zero-fallback evidence required')
    config = lock()
    allowed = (config['core_commit'], *config.get('previous_core_commits', []))
    source = candidate.get('framework_source_commit', candidate.get('core_commit'))
    if source not in allowed or candidate.get('core_commit') != source:
        raise ValueError('Candidate framework source mismatch')
    if candidate['upstream_commit'] != config['commit'] or candidate['library_version'] != config['version']:
        raise ValueError('Evidence does not match upstream pin')
    if any(record.get('measurement_sha256') != measurement_hashes() for record in [candidate,oracle]):
        raise ValueError('Measurement code identity mismatch')
    if any(record.get('runtime_payload_digest') != payload_digest(config) for record in [candidate,oracle]):
        raise ValueError('Runtime source identity mismatch')
    if len(candidate['steps']) != 3 or len(oracle['steps']) != 3:
        raise ValueError('Three steps required')
    differences = []
    def walk(a,b,path):
        if type(a) != type(b):
            raise ValueError('Structure differs at '+path)
        if isinstance(a,dict):
            if set(a)!=set(b) or not a:raise ValueError('Missing fields at '+path)
            for k in a:walk(a[k],b[k],path+'.'+k)
        elif isinstance(a,list):
            if len(a)!=len(b) or not a:raise ValueError('Shape differs at '+path)
            for i,(x,y) in enumerate(zip(a,b)):walk(x,y,path+f'[{i}]')
        else:
            if not isinstance(a,(float,int)) or not math.isfinite(a) or not math.isfinite(b):raise ValueError('Invalid numeric observation at '+path)
            delta=abs(a-b)
            if delta>atol+rtol*abs(b):raise ValueError('Numerical mismatch at '+path)
            differences.append(delta)
    for step in candidate['steps']:
        if set(step) != {'output','loss','input_grad','parameter_grad','parameters'} or set(step['parameter_grad']) != {'weight','bias'} or set(step['parameters']) != {'weight','bias'}:
            raise ValueError('Incomplete training observation')
    walk(candidate['steps'],oracle['steps'],'steps')
    if config['library']=='ray':walk(candidate['checkpoint_parameters'],oracle['checkpoint_parameters'],'checkpoint')
    identity = {key:candidate[key] for key in ('device','hardware','host','gpu_uuid','tf32','core_commit','fallback_delta') if key in candidate}
    return dict(**identity,status='passed',case='offline-training',level='L3',upstream_commit=config['commit'],atol=atol,rtol=rtol,max_abs_error=max(differences),scalar_observations=len(differences),batch=candidate['batch'],width=candidate['width'],dtype=candidate['dtype'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',required=True);p.add_argument('--oracle',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    output=external_output(a.output);result=compare(json.loads(Path(a.candidate).read_text()),json.loads(Path(a.oracle).read_text()))
    result['input_sha256']={role:hashlib.sha256(Path(path).read_bytes()).hexdigest() for role,path in [('candidate',a.candidate),('oracle',a.oracle)]}
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
