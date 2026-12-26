"""Deterministic CPU/CUDA training and checkpoint example through the downstream API."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from runtime import external_output, initialize, lock


def execute(backend, batch=4, width=2, initialized=None, device='cpu'):
    torch, identity = initialized or initialize(backend, device)
    identity = dict(identity)
    if identity['device'] != device or identity['backend'] != backend:
        raise ValueError('Initialized runtime does not match training configuration')
    lib = lock()['library']
    context = nullcontext()
    before = 0
    if backend == 'jittor':
        import jittor
        context = jittor.runtime.scope(use_cuda=int(device == 'cuda'), backend_fallback='error')
        before = int(jittor.core.backend_fallback_count())
    with context:
        model = torch.nn.Linear(width, 1)
        with torch.no_grad():
            model.weight.copy_(torch.full((1,width), 0.25))
            model.bias.copy_(torch.tensor([0.1]))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        if lib == 'accelerate':
            from accelerate import Accelerator
            accelerator = Accelerator(cpu=device == 'cpu')
            model, optimizer = accelerator.prepare(model, optimizer)
        values = []
        def array(tensor):
            if tensor.device.type != device or tensor.dtype != torch.float32:
                raise RuntimeError('Training tensor has unexpected placement or dtype')
            return tensor.detach().cpu().numpy().tolist()
        for step in range(3):
            x = torch.tensor([[((i+j)%7-3)/8 for j in range(width)] for i in range(batch)], dtype=torch.float32, device=device, requires_grad=True)
            target = torch.full((batch,1), 0.5, device=device)
            optimizer.zero_grad()
            output = model(x)
            loss = ((output-target)**2).mean()
            if lib == 'accelerate':
                accelerator.backward(loss)
            else:
                loss.backward()
            grads = {}
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    raise RuntimeError('Missing parameter gradient: '+name)
                grads[name] = array(parameter.grad)
            if x.grad is None:
                raise RuntimeError('Missing input gradient')
            row = dict(output=array(output), loss=array(loss), input_grad=array(x.grad), parameter_grad=grads)
            optimizer.step()
            row['parameters'] = {name:array(p) for name,p in model.named_parameters()}
            values.append(row)
        if lib == 'ray':
            from ray.train.torch import TorchCheckpoint
            checkpoint = TorchCheckpoint.from_state_dict(model.state_dict())
            try:
                restored = checkpoint.get_model(torch.nn.Linear(width, 1))
                restored_values = {name:array(p) for name,p in restored.named_parameters()}
                if restored_values != values[-1]['parameters']:
                    raise RuntimeError('Checkpoint round trip changed parameters')
            finally:
                shutil.rmtree(checkpoint.path)
            identity['checkpoint_parameters'] = restored_values
        identity.update(kind='example', case='offline-training', batch=batch, width=width, dtype='float32', steps=values, placement_scope='Every output, loss, input gradient, parameter gradient and updated/restored parameter is '+device)
    identity['fallback_delta'] = int(jittor.core.backend_fallback_count())-before if backend == 'jittor' else None
    if backend == 'jittor' and identity['fallback_delta'] != 0:
        raise RuntimeError('Unexpected backend fallback')
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['jittor','torch'], required=True)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--output', required=True)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--width', type=int, default=2)
    args = parser.parse_args()
    if args.batch < 1 or args.width < 1:
        parser.error('batch and width must be positive')
    out = external_output(args.output)
    out.write_text(json.dumps(execute(args.backend,args.batch,args.width,device=args.device),indent=2)+'\n')


if __name__ == '__main__':
    main()
