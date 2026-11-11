#!/usr/bin/env python3
"""Numerical companion to bench_cv, using shared weights and real-image crops.

Fixtures are external .npy image/label arrays and a complete safetensors state.
Images have shape [batches, 64, 3, 224, 224] before normalization. On two
ranks, each rank selects a different batch; DDP gradients and local BatchNorm
buffers are saved independently. Never enable these snapshots for timing.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', required=True, choices=('torch', 'jittor'))
    parser.add_argument('--initial-state', required=True)
    parser.add_argument('--images', required=True)
    parser.add_argument('--labels', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--execution', choices=('eager', 'compiled-features'), default='eager')
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--fp64-reference', action='store_true', help='Native Torch numerical diagnosis only')
    args = parser.parse_args()
    import torch
    import timm
    from accelerate import Accelerator
    from accelerate.utils import set_seed

    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    candidate = hasattr(torch, '_torch_compat_install_context')
    assert candidate == (args.backend == 'jittor')
    if not candidate:
        assert str(torch._C.__file__).endswith(('.so', '.pyd', '.dylib')), torch.__file__
    if args.fp64_reference and (candidate or args.execution != 'eager'):
        parser.error('FP64 diagnosis requires native Torch eager')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    accelerator = Accelerator(mixed_precision='no')
    assert accelerator.device.type == 'cuda'
    set_seed(42)
    if candidate:
        import jittor as jt
        jt.flags.backend_fallback = 'error'
        assert jt.flags.use_cuda
    model = timm.create_model('resnet50d', pretrained=False, num_classes=37).to(accelerator.device)
    model.load_state_dict({key: torch.from_numpy(value) for key, value in load_file(args.initial_state).items()}, strict=True)
    if args.fp64_reference:
        model = model.double()
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.get_classifier().parameters():
        parameter.requires_grad = True
    named = tuple(model.named_parameters())
    trainable = tuple((name, parameter) for name, parameter in named if parameter.requires_grad)

    def snapshot(tensor):
        return np.array(tensor.detach().cpu().numpy(), copy=True, order='C')

    def frozen_hash():
        digest = hashlib.sha256()
        for key, parameter in named:
            if not parameter.requires_grad:
                digest.update(key.encode())
                digest.update(snapshot(parameter).tobytes())
        return digest.hexdigest()

    before = frozen_hash()
    optimizer = torch.optim.Adam(model.parameters(), lr=.03/25)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.03, epochs=3, steps_per_epoch=46)
    features, runners = model.forward_features, {}
    if args.execution == 'compiled-features':
        def compiled_features(inputs):
            key = tuple(inputs.shape)
            if key not in runners:
                runners[key] = torch.compile(features, mode='reduce-overhead', dynamic=False)
            torch.compiler.cudagraph_mark_step_begin()
            with torch.no_grad():
                return runners[key](inputs)
        model.forward_features = compiled_features
    dtype = model.get_classifier().weight.dtype
    mean = torch.tensor(model.default_cfg['mean'], device=accelerator.device, dtype=dtype)[None, :, None, None]
    std = torch.tensor(model.default_cfg['std'], device=accelerator.device, dtype=dtype)[None, :, None, None]
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    images = np.load(args.images, mmap_mode='r')
    labels = np.load(args.labels, mmap_mode='r')
    assert images.shape[1:] == (64, 3, 224, 224) and labels.shape == images.shape[:2]
    records = []
    model.train()
    for step in range(args.steps):
        index = (step*accelerator.num_processes + accelerator.process_index) % len(images)
        x = torch.from_numpy(np.array(images[index], copy=True)).to(accelerator.device)
        if args.fp64_reference:
            x = x.double()
        y = torch.from_numpy(np.array(labels[index], copy=True)).to(accelerator.device)
        loss = torch.nn.functional.cross_entropy(model((x-mean)/std), y)
        accelerator.backward(loss)
        save_file({name: snapshot(parameter.grad) for name, parameter in trainable}, str(out/f'grad-{step}.safetensors'))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        state = {name: snapshot(parameter) for name, parameter in trainable}
        state.update({'buffer.'+key: snapshot(value) for key, value in accelerator.unwrap_model(model).named_buffers()})
        save_file(state, str(out/f'state-{step}.safetensors'))
        records.append(dict(step=step, loss=float(loss.item()), batch_index=index,
                            learning_rate=float(optimizer.param_groups[0]['lr']),
                            betas=list(optimizer.param_groups[0]['betas'])))
    result = dict(backend=args.backend, execution=args.execution, completed=True, dtype=str(dtype),
                  rank=accelerator.process_index, world_size=accelerator.num_processes,
                  device=torch.cuda.get_device_name(torch.cuda.current_device()), records=records,
                  frozen_unchanged=before == frozen_hash(), trainable=[key for key, _ in trainable],
                  fixture_sha256={key: hashlib.sha256(Path(getattr(args, key)).read_bytes()).hexdigest()
                                  for key in ('initial_state', 'images', 'labels')},
                  capture=[dict(signature=str(key), stats=dict(runner.stats), refused=runner.refused,
                                graph_refused=runner._graph_refused)
                           for key, runner in runners.items() if hasattr(runner, 'stats')],
                  fallback=int(jt.core.backend_fallback_count()) if candidate else None)
    assert result['frozen_unchanged']
    if candidate:
        assert result['fallback'] == 0
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    accelerator.end_training()


if __name__ == '__main__':
    main()
