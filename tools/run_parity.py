#!/usr/bin/env python3
"""First-step numerical parity between the Jittor shim and native PyTorch.

Both backends build `bert-base-cased`, overwrite the randomly-initialised
classifier head with the same deterministic values, and run one forward and
backward over the same fixed MRPC batch in eval mode on the requested device.
The artifact stores the logits, every parameter gradient and the
input-embedding gradient; the JSON records the init/batch/artifact digests and
the declared tolerances.
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def make_batch(path):
    from datasets import load_dataset
    rows = load_dataset('glue', 'mrpc')['train']
    tokenizer = AutoTokenizer.from_pretrained('bert-base-cased')
    features = tokenizer([rows[0]['sentence1'], rows[1]['sentence1']],
                         [rows[0]['sentence2'], rows[1]['sentence2']],
                         padding='longest', return_tensors='pt')
    np.savez(path, input_ids=features['input_ids'].numpy(),
             attention_mask=features['attention_mask'].numpy(),
             labels=np.array([rows[0]['label'], rows[1]['label']], dtype=np.int64))


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', required=True, choices=['jittor', 'torch'])
    parser.add_argument('--batch-npz', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--make-batch', action='store_true')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--atol', type=float, default=1e-5)
    parser.add_argument('--rtol', type=float, default=1e-4)
    args = parser.parse_args()
    if args.make_batch:
        make_batch(args.batch_npz)
    device = torch.device(args.device)
    data = np.load(args.batch_npz)
    input_ids = torch.from_numpy(data['input_ids']).long().to(device)
    attention_mask = torch.from_numpy(data['attention_mask']).long().to(device)
    labels = torch.from_numpy(data['labels']).long().to(device)
    model = AutoModelForSequenceClassification.from_pretrained('bert-base-cased').to(device)
    rng = np.random.default_rng(1234)
    with torch.no_grad():
        model.classifier.weight.copy_(torch.from_numpy(
            (rng.standard_normal(tuple(model.classifier.weight.shape)) * 0.02).astype(np.float32)).to(device))
        model.classifier.bias.copy_(torch.from_numpy(
            (rng.standard_normal(tuple(model.classifier.bias.shape)) * 0.02).astype(np.float32)).to(device))
    model.eval()
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    loss = outputs.loss
    logits = outputs.logits
    loss.backward()
    init = hashlib.sha256()
    arrays = {}
    parameters = 0
    for name, parameter in model.named_parameters():
        init.update(name.encode())
        init.update(parameter.detach().cpu().numpy().tobytes())
        if parameter.grad is None:
            raise RuntimeError('Missing parameter gradient: ' + name)
        arrays['grad/' + name] = parameter.grad.detach().cpu().numpy().copy()
        parameters += 1
    # Input-embedding gradient: a detached leaf keeps the embedding weights out
    # of this second graph while still exercising the full encoder backward.
    embeds = model.bert.embeddings.word_embeddings(input_ids).detach().requires_grad_(True)
    input_outputs = model(inputs_embeds=embeds, attention_mask=attention_mask, labels=labels)
    input_outputs.loss.backward()
    if embeds.grad is None:
        raise RuntimeError('Missing input-embedding gradient')
    arrays['input/embeddings'] = embeds.grad.detach().cpu().numpy().copy()
    arrays['output/logits'] = logits.detach().cpu().numpy().copy()
    np.savez(args.artifact, **arrays)
    payload = dict(backend=args.backend, device=args.device, loss=float(loss.item()),
                   init_digest=init.hexdigest(), parameters=parameters,
                   input_grad=True, atol=args.atol, rtol=args.rtol,
                   batch_sha256=sha256(args.batch_npz),
                   artifact_sha256=sha256(args.artifact))
    if args.backend == 'jittor':
        source = pathlib.Path(os.environ['JITTOR_SOURCE_ROOT']).resolve()
        commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
        if dirty:
            raise RuntimeError('Parity probe requires the clean pinned Jittor source')
        payload['core_commit'] = commit
        payload['framework_source_commit'] = commit
    pathlib.Path(args.output).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(payload))


if __name__ == '__main__':
    main()
