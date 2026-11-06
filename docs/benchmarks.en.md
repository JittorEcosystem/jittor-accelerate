# Task benchmarks

[中文](benchmarks.md)

This page compares three official accelerate 1.10.1 examples on a single NVIDIA GeForce RTX 4090, running the Jittor Torch frontend and native PyTorch CUDA. Both sides use the same data, model, batch size, seed and fp32 precision; Jittor runs strict CUDA math and native PyTorch has TF32 disabled. The original CPU three-step task measurement is kept at the end.

## Method

| Component | Jittor | Native PyTorch |
|---|---|---|
| Framework | Jittor 2.0.2 (core `2be8a7ca`) | PyTorch 2.11.0+cu126 |
| accelerate | 1.10.1 | 1.10.1 |
| CUDA | 13.0 pip wheels | 12.6 pip wheels |
| transformers / datasets / timm | 4.55.2 / 4.0.0 / 1.0.31 | 4.55.2 / 4.0.0 / 1.0.31 |
| Precision | fp32, `JT_CUDA_KERNEL_MATH=strict` | fp32, `allow_tf32=False`, `fp32_precision=ieee` |
| Device | `cuda`, fallback count 0 | `cuda` |

The workloads are the official examples pinned at upstream `623cc0ba588d`, each started with `accelerate launch --num_processes 1 --mixed_precision no`:

- `nlp_example`: GLUE/MRPC, `bert-base-cased`, batch 16, 3 epochs (687 steps).
- `cv_example`: Oxford-IIIT Pets (3680 images), `resnet50d`, batch 64, 3 epochs (138 steps).
- `inference/pippy/bert.py`: `bert-base-uncased`, sequence length 512, single-rank inference. The example hard-codes the measured batch to the number of ranks (2); on one GPU both sides cap that dimension at 1 so the native pipeline accepts it.

Timing: before every `optimizer.step` the harness synchronizes CUDA and records the instant; the gap between consecutive instants is one step. The first 5 steps are excluded and the median and p90 are reported. End-to-end is the `accelerate launch` subprocess wall time. Every Jittor run uses a JIT cache outside the repository; a cold-cache run is followed by a warm run on the same cache. DataLoader wait time is measured separately by wrapping `DataLoader.__iter__`.

## Steady state

Warm cache, official workflow, one process, fp32:

| Workload | Jittor median | PyTorch median | Jittor speed | Jittor p90 | PyTorch p90 | Jittor throughput | PyTorch throughput |
|---|---|---|---|---|---|---|---|
| nlp_example | 55.6 ms/step | 35.9 ms/step | 0.65x | 59.3 ms | 39.7 ms | 287.8 samples/s | 445.4 samples/s |
| cv_example | 213.3 ms/step | 144.8 ms/step | 0.68x | 232.9 ms | 357.5 ms | 300.0 samples/s | 442.0 samples/s |
| pippy bert inference | 24.4 ms/batch | 23.9 ms/batch | 0.98x | - | - | 41.0 batch/s | 41.9 batch/s |

"Jittor speed" is the PyTorch median divided by the Jittor median; below 1 means Jittor is slower.

| Workload | Jittor end-to-end | PyTorch end-to-end | Jittor first timed point | PyTorch first timed point |
|---|---|---|---|---|
| nlp_example | 119.3 s | 59.1 s | 10.3 s | 24.8 s |
| cv_example | 51.6 s | 47.4 s | 8.6 s | 6.1 s |
| pippy bert inference | 12.3 s | 11.3 s | 0.36 s | 0.16 s |

End-to-end includes process imports, data and model loading, and every training/evaluation round. The nlp gap comes mainly from gathering, accumulating and converting Jittor tensors in the evaluation loop: the training steps themselves account for about 38 s (687 x 55.6 ms).

## First compilation

Jittor JIT-compiles kernels per tensor shape. The first run on an empty cache both builds the core (about 8 minutes, once) and compiles a kernel for every new shape:

| Workload | Jittor cold end-to-end | Jittor cold first timed point | Jittor warm end-to-end |
|---|---|---|---|
| nlp_example | 3179.3 s | 370.5 s | 119.3 s |
| cv_example | 273.6 s | 149.5 s | 51.6 s |
| pippy bert inference | 95.4 s | 59.5 s (first forward) | 12.3 s |

Dynamic padding in nlp gives almost every batch a different maximum sequence length, so the cold run stalls for more than 50 s at times in epoch 0 (p90 55.9 s, max 215.9 s); epochs 1 and 2 fall back to roughly 60 ms p90, matching the warm run. Native PyTorch has no such phase.

## Diagnostics and optimisation findings

| Diagnostic | Jittor | PyTorch |
|---|---|---|
| cv official `num_workers=4`, per step | 213.3 ms | 144.8 ms |
| cv `num_workers=0`, serial loading on both sides | 208.9 ms | 205.7 ms |
| cv DataLoader wait per step (median) | 163.4 ms | 10.4 ms |
| nlp DataLoader wait per step (median) | 2.3 ms | negligible |
| nlp epoch 0 / epochs 1+2 p90 | 55.9 s / 60 ms | 40 ms / 40 ms |

- The cv gap is data loading, not convolution compute. The compatibility layer in core `2be8a7ca` turns `num_workers>0` into serial fetching on the training thread; setting `num_workers=0` on both sides brings the per-step time back to the same level (208.9 ms versus 205.7 ms). Closing the gap on the official workflow needs background prefetch for pure-tensor pipelines, or moving image decode/transform off the training thread.
- The nlp steady-state gap (about 1.55x) comes from per-operator dispatch and evaluation-loop overhead; DataLoader wait is negligible on both sides. The cold-start gap is entirely per-shape JIT compilation and disappears once the cache is populated.
- Single-rank pippy inference is within about 7% of native PyTorch with a warm cache.
- Jittor uses cuDNN and cuBLAS (`get_library_ops("cudnn")` and `("cublas")` are both available), and the cuDNN convolution path is active.
- `USE_TORCH_XLA=0` is required under the compatibility layer. Without it, the layer's on-demand fabrication of unknown submodules makes accelerate detect XLA, `PartialState.local_process_index` becomes -1, and pippy stage construction fails.
- No runtime switch produced a steady-state speedup. In a cold pippy run with the kernel cache cleared, `JT_USE_PARALLEL_OP_COMPILER=16` gave no measurable gain over `0`: post-core time was 218.5 s versus 215.3 s and the first forward 90.6 s versus 88.4 s (core build itself was 328-359 s and varies with node load).

### Attention implementation (single-rank pippy)

| Configuration | Jittor | PyTorch |
|---|---|---|
| default (SDPA) | 24.4 ms/batch | 23.9 ms/batch |
| eager | 21.6 ms/batch | 24.4 ms/batch |

For single-rank pippy inference, the compatibility layer's SDPA wrapper reads the attention mask back to the host on every forward, preventing Jittor's graph replay. Switching both sides to transformers' eager implementation (same attention math, different reduction order) gives Jittor 21.6 ms/batch: about 13% faster than its own default and about 11% faster than the native default, having been about 2% slower before. BERT training sees no gain (Jittor 58.0 ms/step versus 55.6 default; native 36.4 versus 35.9), so training should keep the default SDPA path. The table uses medians over 3-4 runs; single runs vary by about ±8%. Reproduce with `--eager-attention`.

## Reproduction

```bash
STATE=$HOME/.local/state/jittor-accelerate
JITTOR_PY=$HOME/envs/jittor-accelerate-2be8a7c/bin/python
TORCH_PY=$HOME/envs/accelerate-oracle-cuda/bin/python
CHECKOUT=$STATE/checkout-bench

# Jittor: one cold-cache run, then a warm run on the same cache
python tools/bench_examples.py --backend jittor --example nlp --python "$JITTOR_PY" \
  --checkout "$CHECKOUT" --cache-root "$STATE/jittor-bench" \
  --output "$STATE/bench/runs/nlp-jittor.json" --log "$STATE/bench/logs/nlp-jittor.log"
python tools/bench_examples.py --backend jittor --example cv --python "$JITTOR_PY" \
  --checkout "$CHECKOUT" --cache-root "$STATE/jittor-bench" --time-data \
  --data-dir "$STATE/extras/pets" \
  --output "$STATE/bench/runs/cv-jittor.json" --log "$STATE/bench/logs/cv-jittor.log"

# Native PyTorch
python tools/bench_examples.py --backend torch --example nlp --python "$TORCH_PY" \
  --checkout "$CHECKOUT" \
  --output "$STATE/bench/runs/nlp-torch.json" --log "$STATE/bench/logs/nlp-torch.log"

# Single-rank pippy inference (point --hf-home at the local bert-base-uncased cache on both sides)
python tools/bench_examples.py --backend jittor --example pippy --python "$JITTOR_PY" \
  --checkout "$CHECKOUT" --cache-root "$STATE/jittor-bench" \
  --hf-home "$STATE/assets/pippy/hf-cache" \
  --output "$STATE/bench/runs/pippy-jittor.json" --log "$STATE/bench/logs/pippy-jittor.log"

# Aggregate the table
python tools/bench_report.py --run "$STATE/bench/runs/nlp-jittor.json" \
  --run "$STATE/bench/runs/nlp-torch.json"
```

The warm run repeats the same command on the same cache with new `--output`/`--log` paths; the cold-to-warm difference is the first-compilation cost.

Each JSON record contains the command line, environment, script digest, device placement, fallback count, per-step intervals, DataLoader wait time and framework versions; raw logs and arrays stay outside the repository.

## CPU three-step task

Measure the three-step CPU training task, including setup and tensor materialization. Run correctness comparison first, then use matching dimensions, thread count and hardware for timing.

```bash
python tools/benchmark.py --backend jittor --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-jittor.json"
python tools/benchmark.py --backend torch --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-torch.json"
```

Reports contain individual samples and median wall time. Choose representative workload dimensions before setting performance targets.
