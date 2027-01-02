# Task benchmarks

[中文](benchmarks.md)

This page compares three official accelerate 1.10.1 examples on a single NVIDIA GeForce RTX 4090, running the Jittor Torch frontend and native PyTorch CUDA. Every row names its comparison mode; no cross-mode head-to-head claim is made. The original CPU three-step task measurement is kept at the end.

## Method and hardware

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
- `inference/pippy/bert.py`: `bert-base-uncased`, sequence length 512, single-rank inference. The example's measured batch equals the number of ranks (hard-coded 2); on one GPU both sides cap it at 1.

Timing: before every `optimizer.step` the harness synchronizes CUDA and records the instant; the gap between consecutive instants is one step. The first 5 steps are excluded and the median and p90 are reported. End-to-end is the `accelerate launch` subprocess wall time. Jittor uses a JIT cache outside the repository; a cold-cache run is followed by a warm run on the same cache. Repeated cv runs speed up as the page cache warms, so the table uses medians of repeats inside one time window.

## Comparison modes

- **eager (default)**: no `torch.compile`. Native PyTorch runs eagerly (transformers' default SDPA attention kernels); Jittor runs through the compatibility layer, with no graph replay of training calls.
- **compiled**: `torch.compile(backend="inductor")`. On the native side nlp uses `mode=default, dynamic=True` (dynamic padding would otherwise hit Dynamo's recompile limit and fall back to eager), cv uses `mode=reduce-overhead` (fixed shapes), and pippy is covered below. On the Jittor side the mode is `reduce-overhead`; the compatibility layer maps it to an `OptimizedModule` graph replay: no-grad calls replay, gradient-recording calls run eagerly.

## Training results (warm cache, one process, fp32)

| Workload | Mode | Jittor median | PyTorch median | Jittor speed | Jittor p90 | PyTorch p90 | Jittor throughput | PyTorch throughput |
|---|---|---|---|---|---|---|---|---|
| nlp_example | eager | 55.6 ms/step | 35.9 ms/step | 0.65x | 59.3 ms | 39.7 ms | 287.8 samples/s | 445.4 samples/s |
| nlp_example | compiled | 54.6 ms/step | 35.2 ms/step | 0.64x | 58.6 ms | 39.4 ms | 292.8 samples/s | 454.4 samples/s |
| cv_example | eager | 187.6 ms/step | 135.6 ms/step | 0.72x | 208.4 ms | 324.2 ms | 341.2 samples/s | 472.0 samples/s |
| cv_example | compiled | 186.4 ms/step | 138.7 ms/step | 0.74x | 209.7 ms | 316.6 ms | 343.3 samples/s | 461.4 samples/s |

"Jittor speed" is the PyTorch median divided by the Jittor median; below 1 means Jittor is slower. Each cell is the step-level median over one or two runs in the same mode; the underlying records are in the reproduction section.

| Workload | Mode | Jittor end-to-end | PyTorch end-to-end | Jittor first timed point | PyTorch first timed point |
|---|---|---|---|---|---|
| nlp_example | eager | 119.3 s | 59.1 s | 10.3 s | 24.8 s |
| nlp_example | compiled | 103.4 s | 163.3 s | 16.6 s | 59.1 s |
| cv_example | eager | 44.1 s | 48.7 s | 5.8 s | 9.7 s |
| cv_example | compiled | 55.7 s | 83.3 s | 6.4 s | 29.1 s |

End-to-end includes process imports, data and model loading, and every training/evaluation round; the compiled side also includes the first Inductor compilation. "First timed point" is the time from process start to the first `optimizer.step`.

### Compile-reference verification

- Native nlp (`mode=default, dynamic=True`): Inductor generated 650 Triton kernels over 3 unique graphs and Dynamo captured 2094 calls; the log has no `recompile_limit`, graph break or fallback message. Without `dynamic=True`, dynamic padding hits `config.recompile_limit (8)` and falls back to eager from the ninth shape onward, which is why the reference enables dynamic shapes.
- Native cv (`mode=reduce-overhead`): 418 Triton kernels, 3 unique graphs, 607 captured calls, no fallback.
- Jittor's replay counters (`mode=reduce-overhead`) show that training calls are not replayed: nlp reports `captured=33, replayed=39` and cv `captured=6, replayed=36`, exactly the forward passes of the three evaluation loops; the 687/138 training steps run eagerly. Compiled-mode training is therefore essentially the eager number (54.6 versus 55.6 ms; 186.4 versus 187.6 ms), while evaluation is replayed, cutting nlp end-to-end from 119.3 to 103.4 s.
- Native torch.compile gives these small training models almost nothing: nlp 35.2 versus eager 35.9 ms, cv 138.7 versus eager 135.6 ms (slightly slower). The gap stays at 0.64-0.74x.

## Single-rank pippy inference

| Mode | Jittor | PyTorch | Jittor speed | Note |
|---|---|---|---|---|
| eager (default SDPA) | 24.6 ms/batch | 23.9 ms/batch | 0.97x | same title on both sides, no `torch.compile` |
| eager attention (paired) | 21.6 ms/batch | 24.4 ms/batch | 1.13x | `attn_implementation="eager"` on both sides; same math |
| compiled (reduce-overhead) | 7.4 ms/batch | unsupported | - | native `torch.compile` cannot run this pipeline |

- Jittor's 7.4 ms/batch comes from compatibility-layer graph replay: `captured/replayed` engage, and replay output is bit-identical to eager (maximum absolute error 0.0 over all 64 samples). It is 3.2x faster than Jittor's own default and about 3.2x faster than the native eager reference (23.9 ms).
- Native `torch.compile` fails in the `torch.distributed.pipelining` stage of `bert.py`: both `mode=default` and `mode=reduce-overhead` raise `AttributeError: 'Tensor' object has no attribute 'output'` (the compiled stage changes the output structure). There is therefore no same-mode optimised-vs-optimised reference here; the last row above is not a compiled-vs-compiled win, and the only runnable native reference is eager at 23.9 ms.
- The paired eager-attention result (21.6 versus 24.4) and the default result (24.6 versus 23.9) point in opposite directions, so this item is sensitive to attention implementation and run window; single runs vary by about ±8% and the table uses medians over 3-4 runs.

## Data-loading diagnostic (cv)

| Diagnostic | Jittor | PyTorch |
|---|---|---|
| Official workflow (`num_workers=4`) per step | 187.6 ms | 135.6 ms |
| DataLoader wait per step (median) | about 136-144 ms | 12.5 ms |
| `num_workers=0` on both sides (same window) | 191.3 ms | 200.5 ms |

The compatibility layer in core `2be8a7ca` turns `num_workers>0` into serial fetching on the training thread; native PyTorch prefetches with four worker processes. With serial loading on both sides the per-step time returns to the same level (Jittor 5% faster). The official-workflow cv gap is therefore **loader-driven**, not convolution compute; Jittor already uses cuDNN and cuBLAS.

### Multi-worker DataLoader and FSDP2 update (core `48f3e7267264` with merged `#19613`/`#19697`/`#19698`/`#19706`/`#19712`/`#19716`)

Paired single-GPU measurements on an exclusive idle NVIDIA GeForce RTX 4090 with shared initial weights and crop schedule (`resnet50d`, 3680 Oxford-IIIT Pets images, batch 64, 3 epochs × 46 steps, 4 non-persistent workers, strict IEEE FP32 with TF32 disabled, `JT_CUDA_KERNEL_MATH=strict`, warm isolated JIT cache, zero backend fallback):

| Runtime | Mean | Median | P95 | Throughput | Mean data wait | Epoch 1/2 restart wait | Wall time | Max loss delta |
|---|---|---|---|---|---|---|---|---|
| Native PyTorch 2.11.0+cu128 (eager, paired `57a8ac6a` window) | 65.63 ms | 55.98 ms | 76.59 ms | 975.1 img/s | 32.21 ms | 415 / 433 ms | 13.27 s | — |
| Jittor `4498ab1fd689` (pre-`#19613` baseline) | 100.19 ms | 46.84 ms | 69.98 ms | 638.8 img/s | 53.85 ms | 3308 / 3145 ms | 28.97 s | 4.77e-07 |
| Jittor `57a8ac6af41f` (unpatched, merged [PR #19613](https://github.com/Jittor/jittor/pull/19613)) | 66.82 ms | 44.99 ms | 131.36 ms | 957.8 img/s | 22.47 ms | 642 / 653 ms | 16.07 s | 4.77e-07 |
| Native PyTorch 2.11.0+cu128 (eager, paired `48f3e726` window) | 67.86 ms | 58.84 ms | 88.89 ms | 943.1 img/s | 34.45 ms | 428 / 408 ms | 16.59 s | — |
| Jittor `48f3e7267264` (unpatched, merged `#19613`/`#19697`/`#19698`/`#19706`) | 61.95 ms | 45.09 ms | 106.56 ms | 1033.1 img/s | 16.22 ms | 618 / 674 ms | 14.97 s | 4.77e-07 |

- Merged [Jittor PR #19613](https://github.com/Jittor/jittor/pull/19613) keeps CPU-only Jittor processes single-threaded on CUDA builds and reuses a single-threaded CPU forkserver for default DataLoader workers. Combined with subsequent merged kernel optimizations (`#19697`/`#19698`/`#19706`), unpatched `48f3e7267264` beats paired native PyTorch eager across mean latency (`61.95 ms` vs `67.86 ms`, `1.10×`), steady-state median (`45.09 ms` vs `58.84 ms`, `1.30×`), throughput (`1033.1` vs `943.1 img/s`), and train+eval wall time (`14.97 s` vs `16.59 s`, `1.11×`), with max loss delta `4.77e-07` and 0 fallback.
- On the same unpatched `57a8ac6af41f` / `48f3e7267264` pins:
  - Official `examples/cv_example.py` warm end-to-end time drops from 54.0 s to 24.1 s (vs native PyTorch 23.0 s) with 0 fallback; 8-step shared-input parity passes all steps, 3-step raw-pixel input-gradient max abs delta is `2.42e-08` (0 / 28,901,376 elements failed, 0 fallback), and first-step L2 parity max abs delta is `1.68e-08`.
  - Official single-GPU `examples/by_feature/fsdp_with_peak_mem_tracking.py` (`bert-base-cased`, GLUE/MRPC, 3 epochs, strict FP32) finishes in 44.97 s warm (vs native PyTorch 43.90 s), matching pre-train memory exactly (413 MB vs 413 MB) and tracking train peak memory at 2335 MB (vs 2376–2385 MB), with 0 fallback. On `48f3e7267264` (merged [PR #19716](https://github.com/Jittor/jittor/pull/19716)), 2-GPU FSDP2 with default `auto_flush_ops=128` passes all 3 epochs with 0 fallback, recording 206 MB pre-train memory (vs PyTorch 210 MB), 2082 / 2082 / 2006 MB train peak memory (vs 2503 / 2544 / 2550 MB), 1107 MB eval peak memory (vs 1570 MB), and epoch 2 accuracy/F1 `0.8333 / 0.8828` (vs `0.8431 / 0.8904`).
  - Official 2-GPU `examples/fsdp2/nd_parallel.py --dp-shard-size 2` (`SmolLM2-135M`, `bf16`) on unpatched `48f3e7267264` (merged [PR #19712](https://github.com/Jittor/jittor/pull/19712)) completes end-to-end in 60.56 s (vs native PyTorch 2-GPU oracle 216.98 s) with 0 fallback, saving `model.safetensors` matching the PyTorch 2-GPU oracle across all `272/272` tensors (`538,090,408` bytes, max abs diff `2.43e-06`).
- On the subsequent unpatched `b3f8c3ee832d` pin (merged [PR #19736](https://github.com/Jittor/jittor/pull/19736), [PR #19740](https://github.com/Jittor/jittor/pull/19740), and [PR #19741](https://github.com/Jittor/jittor/pull/19741)), 2-GPU RTX 4090 distributed inference passes with 0 fallback:
  - Official 2-GPU `examples/inference/distributed/distributed_speech_generation.py` (`facebook/mms-tts-eng`, `svjack/pokemon-blip-captions-en-zh` `train[:16]`, `batch_size=4`, `num_workers=2`, strict FP32 / TF32 off): warm end-to-end 14.85 s (vs native PyTorch 2.11.0+cu128 oracle 14.45 s, 0.97×; cold JIT 126.05 s), generating all 16/16 WAVs and metadata files; deterministic waveform parity (`(1, 48896)`) achieves `mean_abs = 1.27e-06`, `max_abs = 5.62e-05`, `cos = 1.000000`.
  - Official 2-GPU `examples/inference/distributed/distributed_image_generation.py` (`stable-diffusion-v1-5/stable-diffusion-v1-5`, external wrapper bounding `nateraw/parti-prompts` to `train[:4]` to avoid upstream >255-char prompts hitting Linux `ENAMETOOLONG` on `image_{prompt}.png`, `fp16`, 4 steps): warm end-to-end 26.77 s (vs native PyTorch 2.11.0+cu128 oracle 16.50 s; cold JIT 320.81 s), generating all 4/4 `512×512` RGB PNGs; shared-latent parity (with `safety_checker` enabled and CPU `torch.manual_seed(1)`) achieves `max_u8 = 1/255`, `mean_abs <= 8e-06`, `cos = 1.000000` in strict FP32, and `cos >= 0.9989` in FP16.

## First compilation

Jittor JIT-compiles kernels per tensor shape. The first run on an empty cache both builds the core (about 8 minutes, once) and compiles a kernel for every new shape:

| Workload | Jittor cold end-to-end | Jittor cold first timed point | Jittor warm end-to-end |
|---|---|---|---|
| nlp_example | 3179.3 s | 370.5 s | 119.3 s |
| cv_example | 273.6 s | 149.5 s | 44.1 s |
| pippy bert inference | 95.4 s | 59.5 s (first forward) | 12.3 s |

Dynamic padding in nlp gives almost every batch a different maximum sequence length, so the cold run stalls for more than 50 s at times in epoch 0 (p90 55.9 s, max 215.9 s); epochs 1 and 2 fall back to roughly 60 ms p90. The cold numbers come from eager/default runs. Native PyTorch has no such JIT phase, but compiled mode has its own first compilation (see the end-to-end table).

## Findings

- **Default (eager) mode**: Jittor is 0.65x on nlp and 0.72x on cv, and 0.97x on pippy (essentially level). No row shows Jittor faster in training.
- **Compiled mode**: native Inductor does not materially accelerate these small training models (nlp 35.2 versus 35.9 ms; cv 138.7 versus 135.6 ms). Jittor's model-level compile cannot replay gradient-recording calls, so its training steps stay eager; it replays evaluation calls, cutting nlp end-to-end to 103.4 s. The speed ratios remain 0.64x and 0.74x.
- **pippy inference**: Jittor's explicit replay drops 24.6 to 7.4 ms/batch (3.2x) with bit-identical outputs; native `torch.compile` cannot run the example, so this is not a same-mode comparison and no compiled-vs-compiled win is claimed.
- The official cv gap is driven by the serial DataLoader; with serial loading on both sides the two backends are level. Closing the official gap needs background prefetch in the compatibility layer or moving image decode/transform off the training thread.
- `USE_TORCH_XLA=0` is required under the compatibility layer; without it accelerate detects XLA and pippy's `local_process_index` becomes -1.
- `JT_USE_PARALLEL_OP_COMPILER=16` gave no measurable gain over 0 in a cold pippy run with the kernel cache cleared: post-core 218.5 s versus 215.3 s, first forward 90.6 s versus 88.4 s.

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

# Native PyTorch: eager and compiled
python tools/bench_examples.py --backend torch --example nlp --python "$TORCH_PY" \
  --checkout "$CHECKOUT" \
  --output "$STATE/bench/runs/nlp-torch.json" --log "$STATE/bench/logs/nlp-torch.log"
python tools/bench_examples.py --backend torch --example nlp --python "$TORCH_PY" \
  --checkout "$CHECKOUT" --dynamo default --dynamo-dynamic \
  --output "$STATE/bench/runs/nlp-torch-compiled.json" \
  --log "$STATE/bench/logs/nlp-torch-compiled.log"

# Single-rank pippy inference (add --dynamo reduce-overhead to the compiled row)
python tools/bench_examples.py --backend jittor --example pippy --python "$JITTOR_PY" \
  --checkout "$CHECKOUT" --cache-root "$STATE/jittor-bench" \
  --hf-home "$STATE/assets/pippy/hf-cache" --dynamo reduce-overhead \
  --output "$STATE/bench/runs/pippy-jittor.json" --log "$STATE/bench/logs/pippy-jittor.log"

# Aggregate the table
python tools/bench_report.py --run "$STATE/bench/runs/nlp-jittor.json" \
  --run "$STATE/bench/runs/nlp-torch.json"
```

The warm run repeats the same command on the same cache with new `--output`/`--log` paths. Each JSON record contains the command line, environment, mode, script digest, device placement, fallback count, per-step intervals, DataLoader wait, attention implementation, compile calls, Dynamo/Inductor counters and Jittor replay counters; raw logs and arrays stay outside the repository.

## NLP training diagnosis

`tools/bench_nlp.py` executes the pinned official NLP training function with
small, deterministic subsets of real MRPC data. It samples one batch from
each token-length stratum and repeats those batches across short epochs;
the default is three batches and six epochs. The first epoch warms each
shape. One validation batch runs per epoch, outside the training timer.
These runs measure short-step behavior, not full-training convergence or
dataset accuracy. Preserve separate native Torch and Jittor environments,
use the same CUDA device, and prepare the model/data cache before measuring.

```bash
# In each independently configured environment; choose a new output directory.
python tools/bench_nlp.py --checkout "$CHECKOUT" --backend torch --output "$STATE/nlp-torch"
python tools/bench_nlp.py --checkout "$CHECKOUT" --backend jittor --output "$STATE/nlp-jittor"
```

For longer continuous training, add `--cycles 100 --epochs 2 --warmup-steps 30`.
Each epoch repeats the three selected batches 100 times: 600 total steps,
with the first 30 excluded from statistics. This remains a performance
experiment repeating real batches, not complete MRPC training.
`--warmup-steps` overrides `--warmup-epochs`; otherwise whole epochs are
excluded. `--window-steps 30` controls windows reporting median, P95,
throughput and first/last loss, alongside all per-step times and losses.
Nonfinite loss fails the run. Install `nvidia-ml-py`; NVML samples this
process's device memory outside the timed interval at window boundaries
to reveal memory drift. These discrete samples are not peak memory.
Record and compare each physical device separately, including 4090 and
5090; never form a framework speed ratio from different GPUs.
Prefer a GPU UUID in `CUDA_VISIBLE_DEVICES` and check the actual name with
e.g. `--expected-device 'NVIDIA GeForce RTX 5090'`: CUDA's default numbering
can differ from `nvidia-smi`. Results also record loaded CUDA library paths.

On Linux, samples also include the current CPU frequency and GPU SM clock;
results record CPU affinity and actual utilization clamps. Matching affinity
does not guarantee matching CPU frequency: inspect these fields before
comparing. Where supported, prefix **both** launch commands with
`uclampset -m 1024 -M 1024`, then verify stable sampled frequencies.
This constrains the process and does not guarantee fixed hardware clocks.
Clock and memory sampling happens outside step timing. Preserve timings when
frequencies are unknown or differ materially, but do not attribute the gap
directly to the frameworks.

The timer synchronizes at step boundaries and includes data transfer, forward,
backward, scheduling, optimizer update and gradient clearing. Unlike intervals
between optimizer calls, it excludes the evaluation gap between epochs. Run
once to populate the JIT cache and repeat for the warm result. Increase
`--warmup-epochs` if allocator or kernel-selection transients have not settled.
`--phases`
adds synchronization around forward/backward/update for attribution; report
that diagnostic separately from ordinary throughput. `--profile-step 9`
saves a Python call profile and, on Jittor, a native operator/device trace.
`--metric /path/to/glue.py` uses a locally cached official metric script.

For numerical validation, use `--parity --epochs 1` in the Torch environment,
then the same arguments in Jittor with
`--initial-state "$STATE/reference/initial.safetensors"`. Dropout is disabled
on both sides for this check. Every parameter gradient and updated parameter
is saved after each step, together with losses and device/fallback identity.
Integer token inputs have no input gradient. These snapshots are large and
their I/O is deliberately excluded from performance claims.

```bash
python tools/compare_nlp.py --reference "$STATE/reference" \
  --candidate "$STATE/candidate" --output "$STATE/nlp-parity.json"
```

The comparison rejects missing tensors, mismatched shapes/dtypes, nonfinite
values and tolerance failures. Raw profiles, snapshots and run records belong
outside the repository; record measured findings in the task issue/PR.

## CPU three-step task

Measure the three-step CPU training task, including setup and tensor materialization. Run correctness comparison first, then use matching dimensions, thread count and hardware for timing.

```bash
python tools/benchmark.py --backend jittor --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-jittor.json"
python tools/benchmark.py --backend torch --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-torch.json"
```

Reports contain individual samples and median wall time. Choose representative workload dimensions before setting performance targets.
