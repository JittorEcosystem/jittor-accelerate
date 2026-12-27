# Tests and acceptance

[中文](testing.md)

Run the original official tests in each environment:

```bash
python tools/run_upstream_tests.py --backend jittor --output "$STATE/official-jittor.json"
python tools/run_upstream_tests.py --backend torch --output "$STATE/official-torch.json"
```

`--node` selects a locked official node and may be repeated. Default nodes are listed below. Official configuration and conftest files are retained; installed runtime module hashes must match the upstream pin.

Pass `--device cpu` (default) or `--device cuda` to both official runners and `examples/offline_training.py`. Use independent interpreters on the same host and, for CUDA, the same GPU UUID with TF32 off. The official suite keeps its own device choices and skips; running it in a CUDA environment does not move CPU-only assertions to CUDA. Import each pair separately with `tools/record_results.py --candidate-tests ... --oracle-tests ... --candidate-example ... --oracle-example ...`. Only the current Jittor commit determines official unit-test status. Earlier unit tests remain in the archive.

Official examples execute independently in a clean checkout of the pinned commit; records carry the pinned source, the complete command, the log digest, observed device placement and the server fallback count:

```bash
python tools/run_example.py --backend jittor --device cpu --task examples/nlp_example.py \
  --checkout "$UPSTREAM" --cache-root "$STATE/jittor-cpu" \
  --output "$STATE/runs/nlp-jittor.json" --log "$STATE/logs/nlp-jittor.log"
python tools/record_example.py --run "$STATE/runs/nlp-jittor.json"
```

Independent native PyTorch runs of the same configuration are recorded with `--backend torch`; `tools/compare_examples.py` compares the end-of-epoch metrics found in both logs and `tools/record_example.py --comparison` writes the comparison. Unexecuted examples stay unverified; failed records keep both the error and the log digest.

For each official example task and device, the generator looks for Jittor runs in `support/results.json` at the `core_commit` in `upstream/lock.json`. If there are none, it checks `previous_core_commits` from newest to oldest and uses the first commit with runs. Only runs at that commit count. A passing representative configuration earns Verified. Runs with no passes give Blocked. Unverified means there are no runs. A current run immediately supersedes historical results, so an older pass cannot mask a newer failure.

The validation page names the tested commit and flags any pending rerun on the current commit. Each record’s `framework_source_commit`, when present, must match its `core_commit`. Historical records and patches retain their original sources.

CUDA examples run single-GPU `accelerate launch` on a compute node; the recorded `environment` fixes `USE_TORCH_XLA=0` and `DS_ACCELERATOR=cuda` (`DS_ACCELERATOR=cpu` for CPU runs). The Jittor shim ships a `torch_xla` stub that accelerate would otherwise detect as XLA, and accelerate's `prepare` imports an installed DeepSpeed, whose accelerator probe reads `torch.mps`. These variables only select the declared device; they change neither example nor framework bytes. Numerical parity probes take `--device cpu|cuda` and move the same model, batch and artifacts to the requested device.

When an example must run on a declared patch, pass `--framework-patch <manifest.json>` to `run_example.py`. The manifest fixes the base core commit, the fix pull requests (upstream `Jittor/jittor` or the development fork `uyzhang/jittor`) and the base and patched sha256 of every patched file; files added by the patch use `base_sha256: null` and must be absent from the base tree. The runner verifies the base source and the installed framework before recording the manifest digest; `--note` records the declared scope or exclusions of that execution (for example the fallback used when an optional operator is unavailable). Such passing records are verified in the support table, and the validation page names the patch sources and the pending integration pull request; re-pin and rerun after that integration merges.

The declared acceptance scope for an example task is the official example completing end-to-end at its documented configuration (L1): the process exits normally, the log completes and the backend reports zero fallback, which is recorded as verified for that device. The independent native PyTorch first-step numerical parity (identical weights and fixed batch; outputs, every parameter gradient and the input gradient under declared atol/rtol) and the note about differing RNG streams are supplementary evidence, not a precondition for L1. The same applies to the functional parity of launch-configuration examples. Passing records on a declared patch are also verified, with the pending Jittor pull request and patch digest named. Each device cell is marked from its own evidence; missing hardware does not block other devices.

- `tests/test_utils.py::UtilsTester::test_send_to_device`
- `tests/test_utils.py::UtilsTester::test_listify`
- `tests/test_optimizer.py::CPUOptimizerTester::test_accelerated_optimizer_pickling`
- `tests/test_utils.py::UtilsTester::test_honor_type`
- `tests/test_utils.py::UtilsTester::test_find_device`
- `tests/test_utils.py::UtilsTester::test_pad_across_processes`
- `tests/test_utils.py::UtilsTester::test_convert_to_fp32`



<a id="acceptance-criteria"></a>

## Acceptance criteria

| Level | Evidence |
|---|---|
| L1 | Selected official API completes; setup/call/teardown all pass. |
| L2 | Independent native reference, identical weights/inputs/dtype/device; outputs, all parameter/input gradients; declared atol/rtol. |
| L3 | Three-step loss, parameter and gradient trajectories; checkpoint restoration where applicable. |
| L4 | Representative sizes, synchronized timing, memory and declared performance targets. |

Select a runnable representative configuration per task, recording model/checkpoint, size, dtype, physical device, tolerances and target level. Other variants remain unverified. CPU, CUDA, ROCm and Ascend are validated separately. Record actual tensor placement and zero fallback for tested nodes and workers.

The local example uses a Linear model, fixed weight 0.25 and bias 0.1, SGD lr=0.05, three steps, batch=4, width=2, float32; atol=1e-6 and rtol=1e-5. Accelerate runs prepare/backward/optimizer. Each step checks the dtype and placement of outputs, loss, input and parameter gradients and updated parameters before copying their values to CPU for comparison.

Unverified: matching execution evidence is missing. Partially verified: listed configurations have passed. Blocked: a recorded prerequisite or failure remains. Skips and expected failures are recorded separately.

[Current results](validation.en.md)

The nightly CPU workflow reruns the five currently passing official nodes and the three-step numerical example. The default runner selection also includes the two documented nested/fullgraph limitations.

The support table shows NVIDIA / CUDA, AMD / ROCm and Ascend. CPU remains available for internal regressions and numerical comparisons, with existing CPU evidence retained in validation records; CPU acceptance is not a prerequisite for each example. Validate CUDA directly against independent native PyTorch on the same device, and follow the same rule for ROCm and Ascend. Forward outputs, relevant parameter and input gradients, tolerances, actual device placement and zero fallback remain required.

## Training protocol regressions

Execution copies of the framework's Accelerate training-control and scaler-protocol cases are maintained under `tools/validation/`. `tools/run_integration_tests.py` selects CPU/CUDA explicitly, verifies the pinned upstream and installed framework source, and records setup/call/teardown, skips, failures and fallback counters for every node. Native PyTorch uses an independent interpreter; the candidate installs matching core/compat packages.

```bash
python tools/run_integration_tests.py --backend jittor --device cpu --output "$STATE/integration-candidate.json"
python tools/run_integration_tests.py --backend torch --device cpu --output "$STATE/integration-reference.json"
```

For CUDA, select `cuda` and execute both runtimes within the same physical device allocation. Host tooling tests run separately from these real-runtime cases. Protocol regressions do not expand official-example acceptance.

CUDA protocol comparisons must use the same synchronization configuration on both sides. `run_integration_tests.py` records `CUDA_LAUNCH_BLOCKING`, and the importer distinguishes runtime, device and synchronization configuration. Failures remain findings; a passing synchronous profile does not grant asynchronous-profile support.

## Hosted CI and local runtime delivery

The push/PR integration-contract workflow is a host check. The scheduled/manual CPU runtime workflow defines temporary paths in a step, where the runner context is available. Its numerical run requires the exact core revision in `upstream/lock.json` to be downloadable; while that integration revision is unpublished, reproduce it with the matching local wheel delivery. Host success does not mean that scheduled runtime provisioning or CPU/CUDA acceptance ran on GitHub.

The [prior-framework evidence archive](../support/prior-framework-evidence.json) retains upstream main's additional Ascend records with their original core pins and results-file hash. They require a new run on the current pin before granting current-device acceptance.

## NLP training-step benchmarks

`tools/bench_nlp.py` defaults to `--execution official-eager`, running the pinned
upstream NLP training function. `--execution step-eager` and
`--execution compiled-step` use the equivalent training step in
`tools/nlp_step_loop.py`: the same BERT model, real MRPC batches, AdamW and learning
rate schedule. Compiled mode puts forward, backward, updates and gradient clearing
in one callable, reused per input signature. Report these modes separately;
compiled results do not establish unmodified official eager performance.

Increase steps within each epoch with `--cycles`, exclude warmup with
`--warmup-steps`, and report consecutive windows with `--window-steps`. Steady
latency includes data preparation, device transfer, the training step, scheduler
update and final synchronization. Raw records retain initial compilation costs.
`--parity --initial-state PATH` disables ordinary and attention dropout and saves
all gradients, parameters and input fingerprints for numerical comparison.
Performance runs omit `--parity`. Compiled mode keeps observation and file IO
outside the captured function.
Numerical runs also save pre-update `logits-N.safetensors` with classification
logits and the actual labels. By default the training step returns independent logits and
gradient snapshots so observation cannot recompute them after an optimizer write.
These files support independent cross-entropy reconstruction, probability and
prediction comparisons; ordinary timing does not create these snapshots.
In `step-eager` or `compiled-step`, use `--parity-shared-snapshots` to copy every gradient to
preallocated buffers before the update, then save CPU copies before the next step.
Input signatures share these buffers instead of retaining a full gradient copy
in every captured graph. Observation reads the persistent buffers directly rather
than returning the whole gradient tuple for replay to copy again. Buffer views are
overwritten by the next call and must not be held across steps. This changes neither training precision,
computation, updates nor pointwise tolerances; it is not a throughput option.
`compare_nlp.compare_files` additionally records the reference norm, error norm
and relative L2 over every element without changing pointwise pass criteria.
Accepting bounded FP32 differences requires a separate record of independent
high-precision checks at identical states, multistep outputs/updates and validation
metrics. Preserve the original failed strict comparison.
Only `--phases` adds a synchronization after data fetching; ordinary timing
synchronizes at step boundaries and preserves overlap within the step. Learning
rate observation happens after timing and records the post-scheduler value,
avoiding an extra GPU clone solely for observation.

NLP accepts `--num-workers` for CPU data workers (default 0). Test the same
worker configurations on both backends and retain each fastest valid reference.
Prefetch, IPC, transfer and per-epoch worker startup stay in the corresponding
timing scope; less data waiting alone does not establish a faster full step.
Exclude `--profile-step` records from single-device and distributed steady
latency and throughput, while preserving the raw per-step records.
Equivalent step modes drain evaluation work and align ranks after each epoch.
Evaluation and rank-wait times are recorded separately and remain in process
wall time; the next training step is timed after this boundary.
`drop_last=True` discards a tail that cannot form a complete global batch;
per-rank epoch steps use the actual sharded floor, including odd batch counts
in short two-device runs. Equivalent step modes accept `--ddp-bucket-cap-mb`
for communication-bucket comparisons. Record it and test the same configuration
on native Torch; this option does not change the pinned official source.

At each window boundary, outside timing, sample process GPU memory, allocator
allocated and reserved bytes, GPU temperature, power and clocks. Jittor also
records pool statistics and live variable/operator counts. Compare matching
shapes and statistics across early and late windows to distinguish memory
growth, retained caches and hardware clock changes. Process memory includes
runtime and device-graph overhead; compare it with the same measure on the
other framework rather than with tensor allocations alone.

The native Torch compiled reference can use `--tensor-learning-rate`, allowing the
scheduler to update a CUDA scalar without recompiling for each Python float LR.
Results record this option separately. CUDA 12.8 comparisons must set both
`TRITON_PTXAS_PATH` and `TRITON_PTXAS_BLACKWELL_PATH` and inspect Triton's selected
assembler; `torch.version.cuda` alone does not identify the compilation tools.

## CV and two-GPU training-step benchmarks

### Additional model architectures

Large models can select the per-process batch explicitly with `--batch-size`:
NLP defaults to 16 and CV to 64. Both frameworks and the corresponding numerical
probe must use the same value; the second dimension of shared CV image fixtures
must match it. Results record local and global batch sizes. Set warmup and window
lengths from the actual steps per epoch, and compare step times at matching batch
sizes. NLP trains all parameters; CV retains the official frozen-backbone protocol.
The pinned NLP script caps each GPU batch at 16 and uses gradient accumulation
for larger requests. For batches above 16, select `step-eager` or `compiled-step`
so each measured step represents one optimizer update.
`bench_cv.py --save-evaluation` saves complete logits, labels, trainable parameters
and buffers for each evaluation epoch, allowing both runtimes to evaluate the same
state. `--audit-training` is diagnostic: it records actual input hashes and LR/betas
before and after every update; do not present audit runs as throughput measurements.
Evaluation snapshots stay outside training-step timing and assess the task impact of FP32 parameter
rounding differences. Ranks finish writing snapshots before synchronizing for the next
epoch. The report lists snapshot time separately from evaluation and rank waits.
Preserve failed strict gradient and parameter checks;
similar task outputs do not automatically turn them into passes.

`bench_nlp.py --model CHECKPOINT` selects both the sequence classifier and the
tokenizer used by the official data loader. `--model-revision SHA` pins a Hub
commit; an immutable local model directory is also accepted. Decoder classifiers
without padding reuse EOS without adding a vocabulary entry, and training models
disable unused KV caches. Both frameworks must share the checkpoint, tokenizer,
real inputs and initial classifier state; equal random seeds alone do not prove
equal weights. Records include the model, tokenizer input fields and initial-state digest.
When a parity run exports `initial.safetensors`, the record includes its SHA-256
so the comparator can match the run that loads it with `--initial-state`.

`bench_cv.py --model TIMM_MODEL` and `cv_parity.py --model TIMM_MODEL` select the
same model. They retain 224×224 inputs, a frozen backbone, trainable
`get_classifier()` parameters and training-mode buffer updates. When
`--initial-state` supplies the complete state, pretrained weights are not
downloaded again. Loading is strict and normalization uses that model's mean/std.
Buffer and classifier names need not match ResNet.
The feature compiler forwards the original positional and keyword arguments,
including ViT's `attn_mask`. Training and evaluation keep separate runners, while
the classifier remains outside the no-gradient region.

Swin window attention defaults to ordinary matrix operations in timm. Set the
public `TIMM_FUSED_ATTN=2` configuration on both frameworks to test the library's
experimental SDPA path, checking numerical parity again before timing it.
Records retain both the environment setting and each attention module's actual
`fused_attn` value. Report configurations separately and use the fastest valid
native mode among those tested; enabling it only for the candidate and comparing
against a slower native configuration is not an accepted comparison.

Enabling SDPA does not prove that FlashAttention ran. `bench_cv.py` and
`cv_parity.py` accept `--mixed-precision bf16` to explicitly enable BF16 autocast
while retaining FP32 parameters; report these results separately from default
FP32 measurements. For FlashAttention parity, use `cv_parity.py
--mixed-precision bf16 --attention-reference flash`: native Torch allows only its
Flash backend, and Jittor requires official sources configured through
`JITTOR_FLASH_ATTN_JITTOR_SRC`, actual Flash hits, no implicit FP32 downcast and no
other attention path. Serialize the first source compilation and retain the
source commit, CUDA compiler and actual device identities. Verify the CUDA
kernels executed by both frameworks before reporting throughput; switch values
and successful imports are insufficient evidence.

Numerical probes disable ordinary dropout, direct probability fields such as T5
attention dropout, and timm DropPath, and select native math SDPA as the reference.
Timing retains the model's training configuration and default attention backends.
Compare losses, all relevant gradients, updated parameters and
buffers on the actual device before reporting warm performance. Preserve
unsupported cases, compiler refusals and numerical failures separately; another
model's pass is not evidence for them. Model variants are adapted local
benchmarks, not modifications or broader acceptance of the pinned official example.

`tools/bench_cv.py` retains the pinned example's PetsDataset, real JPEGs,
split, 224×224 transforms, pretrained ResNet50d, frozen backbone, trainable
classifier and Adam / OneCycleLR. This is an equivalent loop, not the unchanged
official script. `--execution eager` uses ordinary calls; `compiled-features`
compiles only frozen `forward_features`. The classifier and training updates
still run normally; training BatchNorm keeps updating statistics and counters.

Both stacks explicitly set `cudnn.benchmark=False` for reproducible convolution
algorithm selection. Probes and timings default to FP32 with TF32 disabled.

`compiled-step` compiles forward, backward, Adam updates and gradient clearing
together. Fetch/transfer and the original OneCycleLR schedule remain outside
the callable and inside measured step time. Both stacks can use this mode.
Native Torch keeps scheduled LR/betas in stable CUDA scalar holders to avoid
recompiling each schedule value; model and gradient dtype remain FP32. Numerical
probes return copies of pre-update gradients and check updated parameters and
every buffer. Retain valid native eager, feature-compiled and whole-step results
and use the faster reference. Whole-step mode rejects `--phases`; stage barriers
are diagnostic instrumentation for the other execution modes.

`--cycles` repeats complete shuffled passes inside each epoch, decoding and
transforming images again. `--warmup-steps` excludes warmup; raw records retain
initial compilation. Timings include iterator creation, fetching, transfer,
training, optimizer, scheduler and synchronization. Evaluation is separate.
Match worker counts and CPU budgets per rank; change `--num-workers` for both
implementations. Rank `wall_seconds` covers training and evaluation; the
launcher's field covers entire subprocess lifetimes.
Use `--persistent-workers` on both sides to reuse training workers; evaluation
keeps separate iterators. Epoch transitions remain in the raw timings. Report
whether workers are reused so restart stalls are visible separately from GPU work.

For a cross-framework fairness audit, use `--shared-input-pipeline --initial-state PATH`.
The common PIL / NumPy path selects crops by pass and sample index, with
log-uniform aspect ratios, identical interpolation, pixel scaling and sample
order. Every visit still decodes the JPEG. Results record hashes of the input
plan, implementation and initial state. Framework transforms use independent
implementations; matching argument names do not establish equal pixels or
distributions. Compare `compiled-features` on both sides and retain valid native
Torch eager results, distinguishing matched modes from faster configurations.
Report warm step timing, whole training epochs including observation, cold
compilation and evaluation separately. Alternate reruns for small differences;
one run does not establish a universal winner.
Step timing here is latency with synchronization at every step boundary, not
throughput without per-step synchronization. Excluding cold compilation also
does not establish first-run wall time or full unmodified official-script runtime.

`tools/cv_parity.py` takes external shared safetensors weights and real cropped
images and labels. At every step it saves pre-update logits and labels in
`logits-N.safetensors`, classifier gradients, updated parameters and BatchNorm
buffers. It also verifies that frozen parameters remain unchanged. With two
ranks, each rank selects different images and compares against the independent
Torch run's same rank. `tools/compare_cv.py` uses general FP32 L2 budgets,
`atol=1e-5, rtol=1e-4`, including for logits. Labels and integer counters must
match exactly. A missing or empty prediction snapshot fails comparison.
Keep stricter runs and their failures separate from the default results.
Collect snapshots separately from timing runs.
Native Torch `--fp64-reference` diagnoses near-zero gradient rounding and
optimizer amplification. It is excluded from FP32 timing comparisons, and the
comparison tool rejects trajectories with different dtypes.

`tools/bench_distributed.py` launches one or two real CUDA ranks with independent
compilation caches, CPU affinities, rank metadata and an external timeout.
`--example nlp` / `cv` run their timing tools; `cv-parity` saves numerical
trajectories. Supply MPI-free NCCL include / library paths explicitly.

```bash
python tools/bench_distributed.py --backend jittor --example cv --python "$CANDIDATE_PYTHON" \
  --gpus "$GPU_UUIDS" --cpus "$RANK_CPU_AFFINITIES" --cache-roots "$RANK_CACHES" \
  --output "$STATE/cv-two-ranks" -- --checkout "$UPSTREAM_CHECKOUT" \
  --data-dir "$PETS_IMAGES" --execution compiled-features --cycles 32 \
  --warmup-steps 736 --num-workers 8
```

Default per-device batches are NLP 16 and CV 64, giving global batches of 32 and
128 on two GPUs. Aggregate each step using the maximum of corresponding rank
records, also reporting the slowest rank's mean. Global throughput is global
batch divided by aggregate step time. Weak scaling efficiency is two-device
throughput divided by twice single-device throughput. Match precision, execution
mode and CPU budget per rank for the single-device reference. Record physical
hardware, interconnect, compilation, tail timings and memory; heterogeneous
pairs, different precisions and statistics are separate comparisons.

NLP `--ddp-diagnostics` records actual synchronization calls, tensor counts,
native group arguments and legacy call sites. Run diagnostics separately from
final acceptance measurements. Keep JSON, raw logs and arrays outside Git;
record execution conclusions and unresolved findings in GitHub issues / PRs.
