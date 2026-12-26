# Tests and acceptance

[中文](testing.md)

Run the original official tests in each environment:

```bash
python tools/run_upstream_tests.py --backend jittor --output "$STATE/official-jittor.json"
python tools/run_upstream_tests.py --backend torch --output "$STATE/official-torch.json"
```

`--node` selects a locked official node and may be repeated. Default nodes are listed below. Official configuration and conftest files are retained; installed runtime module hashes must match the upstream pin.

Pass `--device cpu` (default) or `--device cuda` to both official runners and `examples/offline_training.py`. Use independent interpreters on the same host and, for CUDA, the same GPU UUID with TF32 off. The official suite keeps its own device choices and skips; running it in a CUDA environment does not move CPU-only assertions to CUDA. Import each pair separately with `tools/record_results.py --candidate-tests ... --oracle-tests ... --candidate-example ... --oracle-example ...`. Previous pins remain in the evidence archive, not in the current support status.

Official examples execute independently in a clean checkout of the pinned commit; records carry the pinned source, the complete command, the log digest, observed device placement and the server fallback count:

```bash
python tools/run_example.py --backend jittor --device cpu --task examples/nlp_example.py \
  --checkout "$UPSTREAM" --cache-root "$STATE/jittor-cpu" \
  --output "$STATE/runs/nlp-jittor.json" --log "$STATE/logs/nlp-jittor.log"
python tools/record_example.py --run "$STATE/runs/nlp-jittor.json"
```

Independent native PyTorch runs of the same configuration are recorded with `--backend torch`; `tools/compare_examples.py` compares the end-of-epoch metrics found in both logs and `tools/record_example.py --comparison` writes the comparison. Unexecuted examples stay unverified; failed records keep both the error and the log digest.

Every Jittor record names its own `framework_source_commit`. The current integration head is `upstream/lock.json:core_commit`; `previous_core_commits` lists earlier heads whose evidence remains valid. A record may carry either pin, but its `core_commit` and `framework_source_commit` must agree, and the validation page prints the framework source for every record, so evidence from two pins is never silently mixed. Re-run a task at the new head to move its record.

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

Current support states use executions matching the framework commit in `upstream/lock.json`; historical examples and patches retain their own source identity. CUDA protocol comparisons must use the same synchronization configuration on both sides. `run_integration_tests.py` records `CUDA_LAUNCH_BLOCKING`, and the importer distinguishes runtime, device and synchronization configuration. Failures remain findings; a passing synchronous profile does not grant asynchronous-profile support.

## Hosted CI and local runtime delivery

The push/PR integration-contract workflow is a host check. The scheduled/manual CPU runtime workflow defines temporary paths in a step, where the runner context is available. Its numerical run requires the exact core revision in `upstream/lock.json` to be downloadable; while that integration revision is unpublished, reproduce it with the matching local wheel delivery. Host success does not mean that scheduled runtime provisioning or CPU/CUDA acceptance ran on GitHub.

The [prior-framework evidence archive](../support/prior-framework-evidence.json) retains upstream main's additional Ascend records with their original core pins and results-file hash. They require a new run on the current pin before granting current-device acceptance.
