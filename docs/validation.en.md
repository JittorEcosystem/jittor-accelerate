# Validation records

[中文](validation.md) · [English](validation.en.md)

Ordered by recommended implementation priority; complete the tasks above first.

[Support](support.en.md) · [Acceptance criteria](testing.en.md#acceptance-criteria)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 7 selected official nodes | Partially verified | jittor: 5/7 passed; torch: 7/7 passed | Remaining official tests and distributed workers |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

Selected nodes: `tests/test_utils.py::UtilsTester::test_send_to_device`, `tests/test_utils.py::UtilsTester::test_listify`, `tests/test_optimizer.py::CPUOptimizerTester::test_accelerated_optimizer_pickling`, `tests/test_utils.py::UtilsTester::test_honor_type`, `tests/test_utils.py::UtilsTester::test_find_device`, `tests/test_utils.py::UtilsTester::test_pad_across_processes`, `tests/test_utils.py::UtilsTester::test_convert_to_fp32`

- `tests/test_utils.py::UtilsTester::test_pad_across_processes`: [Nested tensors lack full Tensor identity (KI-COMPAT-003)](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/agent/manuals/known-issues.md#ki-compat-003-a-nested-tensor-is-not-a-tensor)
- `tests/test_utils.py::UtilsTester::test_convert_to_fp32`: [torch.compile(fullgraph=True) is not implemented](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/compat/torch/installers/compiler.py#L48)

<a id="task-7e6f9886bced"></a>

## Text classification training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 2.09e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/nlp_example.py)

Recorded runs:

- `examples/nlp_example.py` (jittor, cpu, world_size 1, no): **passed**; 2063.6s; log `12a9a83aaf25ac4eff21c559ac151cd445cc3ab1ec8f2a2e4e45d27f974d0427`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/nlp_example.py --cpu --mixed_precision no`
- `examples/nlp_example.py` (torch, cpu, world_size 1, no): **passed**; 1542.6s; log `8d36e93f518c65006e33d134ff9d33a4fc050a1a0f8c5c9966008a778b0be5e1`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/nlp_example.py --cpu --mixed_precision no`

- Per-step parity (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 2.09e-06; atol 1e-05, rtol 0.0001

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-9f0ff3684dab"></a>

## Image classification training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/cv_example.py)

Recorded runs:

- `examples/cv_example.py` (jittor, cpu, world_size 1, no): **failed**; 600.0s; log `c971f572d57bcd3c228f51c516195f2c55305798c38297c0628b8057117656d5`; error `execution exceeded the run timeout while training (no epoch completed)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --cpu --mixed_precision no`
- `examples/cv_example.py` (jittor, cuda, world_size 1, no): **failed**; 9.3s; log `4ae640cc25fad65d8b356b443306d687f1ad0cb821126e013d14598003cc7da8`; error `native Jittor CUDA segfault in jit_utils_core (crashed during startup/training); one attempt completed 3 epochs with exit 0`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18087 (patched: compat/shim/resources/stubs/torchvision/__init__.py, compat/torch/installers/data.py, compat/torch/installers/nn/extras.py); re-pin and rerun after merge.

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18089 (patched: compat/shim/resources/stubs/torchvision/__init__.py, compat/torch/installers/data.py, compat/torch/installers/nn/extras.py); re-pin and rerun after merge.

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18092 (patched: compat/shim/resources/stubs/torchvision/__init__.py, compat/torch/installers/data.py, compat/torch/installers/nn/extras.py); re-pin and rerun after merge.

<a id="task-ebb201a6c982"></a>

## Training launch configuration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; functional parity 5 state fields | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/config_yaml_templates)

Recorded runs:

- `examples/config_yaml_templates/run_me.py` (jittor, cpu, world_size 1, no): **passed**; 4.0s; log `3a1cf41d4a81d18bb349d8e2b93473c5915c162079aa6a685874dffe66799322`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cpu.yaml examples/config_yaml_templates/run_me.py`
- `examples/config_yaml_templates/run_me.py` (torch, cpu, world_size 1, no): **passed**; 251.3s; log `0d4763dbadc8fbbb2f91c5862c285f98f42098ce039c5ce3d9f9e7bc9d731c86`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cpu.yaml examples/config_yaml_templates/run_me.py`

- Functional parity (Accelerator state from the same launch config): 5 fields matched, output digest 3fbf272e0e349113dd7d8e8d300809d28c0b15a8d03f84287230bdc0e9e7c633

<a id="task-4d78c33f6365"></a>

## Gradient accumulation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 2.09e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/gradient_accumulation.py)

Recorded runs:

- `examples/by_feature/gradient_accumulation.py` (jittor, cpu, world_size 1, no): **passed**; 37.2s; log `4acea821916d8812b0596b44175785d8ddc816590eedc12ac4f9c10dba34be0c`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`
- `examples/by_feature/gradient_accumulation.py` (torch, cpu, world_size 1, no): **passed**; 312.4s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`

- Per-step parity (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 2.09e-06; atol 1e-05, rtol 0.0001

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-23ec68d05d8c"></a>

## Checkpoint saving and restoration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 2.09e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/checkpointing.py)

Recorded runs:

- `examples/by_feature/checkpointing.py` (jittor, cpu, world_size 1, no): **passed**; 183.3s; log `d734d9d1d3896ac3218061d868406aafd2d9dc06383d732e3b12b2f9c8517345`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --cpu --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`
- `examples/by_feature/checkpointing.py` (torch, cpu, world_size 1, no): **passed**; 246.7s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --cpu --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`

- Per-step parity (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 2.09e-06; atol 1e-05, rtol 0.0001

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-3d37e4862cb5"></a>

## Experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 2.09e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/tracking.py)

Recorded runs:

- `examples/by_feature/tracking.py` (jittor, cpu, world_size 1, no): **passed**; 182.3s; log `9d67084af2899ee2d5de19fc9a67c1cf7c78b9c8da725a92f33d8cc610577160`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --cpu --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`
- `examples/by_feature/tracking.py` (torch, cpu, world_size 1, no): **passed**; 247.6s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --cpu --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`

- Per-step parity (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 2.09e-06; atol 1e-05, rtol 0.0001

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-001b150cf380"></a>

## Multiprocess metrics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 2.09e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/multi_process_metrics.py)

Recorded runs:

- `examples/by_feature/multi_process_metrics.py` (jittor, cpu, world_size 1, no): **passed**; 37.7s; log `df9913184d6684dc4eaf711dbe8b13edbcba9862d4004cfb30b9d502b030392c`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --cpu --mixed_precision no`
- `examples/by_feature/multi_process_metrics.py` (torch, cpu, world_size 1, no): **passed**; 23.1s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --cpu --mixed_precision no`

- Per-step parity (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 2.09e-06; atol 1e-05, rtol 0.0001

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-623b36d9ba4d"></a>

## Early stopping

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 2.09e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/early_stopping.py)

Recorded runs:

- `examples/by_feature/early_stopping.py` (jittor, cpu, world_size 1, no): **passed**; 120.1s; log `87e535213d0b622c1a1bd5b50343d7ccc129192325964f8631787996f6d1d5a3`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --cpu --mixed_precision no`
- `examples/by_feature/early_stopping.py` (torch, cpu, world_size 1, no): **passed**; 372.8s; log `76b0bca84e2173ce29b9f8b9ac283a7648d6feea4a1e30a41fd9ae82948b8a6a`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --cpu --mixed_precision no`

- Per-step parity (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 2.09e-06; atol 1e-05, rtol 0.0001

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-3c2931c28157"></a>

## Cross-validation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/cross_validation.py)

Recorded runs:

- `examples/by_feature/cross_validation.py` (jittor, cpu, world_size 1, no): **passed**; 2399.0s; log `88d3db5201f33535a0a2220160fd2a8ea94ac4f9b5e34186f4ac49534a0b2d7f`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --cpu --mixed_precision no --num_folds 2`
- `examples/by_feature/cross_validation.py` (torch, cpu, world_size 1, no): **passed**; 1778.9s; log `9b239dba0df883908c29c2fc6c49dfe29614109a3217ac5e7b5c7592983701e1`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --cpu --mixed_precision no --num_folds 2`

<a id="task-86bf164d410a"></a>

## Adaptive batch sizing and memory management

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 2.09e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/memory.py)

Recorded runs:

- `examples/by_feature/memory.py` (jittor, cpu, world_size 1, no): **passed**; 38.9s; log `01473b160c2afb7fd68bfd23bf22295373e24152d1507aee433f3373a52f0214`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/memory.py --cpu --mixed_precision no`
- `examples/by_feature/memory.py` (torch, cpu, world_size 1, no): **passed**; 22.7s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/memory.py --cpu --mixed_precision no`

- Per-step parity (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 2.09e-06; atol 1e-05, rtol 0.0001

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-7380eb5eb7ea"></a>

## DeepSpeed configured training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/deepspeed_with_config_support.py)

Recorded runs:

- `examples/by_feature/deepspeed_with_config_support.py` (jittor, cpu, world_size 1, no): **passed**; 291.6s; log `426a1acf6c279a8511509526789914d10d236399930906ce6baf856ff42a3608`; note: `Declared out of scope: the optional deepspeed_shm_comm op cannot build because the shim ATen headers do not implement TORCH_LIBRARY_IMPL; DeepSpeed's documented gloo fallback is used. Declared scope: DeepSpeed Zero Stage-2 settings adapted for the CPU backend (fp16/bf16 disabled, no optimizer CPU offload; allgather/reduce-scatter/overlap/contiguous gradients enabled), 2 optimization steps with eva`; `/home/yizhang/envs/jittor-accelerate/bin/python /home/yizhang/.local/state/jittor-accelerate/wrappers/deepspeed_zero2_cpu.py examples/by_feature/deepspeed_with_config_support.py --config_name /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/tiny-gpt2 --tokenizer_name bert-base-cased --train_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/corpus.txt --validation_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/validation.txt --block_size 64 --per_device_train_batch_size 2 --per_device_eval_batch_size 2 --max_train_steps 2 --num_train_epochs 1 --learning_rate 5e-4 --lr_scheduler_type linear --num_warmup_steps 1 --output_dir /home/yizhang/.local/state/jittor-accelerate/output/deepspeed-zero2`

- Bounded by the declared Jittor compat patch from `3a4a6e5e8fdf1d183d9e1e8f8eaee55e2c73fd40` (sources: https://github.com/Jittor/jittor/pull/18079, https://github.com/Jittor/jittor/pull/18084, https://github.com/Jittor/jittor/pull/18085, https://github.com/Jittor/jittor/pull/18087, https://github.com/Jittor/jittor/pull/18089, https://github.com/Jittor/jittor/pull/18090, https://github.com/Jittor/jittor/pull/18092, https://github.com/Jittor/jittor/pull/18093, https://github.com/Jittor/jittor/pull/18094, https://github.com/Jittor/jittor/pull/18095, https://github.com/uyzhang/jittor/pull/1, https://github.com/uyzhang/jittor/pull/4); 33 files (14 added); re-pin and rerun after the upstream integration merges.

<a id="task-2b5614e83908"></a>

## FSDP training and peak memory tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/fsdp_with_peak_mem_tracking.py)

Recorded runs:

- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cpu, world_size 1, no): **failed**; 5.8s; log `f887d03e0214207f56df5334facdfabdbfe81bf822b4f07b75b5e3a25cb1c4de`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/by_feature/fsdp_with_peak_mem_tracking.py', '--cpu', '--mixed_precision', 'no']' returned non-zero`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/fsdp_with_peak_mem_tracking.py --cpu --mixed_precision no`

<a id="task-4c87855a4d6a"></a>

## Local SGD training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 2.09e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/local_sgd.py)

Recorded runs:

- `examples/by_feature/local_sgd.py` (jittor, cpu, world_size 1, no): **passed**; 70.7s; log `39b3eb09b64049c2d79fc8c2bd75f8c9fdab93df4f1c5eb8cbb5c460f2c6b83b`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --cpu --mixed_precision no --local_sgd_steps 2`
- `examples/by_feature/local_sgd.py` (torch, cpu, world_size 1, no): **passed**; 26.5s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --cpu --mixed_precision no --local_sgd_steps 2`

- Per-step parity (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 2.09e-06; atol 1e-05, rtol 0.0001

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-1ec97a9a830a"></a>

## DDP communication hooks

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 2.09e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/ddp_comm_hook.py)

Recorded runs:

- `examples/by_feature/ddp_comm_hook.py` (jittor, cpu, world_size 1, no): **passed**; 191.1s; log `c066f964d702268d0536ae5ff67b1a5a48dc49556f5cb3963dde8b2681ca1751`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --cpu --mixed_precision no`
- `examples/by_feature/ddp_comm_hook.py` (torch, cpu, world_size 1, no): **passed**; 319.1s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --cpu --mixed_precision no`

- Per-step parity (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 2.09e-06; atol 1e-05, rtol 0.0001

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-7f52ce8b0a9e"></a>

## Schedule-free optimization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/schedule_free.py)

Recorded runs:

- `examples/by_feature/schedule_free.py` (jittor, cpu, world_size 1, no): **passed**; 406.0s; log `cbc9f51b245e77978f7bb34d557b3244d07884e6334fb5ae7a66bf9956d01965`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/schedule_free.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18088 (patched: compat/torch/installers/tensor/method_api.py, compat/torch/installers/tensor/methods.py, compat/torch/optimizer_api.py, compat/torch/optimizer_state.py); re-pin and rerun after merge.

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18090 (patched: compat/torch/installers/tensor/method_api.py, compat/torch/installers/tensor/methods.py, compat/torch/optimizer_api.py, compat/torch/optimizer_state.py); re-pin and rerun after merge.

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18091 (patched: compat/torch/installers/tensor/method_api.py, compat/torch/installers/tensor/methods.py, compat/torch/optimizer_api.py, compat/torch/optimizer_state.py); re-pin and rerun after merge.

<a id="task-49a7112ea6c8"></a>

## FSDP2 multidimensional parallel training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/nd_parallel.py)

Recorded runs:

- `examples/fsdp2/nd_parallel.py` (jittor, cpu, world_size 1, no): **failed**; 6.7s; log `63291b1197f3dc4079517c051c6d60c6222bbde79d28fe7eb1ba6c353f22811c`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/fsdp2/nd_parallel.py', '--cpu', '--mixed_precision', 'no']' returned non-zero exit status 2.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/nd_parallel.py --cpu --mixed_precision no`

<a id="task-0344e22be5da"></a>

## Remote multi-GPU launch

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/multigpu_remote_launcher.py)

Recorded runs:

- `examples/multigpu_remote_launcher.py` (jittor, cpu, world_size 1, no): **failed**; 2.8s; log `1e7c0c152e1148baf214ba183ad1888ac882e093458af7c1a11d26365659ce64`; error `ModuleNotFoundError: No module named 'runhouse'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/multigpu_remote_launcher.py --cpu --mixed_precision no`

<a id="task-4679193ca76a"></a>

## Megatron GPT pretraining

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/megatron_lm_gpt_pretraining.py)

Recorded runs:

- `examples/by_feature/megatron_lm_gpt_pretraining.py` (jittor, cpu, world_size 1, no): **failed**; 7.5s; log `a861863f509e96b857f2586b31e2f0c6d079f09151a802f603ede1ea1aeaffc6`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/by_feature/megatron_lm_gpt_pretraining.py', '--cpu', '--mixed_precision', 'no']' returned non-zero`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/megatron_lm_gpt_pretraining.py --cpu --mixed_precision no`

<a id="task-a1961a4bd7da"></a>

## Distributed text generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/phi2.py)

Recorded runs:

- `examples/inference/distributed/phi2.py` (jittor, cpu, world_size 1, no): **passed**; 457.4s; log `6b03d7741e309ebaa46a792aa9a1e7057627ab909c18aa70b093f1e991a4f19d`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/phi2.py`

<a id="task-53d4b7b93f49"></a>

## Distributed image generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_image_generation.py)

Recorded runs:

- `examples/inference/distributed/distributed_image_generation.py` (jittor, cpu, world_size 1, no): **failed**; 124.7s; log `849586c15ff0c56125ab56bd4b05671b013732619e563c7418573004a591e556`; error `ModuleNotFoundError: No module named 'fire'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_image_generation.py`

<a id="task-464ec7825ae2"></a>

## Distributed speech generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_speech_generation.py)

Recorded runs:

- `examples/inference/distributed/distributed_speech_generation.py` (jittor, cpu, world_size 1, no): **failed**; 6.6s; log `7a6adebc74e4e57c29c7105872301bafef0bb73e9caf8e49dc32d71346b790a8`; error `ModuleNotFoundError: No module named 'fire'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_speech_generation.py`

<a id="task-a795cb3d2f46"></a>

## Distributed image understanding

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/florence2.py)

Recorded runs:

- `examples/inference/distributed/florence2.py` (jittor, cpu, world_size 1, no): **failed**; 6.2s; log `bf19b339792c05dd50d81e957930343a079a3f5ae0349c7a0213da6d17a5f753`; error `ModuleNotFoundError: No module named 'fire'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/florence2.py`

<a id="task-e740c0a25ef2"></a>

## Distributed video understanding

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/llava_next_video.py)

Recorded runs:

- `examples/inference/distributed/llava_next_video.py` (jittor, cpu, world_size 1, no): **failed**; 4.2s; log `8c5ee7b74f7dab7bd81340168832e3c9edcab8cd5cf9f87598f9d02b98f7183c`; error `ModuleNotFoundError: No module named 'av'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/llava_next_video.py`

<a id="task-08407fa1e6f4"></a>

## Pipeline-parallel inference

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/pippy)

Recorded runs:

- `examples/inference/pippy/bert.py` (jittor, cpu, world_size 1, no): **passed**; 208.3s; log `210f408c45f1b3800b15feed4306a597711e4bf596c2be54676af45d90c6d9c8`; note: `Declared scope: official pippy/bert.py via accelerate launch --cpu --num_processes 1 --mixed_precision no; single-stage single-process pipeline (APPROXIMATE: eager torch.export artifact and single-stage GPipe; multi-stage and multi-rank are refused by design). USE_TORCH_XLA=0 is required because the compat tree publishes an XLA emulation API that accelerate would otherwise select, calling build_st`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/pippy/bert.py`

- Bounded by the declared Jittor compat patch from `26f445822d676c3113aa0790156999d64dd666f6` (sources: https://github.com/Jittor/jittor/pull/18079, https://github.com/Jittor/jittor/pull/18084, https://github.com/Jittor/jittor/pull/18085, https://github.com/Jittor/jittor/pull/18087, https://github.com/Jittor/jittor/pull/18089, https://github.com/Jittor/jittor/pull/18090, https://github.com/Jittor/jittor/pull/18092, https://github.com/Jittor/jittor/pull/18093, https://github.com/Jittor/jittor/pull/18094, https://github.com/Jittor/jittor/pull/18095, https://github.com/uyzhang/jittor/pull/1, https://github.com/uyzhang/jittor/pull/4, https://github.com/uyzhang/jittor/pull/5, https://github.com/uyzhang/jittor/pull/6, https://github.com/uyzhang/jittor/pull/7); 40 files (19 added); re-pin and rerun after the upstream integration merges.

<a id="task-f8a0ebb425bf"></a>

## FSDP2 FP8 training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/fsdp2_fp8.py)

Recorded runs:

- `examples/fsdp2/fsdp2_fp8.py` (jittor, cpu, world_size 1, no): **failed**; 16.4s; log `80f7fc1aba119094c664435c6d30a2792560af66784dd22171ab1b1583460a86`; error `ModuleNotFoundError: No module named 'torchao'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/fsdp2_fp8.py --cpu --mixed_precision no`

<a id="task-379971ccd6ab"></a>

## Training profiling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 2.09e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/profiler.py)

Recorded runs:

- `examples/by_feature/profiler.py` (jittor, cpu, world_size 1, no): **passed**; 243.9s; log `5ce6c1c2765c785b484945dce5c4787639103c76bf41bb55dd049bff5773652d`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --cpu --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`
- `examples/by_feature/profiler.py` (torch, cpu, world_size 1, no): **passed**; 289.1s; log `e5aa007be69f6c89ea8fd99d9bdb9482642f61cadc5be089c5e7e0e067e03b5c`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --cpu --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`

- Per-step parity (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 2.09e-06; atol 1e-05, rtol 0.0001

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="offline-training"></a>

## Local training comparison

[examples/offline_training.py](../examples/offline_training.py)

| Device | Selected configuration | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | float32, batch=4, width=2, 3 steps | Partially verified | L3; max abs error=0; atol=1e-06, rtol=1e-05 | Distributed execution and other sizes/dtypes |

<a id="execution-results"></a>

## Execution evidence

- jittor CPU: 5/7 official nodes passed; upstream 1.10.1; framework 2.0.2; AMD EPYC 7763 64-Core Processor; SHA256 `b90b5daf2a82768dc79d0ba197e4ff50ca13c3e4c7ea76e90dd4c1ed17a0722a`.
- torch CPU: 7/7 official nodes passed; upstream 1.10.1; framework 2.11.0+cpu; AMD EPYC 9554 64-Core Processor; SHA256 `11d594ea85ff03b8223714a6721588d34061603187ce9318774ebfba7796b2f5`.
