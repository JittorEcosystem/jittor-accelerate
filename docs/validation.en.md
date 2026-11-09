# Validation records

[中文](validation.md) · [English](validation.en.md)

Ordered by recommended implementation priority; complete the tasks above first.

[Support](support.en.md) · [Acceptance criteria](testing.en.md#acceptance-criteria)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 7 selected official nodes | Partially verified | jittor: 5/7 passed, framework source `8ba6624df0f3`; torch: 7/7 passed | Remaining official tests and distributed workers |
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
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 1.37e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 1.85e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/nlp_example.py)

Recorded runs:

- `examples/nlp_example.py` (torch, cpu, world_size 1, no): **passed**; 1542.6s; log `8d36e93f518c65006e33d134ff9d33a4fc050a1a0f8c5c9966008a778b0be5e1`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/nlp_example.py --cpu --mixed_precision no`
- `examples/nlp_example.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 1912.3s; log `abd694aee33a109fe88601e055faaf8e79af8bfee06e17972b4bbc82adba0c95`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/nlp_example.py --cpu --mixed_precision no`
- `examples/nlp_example.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 1620.9s; log `f58011b5a2ed33b4b179ee712bd99f5d0733e95244ddfbb80662fa1b105429ce`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/nlp_example.py --mixed_precision no`
- `examples/nlp_example.py` (jittor, ascend, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 814.8s; log `eff516c61241079dd9cf66cd3c25caf4bb340285cfe464333e64df92e22e76b7`; note: `Ascend run: prelude publishes the ACL core symbol table, imports torch before framework imports, routes cuRAND seeding to jt.set_global_seed and restores torch strict=False loading semantics`; `/beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/venv/bin/python /beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/preload_wrapper.py examples/nlp_example.py`

- Per-step parity on cpu (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 1.37e-06; atol 1e-05, rtol 0.0001; framework source `8ba6624df0f3`

- Per-step parity on cuda (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 1.85e-06; atol 0.0001, rtol 0.001; framework source `8ba6624df0f3`

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-9f0ff3684dab"></a>

## Image classification training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 3/3 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/cv_example.py)

Recorded runs:

- `examples/cv_example.py` (jittor, cuda, world_size 1, no, run 1, framework source `2be8a7ca63a3`): **passed**; 43.6s; log `798f592dc1226d2cd5efd275547d48a86457f7668b5615a6f3a51ed5e07ef74f`; note: `Serial loader (fix #15) with the example num_workers=4; epochs 79.89/85.19/88.04. Duration includes the one-time JIT kernel build for the new source pin.`; `/home/yizhang/envs/jittor-accelerate-2be8a7c/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --mixed_precision no`
- `examples/cv_example.py` (jittor, cuda, world_size 1, no, run 2, framework source `2be8a7ca63a3`): **passed**; 42.4s; log `4e6cc62381dfd9b62471aa19635b9b184c9c3c676847439a5fdca5178774747f`; note: `Serial loader (fix #15) with the example num_workers=4; epochs 79.89/85.33/88.04.`; `/home/yizhang/envs/jittor-accelerate-2be8a7c/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --mixed_precision no`
- `examples/cv_example.py` (jittor, cuda, world_size 1, no, run 3, framework source `2be8a7ca63a3`): **passed**; 42.6s; log `c7dac6d190703375aa404a55fe790d6abc6f6f301e94b6c638a32e9e50d756d9`; note: `Serial loader (fix #15) with the example num_workers=4; epochs 79.89/85.19/88.04.`; `/home/yizhang/envs/jittor-accelerate-2be8a7c/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --mixed_precision no`
- `examples/cv_example.py` (jittor, cpu, world_size 1, no, framework source `2be8a7ca63a3`): **passed**; 523.9s; log `60d3b0496f4bdaf3286fe480ac460ab43392718f44d59eca4701a1dcecbef9c4`; note: `oneDNN v3.9.1 built from the pinned codeload asset into the run cache (JT_BUILD_USE_MKL=1), 16 CPUs (QOS maximum per GPU allocation), example num_workers=4 with the serial loader fix; timm resnet50d, 3680 Oxford Pets images. Epochs 79.89/85.19/88.04 match CUDA. Without oneDNN a 64-image step takes 535.7 s (~8.6 h/epoch).`; `/home/yizhang/envs/jittor-accelerate-2be8a7c/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --cpu --mixed_precision no`

<a id="task-ebb201a6c982"></a>

## Training launch configuration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; functional parity 5 state fields | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; functional parity 5 state fields | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |

[Official example](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/config_yaml_templates)

Recorded runs:

- `examples/config_yaml_templates/run_me.py` (torch, cpu, world_size 1, no): **passed**; 251.3s; log `0d4763dbadc8fbbb2f91c5862c285f98f42098ce039c5ce3d9f9e7bc9d731c86`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cpu.yaml examples/config_yaml_templates/run_me.py`
- `examples/config_yaml_templates/run_me.py` (torch, cuda, world_size 1, no): **passed**; 12.9s; log `2770de7760331df959a5e81560a798c4ff7ebfcc56190c812cc7b7c04c2ee4b5`; `/home/yizhang/envs/accelerate-oracle-cuda/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cuda.yaml examples/config_yaml_templates/run_me.py`
- `examples/config_yaml_templates/run_me.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 4.7s; log `23c7be08899613b2da6e4ccc8d6979b4a98817e6f64af3d831ee4c1dbb338596`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cpu.yaml examples/config_yaml_templates/run_me.py`
- `examples/config_yaml_templates/run_me.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 5.2s; log `a1b11f83515c4605210bd83d63a4f659720f35ee15e72dd6b1f69d365e2a1078`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cuda.yaml examples/config_yaml_templates/run_me.py`
- `examples/config_yaml_templates/run_me.py` (jittor, ascend, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 9.0s; log `dd5dabbc04173db0173ec635bb01ae4c71ade0053a7d30afdb299a293d71df36`; note: `Ascend run: prelude publishes the ACL core symbol table, imports torch before framework imports, routes cuRAND seeding to jt.set_global_seed and restores torch strict=False loading semantics`; `/beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/venv/bin/python /beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/preload_wrapper.py examples/config_yaml_templates/run_me.py`

- Functional parity on cpu (Accelerator state from the same launch config): 5 fields matched, output digest 3fbf272e0e349113dd7d8e8d300809d28c0b15a8d03f84287230bdc0e9e7c633; framework source `8ba6624df0f3`

- Functional parity on cuda (Accelerator state from the same launch config): 5 fields matched, output digest 2c132072abcbd6887cca2af70ccfc604319b012d0e0e60d142ec06e451c59326; framework source `8ba6624df0f3`

<a id="task-4d78c33f6365"></a>

## Gradient accumulation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 1.37e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/gradient_accumulation.py)

Recorded runs:

- `examples/by_feature/gradient_accumulation.py` (torch, cpu, world_size 1, no): **passed**; 312.4s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`
- `examples/by_feature/gradient_accumulation.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 47.0s; log `aa39ea834290fd6f4ea0620d27a1878d054a81630e74551047a5017d3891ee75`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`
- `examples/by_feature/gradient_accumulation.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 19.7s; log `709c543dfb6bf1a85fa3114ee13fc9802f5424952fa5b112bcb5edbd3985e9f7`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --mixed_precision no --gradient_accumulation_steps 2`
- `examples/by_feature/gradient_accumulation.py` (jittor, ascend, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 747.1s; log `354c501c33f86280749a5ea1adc5c71e421e145d849c9a042843b078329ec99a`; note: `Ascend run: prelude publishes the ACL core symbol table, imports torch before framework imports, routes cuRAND seeding to jt.set_global_seed and restores torch strict=False loading semantics`; `/beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/venv/bin/python /beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/preload_wrapper.py examples/by_feature/gradient_accumulation.py`

- Per-step parity on cpu (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 1.37e-06; atol 1e-05, rtol 0.0001; framework source `8ba6624df0f3`

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-23ec68d05d8c"></a>

## Checkpoint saving and restoration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 1.37e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/checkpointing.py)

Recorded runs:

- `examples/by_feature/checkpointing.py` (torch, cpu, world_size 1, no): **passed**; 246.7s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --cpu --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`
- `examples/by_feature/checkpointing.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 49.8s; log `9c323b542b0366af6133d2a67df7625243d39372a5a7f40cec23a5db88ca2bcc`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --cpu --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`
- `examples/by_feature/checkpointing.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 18.4s; log `c1200651c2ea7ace25fbf57c8bc291b80d3dbd05a84f7ed4d5678bf518a09591`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`
- `examples/by_feature/checkpointing.py` (jittor, ascend, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 791.6s; log `4e64128b508ed41cd9e643e08a91b36791f673e8bea377f6fea058b6d827e0a6`; note: `Ascend run: prelude publishes the ACL core symbol table, imports torch before framework imports, routes cuRAND seeding to jt.set_global_seed and restores torch strict=False loading semantics`; `/beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/venv/bin/python /beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/preload_wrapper.py examples/by_feature/checkpointing.py`

- Per-step parity on cpu (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 1.37e-06; atol 1e-05, rtol 0.0001; framework source `8ba6624df0f3`

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-3d37e4862cb5"></a>

## Experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 1.37e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/tracking.py)

Recorded runs:

- `examples/by_feature/tracking.py` (torch, cpu, world_size 1, no): **passed**; 247.6s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --cpu --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`
- `examples/by_feature/tracking.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 48.0s; log `01c16feb72bd191c60e5ba4d75cecb7aeff49a276d76153ee1cbe599cfb08110`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --cpu --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`
- `examples/by_feature/tracking.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 13.7s; log `6fc315ba7f9284e28afed03adbe59a9e10676b8c0f3a049804752b1c5b2834b8`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`
- `examples/by_feature/tracking.py` (jittor, ascend, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 810.7s; log `eee102d6c0c2ec16946820e85b2b3dd402350b91caa47690efa2d741b1e8333a`; note: `Ascend run: prelude publishes the ACL core symbol table, imports torch before framework imports, routes cuRAND seeding to jt.set_global_seed and restores torch strict=False loading semantics`; `/beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/venv/bin/python /beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/preload_wrapper.py examples/by_feature/tracking.py`

- Per-step parity on cpu (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 1.37e-06; atol 1e-05, rtol 0.0001; framework source `8ba6624df0f3`

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-001b150cf380"></a>

## Multiprocess metrics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 1.37e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/multi_process_metrics.py)

Recorded runs:

- `examples/by_feature/multi_process_metrics.py` (torch, cpu, world_size 1, no): **passed**; 23.1s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --cpu --mixed_precision no`
- `examples/by_feature/multi_process_metrics.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 44.0s; log `02831881835b4977b75fc4aecf16c23ff9a0868553d7a431b98b5512a65ca70e`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --cpu --mixed_precision no`
- `examples/by_feature/multi_process_metrics.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 11.9s; log `0f58ea89c4444ac199cdb39b06f0335eda6a1b81bd623b1edfc8d49034fbe4e6`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --mixed_precision no`
- `examples/by_feature/multi_process_metrics.py` (jittor, ascend, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 730.7s; log `9a5c8708ff42ef384d046781231bde974ff14f5c75be1285ef6c8f1e7acc810c`; note: `Ascend run: prelude publishes the ACL core symbol table, imports torch before framework imports, routes cuRAND seeding to jt.set_global_seed and restores torch strict=False loading semantics`; `/beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/venv/bin/python /beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/preload_wrapper.py examples/by_feature/multi_process_metrics.py`

- Per-step parity on cpu (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 1.37e-06; atol 1e-05, rtol 0.0001; framework source `8ba6624df0f3`

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-623b36d9ba4d"></a>

## Early stopping

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 1.37e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/early_stopping.py)

Recorded runs:

- `examples/by_feature/early_stopping.py` (torch, cpu, world_size 1, no): **passed**; 372.8s; log `76b0bca84e2173ce29b9f8b9ac283a7648d6feea4a1e30a41fd9ae82948b8a6a`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --cpu --mixed_precision no`
- `examples/by_feature/early_stopping.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 129.4s; log `bf1c3fd9b59bdaa73a75b6aa84f7fa94c36bd14bd48eabc04aab686902f7e3ba`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --cpu --mixed_precision no`
- `examples/by_feature/early_stopping.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 722.5s; log `139929f3d7329a9dcbc350c2c2f36481b9eb087faebbb14470b6887abad0faf5`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --mixed_precision no`
- `examples/by_feature/early_stopping.py` (jittor, ascend, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 46.6s; log `67f0b1a7285cb5feb5edc5c268b5f5260ae9a34cddd271d5a94eb845f034a7df`; note: `Ascend run: prelude publishes the ACL core symbol table, imports torch before framework imports, routes cuRAND seeding to jt.set_global_seed and restores torch strict=False loading semantics`; `/beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/venv/bin/python /beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/preload_wrapper.py examples/by_feature/early_stopping.py`

- Per-step parity on cpu (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 1.37e-06; atol 1e-05, rtol 0.0001; framework source `8ba6624df0f3`

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-3c2931c28157"></a>

## Cross-validation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/cross_validation.py)

Recorded runs:

- `examples/by_feature/cross_validation.py` (torch, cpu, world_size 1, no): **passed**; 1778.9s; log `9b239dba0df883908c29c2fc6c49dfe29614109a3217ac5e7b5c7592983701e1`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --cpu --mixed_precision no --num_folds 2`
- `examples/by_feature/cross_validation.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 2168.5s; log `ce30a2cfcf6878922579b7f74465bd3bef7fe73b1530fe12c4c2f8ad0e3617b6`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --cpu --mixed_precision no --num_folds 2`
- `examples/by_feature/cross_validation.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 441.8s; log `0be1097b6cd8d710d63910308e704423e93ba2fc1f5da7ad18a7cedea9f34372`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --mixed_precision no --num_folds 2`
- `examples/by_feature/cross_validation.py` (jittor, ascend, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 1509.3s; log `5f23188afc4e2ff4a49b5895ece1a5aaff55fdf9d1664b7f904fe2a4c8f13e20`; note: `Ascend run: prelude publishes the ACL core symbol table, imports torch before framework imports, routes cuRAND seeding to jt.set_global_seed and restores torch strict=False loading semantics`; `/beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/venv/bin/python /beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/preload_wrapper.py examples/by_feature/cross_validation.py`

<a id="task-86bf164d410a"></a>

## Adaptive batch sizing and memory management

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 1.37e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/memory.py)

Recorded runs:

- `examples/by_feature/memory.py` (torch, cpu, world_size 1, no): **passed**; 22.7s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/memory.py --cpu --mixed_precision no`
- `examples/by_feature/memory.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 43.7s; log `55241b007bff139e74407f4557c45a9b29c40a5471bf2fee8f12be20d0987f2f`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/memory.py --cpu --mixed_precision no`
- `examples/by_feature/memory.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 11.8s; log `1a2ffff9309f042138ffccb37694f58876958403eee9bdc66689ff94723f640b`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/memory.py --mixed_precision no`
- `examples/by_feature/memory.py` (jittor, ascend, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 775.3s; log `029c89dd984cfa0851e5adb11bdbaee960f125ff917530f27240e929bf2a5313`; note: `Ascend run: prelude publishes the ACL core symbol table, imports torch before framework imports, routes cuRAND seeding to jt.set_global_seed and restores torch strict=False loading semantics`; `/beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/venv/bin/python /beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/preload_wrapper.py examples/by_feature/memory.py`

- Per-step parity on cpu (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 1.37e-06; atol 1e-05, rtol 0.0001; framework source `8ba6624df0f3`

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-7380eb5eb7ea"></a>

## DeepSpeed configured training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/deepspeed_with_config_support.py)

Recorded runs:

- `examples/by_feature/deepspeed_with_config_support.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 78.5s; log `bd77f6637dfe7632ef65cce2bf53267f3830ab8c325cb4f439ee2804f8c0a91e`; `/home/yizhang/envs/jittor-accelerate/bin/python /home/yizhang/.local/state/jittor-accelerate/wrappers/deepspeed_zero2_cpu.py examples/by_feature/deepspeed_with_config_support.py --config_name /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/tiny-gpt2 --tokenizer_name bert-base-cased --train_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/corpus.txt --validation_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/validation.txt --block_size 64 --per_device_train_batch_size 2 --per_device_eval_batch_size 2 --max_train_steps 2 --num_train_epochs 1 --learning_rate 5e-4 --lr_scheduler_type linear --num_warmup_steps 1 --output_dir /home/yizhang/.local/state/jittor-accelerate/output/deepspeed-zero2`
- `examples/by_feature/deepspeed_with_config_support.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 305.1s; log `52f51ebc405cd2db330c270e7b55aa0cd9d65b3367a5aaa7841a43751812c87b`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/deepspeed_with_config_support.py --config_name /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/tiny-gpt2 --tokenizer_name bert-base-cased --train_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/corpus.txt --validation_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/validation.txt --block_size 64 --per_device_train_batch_size 2 --per_device_eval_batch_size 2 --max_train_steps 2 --num_train_epochs 1 --learning_rate 5e-4 --lr_scheduler_type linear --num_warmup_steps 1 --output_dir /home/yizhang/.local/state/jittor-accelerate/output/deepspeed-zero2-cuda`

<a id="task-2b5614e83908"></a>

## FSDP training and peak memory tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1,2, precision no | Verified | jittor: 1/2 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/fsdp_with_peak_mem_tracking.py)

Recorded runs:

- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 7.5s; log `175714eac6879875ca5d376af3f9fe5c4232398b809c3057f2f01af30eb0bafd`; error `ValueError: 1 is not a valid ShardingStrategy`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/fsdp_with_peak_mem_tracking.py --cpu --mixed_precision no --model_name_or_path bert-base-cased`
- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.2s; log `a0899ac6eca2a49867d9c93179d2ab155d0e50e6f6a7560d601a76136d680969`; error `ValueError: 1 is not a valid ShardingStrategy`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/fsdp_with_peak_mem_tracking.py --mixed_precision no --model_name_or_path bert-base-cased`
- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cuda, world_size 2, no, framework source `2be8a7ca63a3`): **passed**; 3634.8s; log `257ae01a3500773f976800c58704e98a4f558a6763b5610d78c3b00c5f066883`; note: `2-rank FSDP2 via accelerate launch --no_python and a per-rank wrapper. Requires per-rank JITTOR_HOME (the build lock is at the cache root) and auto_graph_replay=0 (a captured no_grad forward containing FSDP2 all-gathers hangs the peer). Declared framework patch: uyzhang/jittor PR #16 (compat/torch/distributed_cli/run.py), merged into the integration branch but not in the 2be8a7c pin.`; `/home/yizhang/envs/jittor-accelerate-2be8a7c/bin/accelerate launch --no_python --num_processes 2 --mixed_precision no --use_fsdp --fsdp_version 2 /home/yizhang/.local/state/jittor-accelerate-dist-run/rank_wrapper.sh examples/by_feature/fsdp_with_peak_mem_tracking.py --model_name_or_path bert-base-cased --output_dir /home/yizhang/.local/state/jittor-accelerate-dist-run/output/fsdp2-evidence-final`

- Bounded by pending Jittor fix https://github.com/uyzhang/jittor/pull/16 (patched: compat/torch/distributed_cli/run.py); re-pin and rerun after merge.

<a id="task-4c87855a4d6a"></a>

## Local SGD training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 1.37e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/local_sgd.py)

Recorded runs:

- `examples/by_feature/local_sgd.py` (torch, cpu, world_size 1, no): **passed**; 26.5s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --cpu --mixed_precision no --local_sgd_steps 2`
- `examples/by_feature/local_sgd.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 43.9s; log `4288ffa7773d662788c0a02f6f86c6f8d99f23201b7ad11227b36aa1b7ee4e06`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --cpu --mixed_precision no --local_sgd_steps 2`
- `examples/by_feature/local_sgd.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 11.8s; log `c198eb4abdde7957796e52ba20249c621cbf8164df66d560aeddab362effe0b3`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --mixed_precision no --local_sgd_steps 2`

- Per-step parity on cpu (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 1.37e-06; atol 1e-05, rtol 0.0001; framework source `8ba6624df0f3`

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-1ec97a9a830a"></a>

## DDP communication hooks

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 1.37e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/ddp_comm_hook.py)

Recorded runs:

- `examples/by_feature/ddp_comm_hook.py` (torch, cpu, world_size 1, no): **passed**; 319.1s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --cpu --mixed_precision no`
- `examples/by_feature/ddp_comm_hook.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 44.0s; log `da6d98082d0905eea07b1bc1a325b90553bc2db3136d46202d1d226b01ac7a31`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --cpu --mixed_precision no`
- `examples/by_feature/ddp_comm_hook.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 11.7s; log `e3429cdfbd6f93dc6b1794a40e81efc020d00312c7cbf714b629ac8c22132c04`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --mixed_precision no`

- Per-step parity on cpu (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 1.37e-06; atol 1e-05, rtol 0.0001; framework source `8ba6624df0f3`

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-7f52ce8b0a9e"></a>

## Schedule-free optimization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/schedule_free.py)

Recorded runs:

- `examples/by_feature/schedule_free.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 60.6s; log `77aa0d26cb8bd718baa8f7ffe81a7c5f016ab306dbbc5895a72381839bdf58cf`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/schedule_free.py --cpu --mixed_precision no`
- `examples/by_feature/schedule_free.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 90.2s; log `51939402024faf043f6f2c3c018799e2c45b3f619740d785b9d7b092a800f61c`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/schedule_free.py --mixed_precision no`
- `examples/by_feature/schedule_free.py` (jittor, ascend, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 1058.7s; log `fba714b5d4cfe399160d4ab916f08d51c647680e07505af4dab8961588f62e5f`; note: `Ascend run: prelude publishes the ACL core symbol table, imports torch before framework imports, routes cuRAND seeding to jt.set_global_seed and restores torch strict=False loading semantics`; `/beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/venv/bin/python /beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/preload_wrapper.py examples/by_feature/schedule_free.py`

<a id="task-49a7112ea6c8"></a>

## FSDP2 multidimensional parallel training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/nd_parallel.py)

Recorded runs:

- `examples/fsdp2/nd_parallel.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.7s; log `f10eb0a35c623651173ada5dd2c443560d86069c5b094d6eb6c07acb7730689d`; error `OSError: We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached files.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/nd_parallel.py`
- `examples/fsdp2/nd_parallel.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.0s; log `c30ca173834fdfa15daded81f6eb95a0be6ee237ce0266d5ce66d0801a9da017`; error `OSError: We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached files.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/fsdp2/nd_parallel.py`

<a id="task-0344e22be5da"></a>

## Remote multi-GPU launch

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/multigpu_remote_launcher.py)

Recorded runs:

- `examples/multigpu_remote_launcher.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 6.4s; log `9130442725e86121bd53e51b767b29a5170aae5e03bb1641219e01776b571798`; error `ModuleNotFoundError: No module named 'runhouse'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/multigpu_remote_launcher.py --cpu --mixed_precision no`
- `examples/multigpu_remote_launcher.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 3.8s; log `9af43d7c440a9b9b4a0c0d5b56093a583dc620858648951e480c46d928471af0`; error `ModuleNotFoundError: No module named 'runhouse'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/multigpu_remote_launcher.py --mixed_precision no`

<a id="task-4679193ca76a"></a>

## Megatron GPT pretraining

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/megatron_lm_gpt_pretraining.py)

Recorded runs:

- `examples/by_feature/megatron_lm_gpt_pretraining.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 9.2s; log `5ad89aa7f57fc391f73a184e7e59b5fb62cea1abf6d99b046cbd0c4d149d1ac5`; error `ValueError: Need either a dataset name or a training/validation file.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/megatron_lm_gpt_pretraining.py`
- `examples/by_feature/megatron_lm_gpt_pretraining.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.9s; log `943f757f1c991a21e82e61c0a990fcc11364dfa9f810ed46807d491113a2e726`; error `ValueError: Need either a dataset name or a training/validation file.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/megatron_lm_gpt_pretraining.py`

<a id="task-a1961a4bd7da"></a>

## Distributed text generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/phi2.py)

Recorded runs:

- `examples/inference/distributed/phi2.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 562.4s; log `e5396443a9fdc7c1605c180531b116898b9b13eb624c87ae2907fd2e853b7338`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/phi2.py`
- `examples/inference/distributed/phi2.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 335.7s; log `996718f01b3fc2adfb7e691f250ed163aee9e337018626382eceeda6a68e66eb`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/distributed/phi2.py`

<a id="task-53d4b7b93f49"></a>

## Distributed image generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_image_generation.py)

Recorded runs:

- `examples/inference/distributed/distributed_image_generation.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.6s; log `4f0c2e8e8e852a87c9d83672ddcbcbdff85ebefdd18fbdee8dd896874beee05f`; error `ModuleNotFoundError: No module named 'diffusers'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_image_generation.py`
- `examples/inference/distributed/distributed_image_generation.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 6.0s; log `a6e602294010f969432218579ec34802686ceea092b6321d242269d32452993c`; error `ModuleNotFoundError: No module named 'diffusers'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_image_generation.py`

<a id="task-464ec7825ae2"></a>

## Distributed speech generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_speech_generation.py)

Recorded runs:

- `examples/inference/distributed/distributed_speech_generation.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 12.5s; log `0cac3c696334b479474c518cf4cc8bb329d66e51cc84c96f4d7fc51eea50bcd9`; error `OSError: We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached files.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_speech_generation.py`
- `examples/inference/distributed/distributed_speech_generation.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.0s; log `63cb2f30135fcd8ee8dd78c32494c0b7d50e8c2e81dd97a0d14497b6f404af9c`; error `OSError: We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached files.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_speech_generation.py`

<a id="task-a795cb3d2f46"></a>

## Distributed image understanding

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/florence2.py)

Recorded runs:

- `examples/inference/distributed/florence2.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.4s; log `b09cc4c4f6cfce9ae26199a22ce807ae5ebfc539f2709c992df90843edb0e6da`; error `ModuleNotFoundError: No module named 'webdataset'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/florence2.py`
- `examples/inference/distributed/florence2.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 5.3s; log `3383a7dccc700e1ec4a67c8414a3951de3a84fcfdeef37c247d74f8ff4cce4ed`; error `ModuleNotFoundError: No module named 'webdataset'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/distributed/florence2.py`

<a id="task-e740c0a25ef2"></a>

## Distributed video understanding

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/llava_next_video.py)

Recorded runs:

- `examples/inference/distributed/llava_next_video.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 11.3s; log `d3ce91f66337a6748369a05a8563d11979c88432e84bc9d95012ca667e33931e`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/inference/distributed/llava_next_video.py']' returned non-zero exit status 1.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/llava_next_video.py`
- `examples/inference/distributed/llava_next_video.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.0s; log `a17077d487d16126f6c79e633a320b9e5adaa1910e0b1c24217579e816ac4f40`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/inference/distributed/llava_next_video.py']' returned non-zero exit status 1.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/distributed/llava_next_video.py`

<a id="task-08407fa1e6f4"></a>

## Pipeline-parallel inference

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/pippy)

Recorded runs:

- `examples/inference/pippy/bert.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 422.7s; log `348ea2aa275049dfbb2f7aa955f58de021118a1828e00070ecb500b6e8dcaca1`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/pippy/bert.py`
- `examples/inference/pippy/bert.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 12.1s; log `fa6b92acebe671b63e5c1cb35aa9ff7f2c7d35e194bb6521ffdd767dd11661f0`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/pippy/bert.py`

<a id="task-f8a0ebb425bf"></a>

## FSDP2 FP8 training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/fsdp2_fp8.py)

Recorded runs:

- `examples/fsdp2/fsdp2_fp8.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.2s; log `66877316977702011539cb1a5baba72b64152faac19f5bcc2542317b21f0c90b`; error `ModuleNotFoundError: No module named 'torchao'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/fsdp2_fp8.py --cpu --mixed_precision no`
- `examples/fsdp2/fsdp2_fp8.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 6.0s; log `a5ae5fbdcfc01dfa6e07acc6c8ae6bd6304146c3cdd9458d40f22ec3d1777ca9`; error `ModuleNotFoundError: No module named 'torchao'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/fsdp2/fsdp2_fp8.py --mixed_precision no`

<a id="task-379971ccd6ab"></a>

## Training profiling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed; per-step parity max abs delta 1.37e-06; epoch accuracy/f1 not compared (different RNG streams) | Other variants and configurations |
| CUDA | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | 1 official example, world_size 1, precision no | Verified | jittor: 1/1 passed | Other variants and configurations |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/profiler.py)

Recorded runs:

- `examples/by_feature/profiler.py` (torch, cpu, world_size 1, no): **passed**; 289.1s; log `e5aa007be69f6c89ea8fd99d9bdb9482642f61cadc5be089c5e7e0e067e03b5c`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --cpu --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`
- `examples/by_feature/profiler.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 46.4s; log `46398a80a70de385f2c58609010eb055f9dadadb98de6986470788822bef4a7d`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --cpu --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`
- `examples/by_feature/profiler.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 13.8s; log `23419c01a8ef4f6dc6df7ec364d78f8eb92c7eca976b125f6e1fce89071216c8`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`
- `examples/by_feature/profiler.py` (jittor, ascend, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 935.9s; log `4490733233c35fd846834d4c625d7f5a88de68545e642844377f1b794ebad4cf`; note: `Ascend run: prelude publishes the ACL core symbol table, imports torch before framework imports, routes cuRAND seeding to jt.set_global_seed and restores torch strict=False loading semantics`; `/beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/venv/bin/python /beegfs/home/yizhang/projects/jittor-lab/_state/accelerate-ascend/preload_wrapper.py examples/by_feature/profiler.py`

- Per-step parity on cpu (identical weights and batch, 201 parameter tensors and input gradient): max abs delta 1.37e-06; atol 1e-05, rtol 0.0001; framework source `8ba6624df0f3`

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="offline-training"></a>

## Local training comparison

[examples/offline_training.py](../examples/offline_training.py)

| Device | Selected configuration | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | float32, batch=4, width=2, 3 steps | Partially verified | L3; max abs error=0; atol=1e-06, rtol=1e-05 | Distributed execution and other sizes/dtypes |

<a id="execution-results"></a>

## Execution evidence

- jittor CPU: 5/7 official nodes passed; upstream 1.10.1; framework 2.0.2; AMD EPYC 7763 64-Core Processor; SHA256 `15d5f324d6807a523a06f09a65864a8411c720361b655aad14a0b73f0345a192`.
- torch CPU: 7/7 official nodes passed; upstream 1.10.1; framework 2.11.0+cpu; AMD EPYC 9554 64-Core Processor; SHA256 `11d594ea85ff03b8223714a6721588d34061603187ce9318774ebfba7796b2f5`.
