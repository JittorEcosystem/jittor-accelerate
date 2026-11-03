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
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/nlp_example.py)

Recorded runs:

- `examples/nlp_example.py` (jittor, cpu, world_size 1, no): **passed**; 1748.0s; log `c968e6a8aa21104db44313780a32c75901d85c72bcbfaa5d6249c7ecd2f13493`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/nlp_example.py --cpu --mixed_precision no`
- `examples/nlp_example.py` (torch, cpu, world_size 1, no): **passed**; 1032.3s; log `92ec26dc2ab96f4e5ec5175fea428b80d575eb8c70f8a1d1a0fd6dc0e8c7b644`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/nlp_example.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-9f0ff3684dab"></a>

## Image classification training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/cv_example.py)

Recorded runs:

- `examples/cv_example.py` (jittor, cpu, world_size 1, no): **failed**; 93.4s; log `c9200782a0721e32e166b541a5379a95275fb0903bf434fc8f466c185342a14c`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/cv_example.py', '--data_dir', '/home/yizhang/.local/state/jittor-accelerate/extras/beans', '--cpu'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/beans --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-ebb201a6c982"></a>

## Training launch configuration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/config_yaml_templates)

Recorded runs:

- `examples/config_yaml_templates/run_me.py` (jittor, cpu, world_size 1, no): **passed**; 6.0s; log `c6b2fdd08e6a21e0da27af73b4bb51a0367ecbdf001e38aa1eed5085f4892b3c`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cpu.yaml examples/config_yaml_templates/run_me.py`
- `examples/config_yaml_templates/run_me.py` (torch, cpu, world_size 1, no): **passed**; 296.7s; log `0d4763dbadc8fbbb2f91c5862c285f98f42098ce039c5ce3d9f9e7bc9d731c86`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cpu.yaml examples/config_yaml_templates/run_me.py`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-4d78c33f6365"></a>

## Gradient accumulation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/gradient_accumulation.py)

Recorded runs:

- `examples/by_feature/gradient_accumulation.py` (jittor, cpu, world_size 1, no): **passed**; 45.1s; log `7b5cd3e769d924d5efb369e62851174f934c7d84922e667b97f554ef7b63e74a`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`
- `examples/by_feature/gradient_accumulation.py` (torch, cpu, world_size 1, no): **passed**; 26.6s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-23ec68d05d8c"></a>

## Checkpoint saving and restoration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/checkpointing.py)

Recorded runs:

- `examples/by_feature/checkpointing.py` (jittor, cpu, world_size 1, no): **passed**; 232.9s; log `2b79fc3a395808bef7c6bc5d957f050df08301e710c1d5b1d5c3686fdb4d90a0`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --cpu --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`
- `examples/by_feature/checkpointing.py` (torch, cpu, world_size 1, no): **passed**; 276.7s; log `c243077a0588c74af616ff42e676a246b174fe6c044a605e3c28df3f3121180b`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --cpu --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-3d37e4862cb5"></a>

## Experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/tracking.py)

Recorded runs:

- `examples/by_feature/tracking.py` (jittor, cpu, world_size 1, no): **passed**; 199.3s; log `5539d7a137d3c644c9dc63ad328e5ca61ca6786cb9922ce3fe519a7c7c1b0839`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --cpu --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`
- `examples/by_feature/tracking.py` (torch, cpu, world_size 1, no): **passed**; 78.3s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --cpu --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-001b150cf380"></a>

## Multiprocess metrics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/multi_process_metrics.py)

Recorded runs:

- `examples/by_feature/multi_process_metrics.py` (jittor, cpu, world_size 1, no): **passed**; 45.8s; log `68adbf7bf9dee4dd4ef3fe4459c02bd6885aabe4a7ee9f9934fe82edd1ee18e5`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --cpu --mixed_precision no`
- `examples/by_feature/multi_process_metrics.py` (torch, cpu, world_size 1, no): **passed**; 273.1s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-623b36d9ba4d"></a>

## Early stopping

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/early_stopping.py)

Recorded runs:

- `examples/by_feature/early_stopping.py` (jittor, cpu, world_size 1, no): **passed**; 332.1s; log `e662bcb49f541fa4766cedc9eeec8610c665212ab9c1734a2e3148764fb761ad`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --cpu --mixed_precision no`
- `examples/by_feature/early_stopping.py` (torch, cpu, world_size 1, no): **passed**; 381.5s; log `7640997e5fe79e29c396d3466aa13278d0827cab9646e9c7922f047014e85854`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-3c2931c28157"></a>

## Cross-validation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/cross_validation.py)

Recorded runs:

- `examples/by_feature/cross_validation.py` (jittor, cpu, world_size 1, no): **passed**; 2798.1s; log `03678647a0876e1cf20a6770c4888ecedff5f8ec1ec8856353e21b5b17b0fdb7`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --cpu --mixed_precision no --num_folds 2`
- `examples/by_feature/cross_validation.py` (torch, cpu, world_size 1, no): **passed**; 1778.9s; log `9b239dba0df883908c29c2fc6c49dfe29614109a3217ac5e7b5c7592983701e1`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --cpu --mixed_precision no --num_folds 2`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-86bf164d410a"></a>

## Adaptive batch sizing and memory management

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/memory.py)

Recorded runs:

- `examples/by_feature/memory.py` (jittor, cpu, world_size 1, no): **passed**; 47.9s; log `e868769d73be8826ad2fad1440b24e6ef4bce6f6bc014bc4b6e889f5aa1558e4`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/memory.py --cpu --mixed_precision no`
- `examples/by_feature/memory.py` (torch, cpu, world_size 1, no): **passed**; 26.6s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/memory.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-7380eb5eb7ea"></a>

## DeepSpeed configured training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/deepspeed_with_config_support.py)

Recorded runs:

- `examples/by_feature/deepspeed_with_config_support.py` (jittor, cpu, world_size 1, no): **failed**; 7.0s; log `b093bbdff39a7284118b1c18adf07d23c8c57d9192a4c5972bfe2aa7027990e7`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/by_feature/deepspeed_with_config_support.py', '--cpu', '--mixed_precision', 'no']' returned non-ze`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/deepspeed_with_config_support.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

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

- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cpu, world_size 1, no): **failed**; 6.1s; log `7dbc1cafe55ca97099904386809ee292a0f30988c4bbd4db3a26704e5771967e`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/by_feature/fsdp_with_peak_mem_tracking.py', '--cpu', '--mixed_precision', 'no']' returned non-zero`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/fsdp_with_peak_mem_tracking.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-4c87855a4d6a"></a>

## Local SGD training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/local_sgd.py)

Recorded runs:

- `examples/by_feature/local_sgd.py` (jittor, cpu, world_size 1, no): **passed**; 45.5s; log `6ff260db4a214ff0a123a12c2235cd8892887a453a381e8cf04c45f8fb69094e`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --cpu --mixed_precision no --local_sgd_steps 2`
- `examples/by_feature/local_sgd.py` (torch, cpu, world_size 1, no): **passed**; 27.2s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --cpu --mixed_precision no --local_sgd_steps 2`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-1ec97a9a830a"></a>

## DDP communication hooks

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/ddp_comm_hook.py)

Recorded runs:

- `examples/by_feature/ddp_comm_hook.py` (jittor, cpu, world_size 1, no): **passed**; 45.6s; log `df672c50e853971b50b47c5805d8ce67d5e8cc856c4343b0f3f15cec36328bb0`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --cpu --mixed_precision no`
- `examples/by_feature/ddp_comm_hook.py` (torch, cpu, world_size 1, no): **passed**; 27.6s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-7f52ce8b0a9e"></a>

## Schedule-free optimization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/schedule_free.py)

Recorded runs:

- `examples/by_feature/schedule_free.py` (jittor, cpu, world_size 1, no): **failed**; 9.4s; log `54b6bd8796661f12978789964a769b6307f2376abe6bb337f1f4b8fddbc58392`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/by_feature/schedule_free.py', '--cpu', '--mixed_precision', 'no']' returned non-zero exit status 1`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/schedule_free.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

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

- `examples/fsdp2/nd_parallel.py` (jittor, cpu, world_size 1, no): **failed**; 6.0s; log `44cc4a62ad1dc76f8d602286150713bd097b03350288f272a9651f0acb33dfdf`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/fsdp2/nd_parallel.py', '--cpu', '--mixed_precision', 'no']' returned non-zero exit status 2.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/nd_parallel.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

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

- `examples/multigpu_remote_launcher.py` (jittor, cpu, world_size 1, no): **failed**; 2.7s; log `fdab64ac56fde35407f79ad3d7cc60259cf3d198337d66922ad4985fc0c5bfff`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/multigpu_remote_launcher.py', '--cpu', '--mixed_precision', 'no']' returned non-zero exit status 1`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/multigpu_remote_launcher.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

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

- `examples/by_feature/megatron_lm_gpt_pretraining.py` (jittor, cpu, world_size 1, no): **failed**; 208.7s; log `dd565c6b759bf04352ff572a37e88082b5e45564cd9a7cb447c8ed80af1b3aa0`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/by_feature/megatron_lm_gpt_pretraining.py', '--cpu', '--mixed_precision', 'no']' returned non-zero`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/megatron_lm_gpt_pretraining.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-a1961a4bd7da"></a>

## Distributed text generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/phi2.py)

Recorded runs:

- `examples/inference/distributed/phi2.py` (jittor, cpu, world_size 1, no): **failed**; 197.5s; log `391982038027049ef0cce220c4e6436fd33b492be4acf6de033bafb3de911959`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/inference/distributed/phi2.py']' returned non-zero exit status 1.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/phi2.py`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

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

- `examples/inference/distributed/distributed_image_generation.py` (jittor, cpu, world_size 1, no): **failed**; 3.5s; log `691fa69ef185a3b5e6d33b73895ce0389e2d8e830105414855490744db43bb9d`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/inference/distributed/distributed_image_generation.py']' returned non-zero exit status 1.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_image_generation.py`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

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

- `examples/inference/distributed/distributed_speech_generation.py` (jittor, cpu, world_size 1, no): **failed**; 2.6s; log `f9768b6677811e72d7aaf2e039213d977887e53802120a661efda127dd544a87`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/inference/distributed/distributed_speech_generation.py']' returned non-zero exit status 1.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_speech_generation.py`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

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

- `examples/inference/distributed/florence2.py` (jittor, cpu, world_size 1, no): **failed**; 2.6s; log `5bc792ac8ac5ff0ea8f2e950f7cf6f1a7c4e2610d1c083e07a170b263b63b4d3`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/inference/distributed/florence2.py']' returned non-zero exit status 1.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/florence2.py`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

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

- `examples/inference/distributed/llava_next_video.py` (jittor, cpu, world_size 1, no): **failed**; 2.6s; log `b1f06a2e3a2d3c6968e9735319b3a4876892b25ce4d5b9a59f6f433b5ff8344f`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/inference/distributed/llava_next_video.py']' returned non-zero exit status 1.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/llava_next_video.py`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-08407fa1e6f4"></a>

## Pipeline-parallel inference

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/pippy)

Recorded runs:

- `examples/inference/pippy/bert.py` (jittor, cpu, world_size 1, no): **failed**; 199.6s; log `7f6479e07b03bd0c6cec86c89ecc7dd8cce4371d9dc55807fa5b002a53b50963`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/inference/pippy/bert.py']' returned non-zero exit status 1.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/pippy/bert.py`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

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

- `examples/fsdp2/fsdp2_fp8.py` (jittor, cpu, world_size 1, no): **failed**; 4.3s; log `785c17450e9e21a6c957672c9bba417a3f3976b7b6b9eb024a33542841e2f1ea`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/fsdp2/fsdp2_fp8.py', '--cpu', '--mixed_precision', 'no']' returned non-zero exit status 1.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/fsdp2_fp8.py --cpu --mixed_precision no`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="task-379971ccd6ab"></a>

## Training profiling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Partially verified | jittor: 1/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/profiler.py)

Recorded runs:

- `examples/by_feature/profiler.py` (jittor, cpu, world_size 1, no): **passed**; 46.5s; log `57e6e2ddf6b4b643914f273a46c8409169f1e5e18c0bcc429ced1ddd8727c235`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --cpu --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`
- `examples/by_feature/profiler.py` (torch, cpu, world_size 1, no): **passed**; 34.7s; log `ac6601ab7fbb4c9e1827ff077ef73cfe45ef1afd984ede4579bee8198eaa9bc0`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --cpu --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`

- Bounded by pending Jittor fix https://github.com/Jittor/jittor/pull/18069 (patched: compat/torch/installers/compiler.py); re-pin and rerun after merge.

<a id="offline-training"></a>

## Local training comparison

[examples/offline_training.py](../examples/offline_training.py)

| Device | Selected configuration | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | float32, batch=4, width=2, 3 steps | Partially verified | L3; max abs error=0; atol=1e-06, rtol=1e-05 | Distributed execution and other sizes/dtypes |

<a id="execution-results"></a>

## Execution evidence

- jittor CPU: 5/7 official nodes passed; upstream 1.10.1; framework 2.0.2; AMD EPYC 9554 64-Core Processor; SHA256 `89f8f02c577699a8fd77530ea8a239005736fcd88f13f63f621fd55e3d11a142`.
- torch CPU: 7/7 official nodes passed; upstream 1.10.1; framework 2.11.0+cpu; AMD EPYC 9554 64-Core Processor; SHA256 `e07ca692815e718ad494b059d92b165992835ca33e6850e642f9e1f61a706813`.
