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
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/nlp_example.py)

Recorded runs:

- `examples/nlp_example.py` (jittor, cpu, world_size 1, no): **failed**; 2.4s; log `98e745df41a7cf7b0b8e01ceede506fb31faa3ae08d69d3689b316b7580f4569`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/nlp_example.py --cpu --mixed_precision no`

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

- `examples/cv_example.py` (jittor, cpu, world_size 1, no): **failed**; 61.8s; log `6c7a91de4af1451be9c7d28950b7b18ae2d9d3a87fd6247be5e9e15d86beb4ab`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/beans --cpu --mixed_precision no`

<a id="task-ebb201a6c982"></a>

## Training launch configuration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/config_yaml_templates)

Recorded runs:

- `examples/config_yaml_templates/run_me.py` (jittor, cpu, world_size 1, no): **failed**; 58.8s; log `76a2b1fb32cc1c458a145c467809aefd3ef488cf754e3df9873a4c08cf69eab9`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cpu.yaml examples/config_yaml_templates/run_me.py`

<a id="task-4d78c33f6365"></a>

## Gradient accumulation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/gradient_accumulation.py)

Recorded runs:

- `examples/by_feature/gradient_accumulation.py` (jittor, cpu, world_size 1, no): **failed**; 322.1s; log `26c8dd7207ee14c77ac0ca9a1d096630d8d0c4c1e10ce44b5600fd889826676c`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`
- `examples/by_feature/gradient_accumulation.py` (torch, cpu, world_size 1, no): **passed**; 1699.4s; log `3c1707efa39b17cd51b584813c10daf82bc81f37ae791118c2f7d8736b3aaf1f`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`

<a id="task-23ec68d05d8c"></a>

## Checkpoint saving and restoration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/checkpointing.py)

Recorded runs:

- `examples/by_feature/checkpointing.py` (jittor, cpu, world_size 1, no): **failed**; 1.6s; log `78b648eaa115fc706466e0186219a57c0f7b7c31d21da1387ec03b01f072198b`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --cpu --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`

<a id="task-3d37e4862cb5"></a>

## Experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/tracking.py)

Recorded runs:

- `examples/by_feature/tracking.py` (jittor, cpu, world_size 1, no): **failed**; 1.6s; log `529e89a146313798070626fc7c98194d6a9d5a2812bac0128c38db5a5595ae4e`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --cpu --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`

<a id="task-001b150cf380"></a>

## Multiprocess metrics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/multi_process_metrics.py)

Recorded runs:

- `examples/by_feature/multi_process_metrics.py` (jittor, cpu, world_size 1, no): **failed**; 1.6s; log `428539e9eeefc02c7e195b270e7550dfaea17ad488031ca0f75fb3ea224648db`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --cpu --mixed_precision no`

<a id="task-623b36d9ba4d"></a>

## Early stopping

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/early_stopping.py)

Recorded runs:

- `examples/by_feature/early_stopping.py` (jittor, cpu, world_size 1, no): **failed**; 1.6s; log `cf222ac356dd70d42ce073b535618f755c625c64238186e113de0da6961202cb`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --cpu --mixed_precision no`

<a id="task-3c2931c28157"></a>

## Cross-validation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/cross_validation.py)

Recorded runs:

- `examples/by_feature/cross_validation.py` (jittor, cpu, world_size 1, no): **failed**; 1.6s; log `6eed1b08a4a563ec2aa6a6fdf90d12e5dc891c3277ab5167065a54acf87798d8`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --cpu --mixed_precision no --num_folds 2`

<a id="task-86bf164d410a"></a>

## Adaptive batch sizing and memory management

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/memory.py)

Recorded runs:

- `examples/by_feature/memory.py` (jittor, cpu, world_size 1, no): **failed**; 58.9s; log `0386c224e238cfe111465b9ace84c0ca7035671a1a667a09694b07d66f17b7d3`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/memory.py --cpu --mixed_precision no`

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

- `examples/by_feature/deepspeed_with_config_support.py` (jittor, cpu, world_size 1, no): **failed**; 2.9s; log `ae3e241c3c697614f4f67b8593a490a604f2a027571e386afe1bd081c811e432`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/deepspeed_with_config_support.py --cpu --mixed_precision no`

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

- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cpu, world_size 1, no): **failed**; 2.9s; log `36b55f998927c7441cee7ab5eef65c3551c094c914812d6c449bcf7a03b17455`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/fsdp_with_peak_mem_tracking.py --cpu --mixed_precision no`

<a id="task-4c87855a4d6a"></a>

## Local SGD training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/local_sgd.py)

Recorded runs:

- `examples/by_feature/local_sgd.py` (jittor, cpu, world_size 1, no): **failed**; 2.7s; log `60589a33668d1e4603a91ce0b441eed2b52c47655a925fe7792da1ad0e64d4eb`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --cpu --mixed_precision no --local_sgd_steps 2`

<a id="task-1ec97a9a830a"></a>

## DDP communication hooks

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/ddp_comm_hook.py)

Recorded runs:

- `examples/by_feature/ddp_comm_hook.py` (jittor, cpu, world_size 1, no): **failed**; 2.7s; log `2e90a33cbb1ceaf7f7bf86bd2213faa522b3a0c1766c6612b7eb44858c6f8be4`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --cpu --mixed_precision no`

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

- `examples/by_feature/schedule_free.py` (jittor, cpu, world_size 1, no): **failed**; 2.8s; log `81fbe15aa05ae81f297aa9f5f1ec5212dcf379e20d285e6aa67c7468ec3dc84f`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/schedule_free.py --cpu --mixed_precision no`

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

- `examples/fsdp2/nd_parallel.py` (jittor, cpu, world_size 1, no): **failed**; 2.8s; log `6ad69bcd3bfddc8a7ace86e7e72ed88d86271ebbcb663583b85b9c493d834093`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/nd_parallel.py --cpu --mixed_precision no`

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

- `examples/multigpu_remote_launcher.py` (jittor, cpu, world_size 1, no): **failed**; 48.2s; log `c1266d38f47685350ec4dc89b96c99e6277e6a633efedb6ceb13d0c74eec107f`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/multigpu_remote_launcher.py --cpu --mixed_precision no`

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

- `examples/by_feature/megatron_lm_gpt_pretraining.py` (jittor, cpu, world_size 1, no): **failed**; 48.2s; log `761100c79123e59aad375f1403362107e52ee7d396abe84e97b070cf7bbe0773`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/megatron_lm_gpt_pretraining.py --cpu --mixed_precision no`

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

- `examples/inference/distributed/phi2.py` (jittor, cpu, world_size 1, no): **failed**; 3.0s; log `4b9d8640b8e324869861f6d211ab9a493b0e2e89896e81ac30265be19d31f9f4`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/phi2.py`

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

- `examples/inference/distributed/distributed_image_generation.py` (jittor, cpu, world_size 1, no): **failed**; 3.0s; log `593fc2274e2dcf272d23dc6e804796017f1697c51d8949ff9dd6a1884885a987`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_image_generation.py`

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

- `examples/inference/distributed/distributed_speech_generation.py` (jittor, cpu, world_size 1, no): **failed**; 2.8s; log `282e1333130307bc600150284fb00d3c2ae6912bfeb20c469807656a5ba07717`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_speech_generation.py`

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

- `examples/inference/distributed/florence2.py` (jittor, cpu, world_size 1, no): **failed**; 2.8s; log `c8821f657516bceabf415044f13ad79779f9936d82f3ae8f4758d5e6ff4dc6f3`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/florence2.py`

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

- `examples/inference/distributed/llava_next_video.py` (jittor, cpu, world_size 1, no): **failed**; 2.8s; log `39cd8ff9853f1d6895c2aadc3b08757ff28fd44d0feeec07c34206ef939701c3`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/llava_next_video.py`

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

- `examples/inference/pippy/bert.py` (jittor, cpu, world_size 1, no): **failed**; 2.8s; log `9483d7db590c2f83faf709f8777ae4bfafb0029a254466140fbaf73106f3c61c`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/pippy/bert.py`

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

- `examples/fsdp2/fsdp2_fp8.py` (jittor, cpu, world_size 1, no): **failed**; 2.8s; log `e96685aa88bc73f80baa2498eb26f3cdb592febea0e6c6a1ee98a24b5fecd153`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/fsdp2_fp8.py --cpu --mixed_precision no`

<a id="task-379971ccd6ab"></a>

## Training profiling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | jittor: 0/1 passed | Other variants and configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/profiler.py)

Recorded runs:

- `examples/by_feature/profiler.py` (jittor, cpu, world_size 1, no): **failed**; 2.6s; log `4842c5209195c28e6c6b2588e7da1d53d83110e97613aeb96e147cc244298326`; error `ImportError: cannot import name 'GenerationMixin' from 'transformers.generation' (/home/yizhang/envs/jittor-accelerate/lib/python3.11/site-packages/transformers/generation/__init__.py)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --cpu --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`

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
