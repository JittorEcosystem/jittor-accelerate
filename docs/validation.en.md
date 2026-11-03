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
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/nlp_example.py)

<a id="task-9f0ff3684dab"></a>

## Image classification training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/cv_example.py)

<a id="task-ebb201a6c982"></a>

## Training launch configuration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/config_yaml_templates)

<a id="task-4d78c33f6365"></a>

## Gradient accumulation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/gradient_accumulation.py)

<a id="task-23ec68d05d8c"></a>

## Checkpoint saving and restoration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/checkpointing.py)

<a id="task-3d37e4862cb5"></a>

## Experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/tracking.py)

<a id="task-001b150cf380"></a>

## Multiprocess metrics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/multi_process_metrics.py)

<a id="task-623b36d9ba4d"></a>

## Early stopping

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/early_stopping.py)

<a id="task-3c2931c28157"></a>

## Cross-validation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/cross_validation.py)

<a id="task-86bf164d410a"></a>

## Adaptive batch sizing and memory management

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/memory.py)

<a id="task-7380eb5eb7ea"></a>

## DeepSpeed configured training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/deepspeed_with_config_support.py)

<a id="task-2b5614e83908"></a>

## FSDP training and peak memory tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/fsdp_with_peak_mem_tracking.py)

<a id="task-4c87855a4d6a"></a>

## Local SGD training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/local_sgd.py)

<a id="task-1ec97a9a830a"></a>

## DDP communication hooks

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/ddp_comm_hook.py)

<a id="task-7f52ce8b0a9e"></a>

## Schedule-free optimization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/schedule_free.py)

<a id="task-49a7112ea6c8"></a>

## FSDP2 multidimensional parallel training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/nd_parallel.py)

<a id="task-0344e22be5da"></a>

## Remote multi-GPU launch

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/multigpu_remote_launcher.py)

<a id="task-4679193ca76a"></a>

## Megatron GPT pretraining

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/megatron_lm_gpt_pretraining.py)

<a id="task-a1961a4bd7da"></a>

## Distributed text generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/phi2.py)

<a id="task-53d4b7b93f49"></a>

## Distributed image generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_image_generation.py)

<a id="task-464ec7825ae2"></a>

## Distributed speech generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_speech_generation.py)

<a id="task-a795cb3d2f46"></a>

## Distributed image understanding

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/florence2.py)

<a id="task-e740c0a25ef2"></a>

## Distributed video understanding

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/llava_next_video.py)

<a id="task-08407fa1e6f4"></a>

## Pipeline-parallel inference

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/pippy)

<a id="task-f8a0ebb425bf"></a>

## FSDP2 FP8 training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/fsdp2_fp8.py)

<a id="task-379971ccd6ab"></a>

## Training profiling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/profiler.py)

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
