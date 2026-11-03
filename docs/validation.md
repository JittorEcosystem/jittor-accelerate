# 验证记录

[中文](validation.md) · [English](validation.en.md)

按建议实施优先级排序，优先完成上方任务。

[功能支持](support.md) · [验收标准](testing.md#acceptance-criteria)

<a id="unit-tests"></a>

## 单测

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 7 个官方节点 | 部分验证 | jittor: 5/7 通过; torch: 7/7 通过 | 其余官方测试及分布式 worker |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

选定节点：`tests/test_utils.py::UtilsTester::test_send_to_device`, `tests/test_utils.py::UtilsTester::test_listify`, `tests/test_optimizer.py::CPUOptimizerTester::test_accelerated_optimizer_pickling`, `tests/test_utils.py::UtilsTester::test_honor_type`, `tests/test_utils.py::UtilsTester::test_find_device`, `tests/test_utils.py::UtilsTester::test_pad_across_processes`, `tests/test_utils.py::UtilsTester::test_convert_to_fp32`

- `tests/test_utils.py::UtilsTester::test_pad_across_processes`: [嵌套张量尚不具备完整 Tensor 身份（KI-COMPAT-003）](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/agent/manuals/known-issues.md#ki-compat-003-a-nested-tensor-is-not-a-tensor)
- `tests/test_utils.py::UtilsTester::test_convert_to_fp32`: [torch.compile(fullgraph=True) 尚未实现](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/compat/torch/installers/compiler.py#L48)

<a id="task-7e6f9886bced"></a>

## 文本分类训练入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/nlp_example.py)

<a id="task-9f0ff3684dab"></a>

## 图像分类训练入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/cv_example.py)

<a id="task-ebb201a6c982"></a>

## 训练启动配置

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/config_yaml_templates)

<a id="task-4d78c33f6365"></a>

## 梯度累积

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/gradient_accumulation.py)

<a id="task-23ec68d05d8c"></a>

## 检查点保存与恢复

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/checkpointing.py)

<a id="task-3d37e4862cb5"></a>

## 训练日志与实验跟踪

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/tracking.py)

<a id="task-001b150cf380"></a>

## 多进程指标聚合

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/multi_process_metrics.py)

<a id="task-623b36d9ba4d"></a>

## 早停训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/early_stopping.py)

<a id="task-3c2931c28157"></a>

## 交叉验证

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/cross_validation.py)

<a id="task-86bf164d410a"></a>

## 自适应批大小与显存管理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/memory.py)

<a id="task-7380eb5eb7ea"></a>

## DeepSpeed 配置训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/deepspeed_with_config_support.py)

<a id="task-2b5614e83908"></a>

## FSDP 分片与峰值显存跟踪

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/fsdp_with_peak_mem_tracking.py)

<a id="task-4c87855a4d6a"></a>

## Local SGD 训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/local_sgd.py)

<a id="task-1ec97a9a830a"></a>

## DDP 通信钩子

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/ddp_comm_hook.py)

<a id="task-7f52ce8b0a9e"></a>

## 免调度优化器训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/schedule_free.py)

<a id="task-49a7112ea6c8"></a>

## FSDP2 多维并行训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/nd_parallel.py)

<a id="task-0344e22be5da"></a>

## 多机多卡远程启动

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/multigpu_remote_launcher.py)

<a id="task-4679193ca76a"></a>

## Megatron GPT 预训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/megatron_lm_gpt_pretraining.py)

<a id="task-a1961a4bd7da"></a>

## 分布式文本生成

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/phi2.py)

<a id="task-53d4b7b93f49"></a>

## 分布式图像生成

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_image_generation.py)

<a id="task-464ec7825ae2"></a>

## 分布式语音生成

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_speech_generation.py)

<a id="task-a795cb3d2f46"></a>

## 分布式图像理解

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/florence2.py)

<a id="task-e740c0a25ef2"></a>

## 分布式视频理解

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/llava_next_video.py)

<a id="task-08407fa1e6f4"></a>

## 流水线并行推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/pippy)

<a id="task-f8a0ebb425bf"></a>

## FSDP2 FP8 训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/fsdp2_fp8.py)

<a id="task-379971ccd6ab"></a>

## 训练性能剖析

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/profiler.py)

<a id="offline-training"></a>

## 本地训练对拍

[examples/offline_training.py](../examples/offline_training.py)

| 芯片 | 选定配置 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | float32, batch=4, width=2, 3 steps | 部分验证 | L3; max abs error=0; atol=1e-06, rtol=1e-05 | 分布式执行及其他规模/精度 |

<a id="execution-results"></a>

## 执行证据

- jittor CPU: 5/7 官方节点通过; upstream 1.10.1; framework 2.0.2; AMD EPYC 9554 64-Core Processor; SHA256 `89f8f02c577699a8fd77530ea8a239005736fcd88f13f63f621fd55e3d11a142`.
- torch CPU: 7/7 官方节点通过; upstream 1.10.1; framework 2.11.0+cpu; AMD EPYC 9554 64-Core Processor; SHA256 `e07ca692815e718ad494b059d92b165992835ca33e6850e642f9e1f61a706813`.
