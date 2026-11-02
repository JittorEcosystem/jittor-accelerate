# 验证记录

[English](validation.en.md)

[功能支持](support.md) · [验收标准](testing.md#acceptance-criteria)

<a id="unit-tests"></a>

## 单测

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 7 个官方节点 | 部分验证 | jittor: 5/7 通过; torch: 7/7 通过 | 其余官方测试及分布式 worker |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`tests/test_utils.py::UtilsTester::test_send_to_device`, `tests/test_utils.py::UtilsTester::test_listify`, `tests/test_optimizer.py::CPUOptimizerTester::test_accelerated_optimizer_pickling`, `tests/test_utils.py::UtilsTester::test_honor_type`, `tests/test_utils.py::UtilsTester::test_find_device`, `tests/test_utils.py::UtilsTester::test_pad_across_processes`, `tests/test_utils.py::UtilsTester::test_convert_to_fp32`

- `tests/test_utils.py::UtilsTester::test_pad_across_processes`: [嵌套张量尚不具备完整 Tensor 身份（KI-COMPAT-003）](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/agent/manuals/known-issues.md#ki-compat-003-a-nested-tensor-is-not-a-tensor)
- `tests/test_utils.py::UtilsTester::test_convert_to_fp32`: [torch.compile(fullgraph=True) 尚未实现](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/compat/torch/installers/compiler.py#L48)

<a id="offline-training"></a>

## 离线训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | float32, batch=4, width=2, 3 steps | 部分验证 | L3; max abs error=0; atol=1e-06, rtol=1e-05 | 分布式执行及其他规模/精度 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/offline_training.py`

<a id="task-dd8e871db68d"></a>

## 加速训练 · checkpointing

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/checkpointing.py`

<a id="task-0548a93ea6c1"></a>

## 加速训练 · cross validation

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/cross_validation.py`

<a id="task-5eeb280d7945"></a>

## 加速训练 · ddp comm hook

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/ddp_comm_hook.py`

<a id="task-b75d5ff3894f"></a>

## 加速训练 · deepspeed with config support

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/deepspeed_with_config_support.py`

<a id="task-aa5d90754a4b"></a>

## 加速训练 · early stopping

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/early_stopping.py`

<a id="task-276a51a00ec6"></a>

## 加速训练 · fsdp with peak mem tracking

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/fsdp_with_peak_mem_tracking.py`

<a id="task-d202779e9220"></a>

## 加速训练 · gradient accumulation

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/automatic_gradient_accumulation.py`, `examples/by_feature/gradient_accumulation.py`

<a id="task-e892f78cffbc"></a>

## 加速训练 · gradient accumulation for autoregressive models

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/gradient_accumulation_for_autoregressive_models.py`

<a id="task-945385e3cdc2"></a>

## 加速训练 · local sgd

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/local_sgd.py`

<a id="task-1508bedf8829"></a>

## 加速训练 · megatron lm gpt pretraining

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/megatron_lm_gpt_pretraining.py`

<a id="task-4d5474d88798"></a>

## 加速训练 · memory

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/memory.py`

<a id="task-e9c29e9c5a77"></a>

## 加速训练 · multi process metrics

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/multi_process_metrics.py`

<a id="task-2e2d29b0a393"></a>

## 加速训练 · profiler

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/profiler.py`

<a id="task-57eb37d171f5"></a>

## 加速训练 · schedule free

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/schedule_free.py`

<a id="task-466f7935a2d9"></a>

## 加速训练 · tracking

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/by_feature/tracking.py`

<a id="task-af5ebc781d82"></a>

## 加速训练 · cv example

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/complete_cv_example.py`, `examples/cv_example.py`

<a id="task-c762eb95e280"></a>

## 加速训练 · fsdp2 fp8

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/fsdp2/fsdp2_fp8.py`

<a id="task-3bc650bbb50f"></a>

## 加速训练 · nd parallel

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/fsdp2/nd_parallel.py`

<a id="task-50625f5e9738"></a>

## 加速训练 · distributed image generation

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/inference/distributed/distributed_image_generation.py`

<a id="task-8513e669e7fb"></a>

## 加速训练 · distributed speech generation

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/inference/distributed/distributed_speech_generation.py`

<a id="task-49ee4cba7ba5"></a>

## 加速训练 · florence2

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/inference/distributed/florence2.py`

<a id="task-7b23b396c974"></a>

## 加速训练 · llava next video

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/inference/distributed/llava_next_video.py`

<a id="task-3c1429247de8"></a>

## 加速训练 · multigpu remote launcher

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/multigpu_remote_launcher.py`

<a id="task-e2925ea59a3c"></a>

## 加速训练 · nlp example

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

入口：`examples/complete_nlp_example.py`, `examples/nlp_example.py`

<a id="execution-results"></a>

## 执行证据

- jittor CPU: 5/7 官方节点通过; upstream 1.10.1; framework 2.0.2; AMD EPYC 9554 64-Core Processor; SHA256 `89f8f02c577699a8fd77530ea8a239005736fcd88f13f63f621fd55e3d11a142`.
- torch CPU: 7/7 官方节点通过; upstream 1.10.1; framework 2.11.0+cpu; AMD EPYC 9554 64-Core Processor; SHA256 `e07ca692815e718ad494b059d92b165992835ca33e6850e642f9e1f61a706813`.
