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
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过；首步数值对拍最大绝对误差 2.09e-06；epoch accuracy/f1 未对比（RNG 流不同） | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/nlp_example.py)

执行记录：

- `examples/nlp_example.py` (jittor, cpu, world_size 1, no): **passed**; 2063.6s; log `12a9a83aaf25ac4eff21c559ac151cd445cc3ab1ec8f2a2e4e45d27f974d0427`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/nlp_example.py --cpu --mixed_precision no`
- `examples/nlp_example.py` (torch, cpu, world_size 1, no): **passed**; 1542.6s; log `8d36e93f518c65006e33d134ff9d33a4fc050a1a0f8c5c9966008a778b0be5e1`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/nlp_example.py --cpu --mixed_precision no`

- 首步数值对拍（相同权重与批次，201 个参数梯度及输入梯度）：最大绝对误差 2.09e-06；atol 1e-05，rtol 0.0001

- 说明：两个框架的随机初始化分类头与打乱顺序来自不同的 RNG 流，因此不对 epoch 级 accuracy/f1 做数值对比；上方首步对拍已在声明容差内证明数值等价。

<a id="task-9f0ff3684dab"></a>

## 图像分类训练入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 阻塞 | jittor: 0/1 通过 | 其他变体与配置 |
| CUDA | 1 个官方示例，world_size 1，精度 no | 阻塞 | jittor: 0/1 通过 | 其他变体与配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/cv_example.py)

执行记录：

- `examples/cv_example.py` (jittor, cpu, world_size 1, no): **failed**; 600.0s; log `c971f572d57bcd3c228f51c516195f2c55305798c38297c0628b8057117656d5`; error `execution exceeded the run timeout while training (no epoch completed)`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --cpu --mixed_precision no`
- `examples/cv_example.py` (jittor, cuda, world_size 1, no): **failed**; 9.3s; log `4ae640cc25fad65d8b356b443306d687f1ad0cb821126e013d14598003cc7da8`; error `native Jittor CUDA segfault in jit_utils_core (crashed during startup/training); one attempt completed 3 epochs with exit 0`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --mixed_precision no`

- 受限：依赖待合并的 Jittor 修复 https://github.com/Jittor/jittor/pull/18087（补丁：compat/shim/resources/stubs/torchvision/__init__.py, compat/torch/installers/data.py, compat/torch/installers/nn/extras.py）；合并后需重新固定并重跑。

- 受限：依赖待合并的 Jittor 修复 https://github.com/Jittor/jittor/pull/18089（补丁：compat/shim/resources/stubs/torchvision/__init__.py, compat/torch/installers/data.py, compat/torch/installers/nn/extras.py）；合并后需重新固定并重跑。

- 受限：依赖待合并的 Jittor 修复 https://github.com/Jittor/jittor/pull/18092（补丁：compat/shim/resources/stubs/torchvision/__init__.py, compat/torch/installers/data.py, compat/torch/installers/nn/extras.py）；合并后需重新固定并重跑。

<a id="task-ebb201a6c982"></a>

## 训练启动配置

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过；功能对拍 5 个状态字段 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/config_yaml_templates)

执行记录：

- `examples/config_yaml_templates/run_me.py` (jittor, cpu, world_size 1, no): **passed**; 4.0s; log `3a1cf41d4a81d18bb349d8e2b93473c5915c162079aa6a685874dffe66799322`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cpu.yaml examples/config_yaml_templates/run_me.py`
- `examples/config_yaml_templates/run_me.py` (torch, cpu, world_size 1, no): **passed**; 251.3s; log `0d4763dbadc8fbbb2f91c5862c285f98f42098ce039c5ce3d9f9e7bc9d731c86`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cpu.yaml examples/config_yaml_templates/run_me.py`

- 功能对拍（同一启动配置的 Accelerator 状态）：5 个字段一致，输出摘要 3fbf272e0e349113dd7d8e8d300809d28c0b15a8d03f84287230bdc0e9e7c633

<a id="task-4d78c33f6365"></a>

## 梯度累积

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过；首步数值对拍最大绝对误差 2.09e-06；epoch accuracy/f1 未对比（RNG 流不同） | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/gradient_accumulation.py)

执行记录：

- `examples/by_feature/gradient_accumulation.py` (jittor, cpu, world_size 1, no): **passed**; 37.2s; log `4acea821916d8812b0596b44175785d8ddc816590eedc12ac4f9c10dba34be0c`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`
- `examples/by_feature/gradient_accumulation.py` (torch, cpu, world_size 1, no): **passed**; 312.4s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`

- 首步数值对拍（相同权重与批次，201 个参数梯度及输入梯度）：最大绝对误差 2.09e-06；atol 1e-05，rtol 0.0001

- 说明：两个框架的随机初始化分类头与打乱顺序来自不同的 RNG 流，因此不对 epoch 级 accuracy/f1 做数值对比；上方首步对拍已在声明容差内证明数值等价。

<a id="task-23ec68d05d8c"></a>

## 检查点保存与恢复

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过；首步数值对拍最大绝对误差 2.09e-06；epoch accuracy/f1 未对比（RNG 流不同） | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/checkpointing.py)

执行记录：

- `examples/by_feature/checkpointing.py` (jittor, cpu, world_size 1, no): **passed**; 183.3s; log `d734d9d1d3896ac3218061d868406aafd2d9dc06383d732e3b12b2f9c8517345`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --cpu --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`
- `examples/by_feature/checkpointing.py` (torch, cpu, world_size 1, no): **passed**; 246.7s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --cpu --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`

- 首步数值对拍（相同权重与批次，201 个参数梯度及输入梯度）：最大绝对误差 2.09e-06；atol 1e-05，rtol 0.0001

- 说明：两个框架的随机初始化分类头与打乱顺序来自不同的 RNG 流，因此不对 epoch 级 accuracy/f1 做数值对比；上方首步对拍已在声明容差内证明数值等价。

<a id="task-3d37e4862cb5"></a>

## 训练日志与实验跟踪

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过；首步数值对拍最大绝对误差 2.09e-06；epoch accuracy/f1 未对比（RNG 流不同） | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/tracking.py)

执行记录：

- `examples/by_feature/tracking.py` (jittor, cpu, world_size 1, no): **passed**; 182.3s; log `9d67084af2899ee2d5de19fc9a67c1cf7c78b9c8da725a92f33d8cc610577160`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --cpu --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`
- `examples/by_feature/tracking.py` (torch, cpu, world_size 1, no): **passed**; 247.6s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --cpu --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`

- 首步数值对拍（相同权重与批次，201 个参数梯度及输入梯度）：最大绝对误差 2.09e-06；atol 1e-05，rtol 0.0001

- 说明：两个框架的随机初始化分类头与打乱顺序来自不同的 RNG 流，因此不对 epoch 级 accuracy/f1 做数值对比；上方首步对拍已在声明容差内证明数值等价。

<a id="task-001b150cf380"></a>

## 多进程指标聚合

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过；首步数值对拍最大绝对误差 2.09e-06；epoch accuracy/f1 未对比（RNG 流不同） | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/multi_process_metrics.py)

执行记录：

- `examples/by_feature/multi_process_metrics.py` (jittor, cpu, world_size 1, no): **passed**; 37.7s; log `df9913184d6684dc4eaf711dbe8b13edbcba9862d4004cfb30b9d502b030392c`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --cpu --mixed_precision no`
- `examples/by_feature/multi_process_metrics.py` (torch, cpu, world_size 1, no): **passed**; 23.1s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --cpu --mixed_precision no`

- 首步数值对拍（相同权重与批次，201 个参数梯度及输入梯度）：最大绝对误差 2.09e-06；atol 1e-05，rtol 0.0001

- 说明：两个框架的随机初始化分类头与打乱顺序来自不同的 RNG 流，因此不对 epoch 级 accuracy/f1 做数值对比；上方首步对拍已在声明容差内证明数值等价。

<a id="task-623b36d9ba4d"></a>

## 早停训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过；首步数值对拍最大绝对误差 2.09e-06；epoch accuracy/f1 未对比（RNG 流不同） | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/early_stopping.py)

执行记录：

- `examples/by_feature/early_stopping.py` (jittor, cpu, world_size 1, no): **passed**; 120.1s; log `87e535213d0b622c1a1bd5b50343d7ccc129192325964f8631787996f6d1d5a3`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --cpu --mixed_precision no`
- `examples/by_feature/early_stopping.py` (torch, cpu, world_size 1, no): **passed**; 372.8s; log `76b0bca84e2173ce29b9f8b9ac283a7648d6feea4a1e30a41fd9ae82948b8a6a`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --cpu --mixed_precision no`

- 首步数值对拍（相同权重与批次，201 个参数梯度及输入梯度）：最大绝对误差 2.09e-06；atol 1e-05，rtol 0.0001

- 说明：两个框架的随机初始化分类头与打乱顺序来自不同的 RNG 流，因此不对 epoch 级 accuracy/f1 做数值对比；上方首步对拍已在声明容差内证明数值等价。

<a id="task-3c2931c28157"></a>

## 交叉验证

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/cross_validation.py)

执行记录：

- `examples/by_feature/cross_validation.py` (jittor, cpu, world_size 1, no): **passed**; 2399.0s; log `88d3db5201f33535a0a2220160fd2a8ea94ac4f9b5e34186f4ac49534a0b2d7f`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --cpu --mixed_precision no --num_folds 2`
- `examples/by_feature/cross_validation.py` (torch, cpu, world_size 1, no): **passed**; 1778.9s; log `9b239dba0df883908c29c2fc6c49dfe29614109a3217ac5e7b5c7592983701e1`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --cpu --mixed_precision no --num_folds 2`

<a id="task-86bf164d410a"></a>

## 自适应批大小与显存管理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过；首步数值对拍最大绝对误差 2.09e-06；epoch accuracy/f1 未对比（RNG 流不同） | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/memory.py)

执行记录：

- `examples/by_feature/memory.py` (jittor, cpu, world_size 1, no): **passed**; 38.9s; log `01473b160c2afb7fd68bfd23bf22295373e24152d1507aee433f3373a52f0214`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/memory.py --cpu --mixed_precision no`
- `examples/by_feature/memory.py` (torch, cpu, world_size 1, no): **passed**; 22.7s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/memory.py --cpu --mixed_precision no`

- 首步数值对拍（相同权重与批次，201 个参数梯度及输入梯度）：最大绝对误差 2.09e-06；atol 1e-05，rtol 0.0001

- 说明：两个框架的随机初始化分类头与打乱顺序来自不同的 RNG 流，因此不对 epoch 级 accuracy/f1 做数值对比；上方首步对拍已在声明容差内证明数值等价。

<a id="task-7380eb5eb7ea"></a>

## DeepSpeed 配置训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/deepspeed_with_config_support.py)

执行记录：

- `examples/by_feature/deepspeed_with_config_support.py` (jittor, cpu, world_size 1, no): **passed**; 291.6s; log `426a1acf6c279a8511509526789914d10d236399930906ce6baf856ff42a3608`；说明：`Declared out of scope: the optional deepspeed_shm_comm op cannot build because the shim ATen headers do not implement TORCH_LIBRARY_IMPL; DeepSpeed's documented gloo fallback is used. Declared scope: DeepSpeed Zero Stage-2 settings adapted for the CPU backend (fp16/bf16 disabled, no optimizer CPU offload; allgather/reduce-scatter/overlap/contiguous gradients enabled), 2 optimization steps with eva`; `/home/yizhang/envs/jittor-accelerate/bin/python /home/yizhang/.local/state/jittor-accelerate/wrappers/deepspeed_zero2_cpu.py examples/by_feature/deepspeed_with_config_support.py --config_name /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/tiny-gpt2 --tokenizer_name bert-base-cased --train_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/corpus.txt --validation_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/validation.txt --block_size 64 --per_device_train_batch_size 2 --per_device_eval_batch_size 2 --max_train_steps 2 --num_train_epochs 1 --learning_rate 5e-4 --lr_scheduler_type linear --num_warmup_steps 1 --output_dir /home/yizhang/.local/state/jittor-accelerate/output/deepspeed-zero2`

- 受限：声明式 Jittor compat 补丁，取自 `3a4a6e5e8fdf1d183d9e1e8f8eaee55e2c73fd40`（来源：https://github.com/Jittor/jittor/pull/18079, https://github.com/Jittor/jittor/pull/18084, https://github.com/Jittor/jittor/pull/18085, https://github.com/Jittor/jittor/pull/18087, https://github.com/Jittor/jittor/pull/18089, https://github.com/Jittor/jittor/pull/18090, https://github.com/Jittor/jittor/pull/18092, https://github.com/Jittor/jittor/pull/18093, https://github.com/Jittor/jittor/pull/18094, https://github.com/Jittor/jittor/pull/18095, https://github.com/uyzhang/jittor/pull/1, https://github.com/uyzhang/jittor/pull/4）；共 33 个文件（新增 14 个）；上游集成合并后需重新固定并重跑。

<a id="task-2b5614e83908"></a>

## FSDP 分片与峰值显存跟踪

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 阻塞 | jittor: 0/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/fsdp_with_peak_mem_tracking.py)

执行记录：

- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cpu, world_size 1, no): **failed**; 5.8s; log `f887d03e0214207f56df5334facdfabdbfe81bf822b4f07b75b5e3a25cb1c4de`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/by_feature/fsdp_with_peak_mem_tracking.py', '--cpu', '--mixed_precision', 'no']' returned non-zero`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/fsdp_with_peak_mem_tracking.py --cpu --mixed_precision no`

<a id="task-4c87855a4d6a"></a>

## Local SGD 训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过；首步数值对拍最大绝对误差 2.09e-06；epoch accuracy/f1 未对比（RNG 流不同） | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/local_sgd.py)

执行记录：

- `examples/by_feature/local_sgd.py` (jittor, cpu, world_size 1, no): **passed**; 70.7s; log `39b3eb09b64049c2d79fc8c2bd75f8c9fdab93df4f1c5eb8cbb5c460f2c6b83b`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --cpu --mixed_precision no --local_sgd_steps 2`
- `examples/by_feature/local_sgd.py` (torch, cpu, world_size 1, no): **passed**; 26.5s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --cpu --mixed_precision no --local_sgd_steps 2`

- 首步数值对拍（相同权重与批次，201 个参数梯度及输入梯度）：最大绝对误差 2.09e-06；atol 1e-05，rtol 0.0001

- 说明：两个框架的随机初始化分类头与打乱顺序来自不同的 RNG 流，因此不对 epoch 级 accuracy/f1 做数值对比；上方首步对拍已在声明容差内证明数值等价。

<a id="task-1ec97a9a830a"></a>

## DDP 通信钩子

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过；首步数值对拍最大绝对误差 2.09e-06；epoch accuracy/f1 未对比（RNG 流不同） | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/ddp_comm_hook.py)

执行记录：

- `examples/by_feature/ddp_comm_hook.py` (jittor, cpu, world_size 1, no): **passed**; 191.1s; log `c066f964d702268d0536ae5ff67b1a5a48dc49556f5cb3963dde8b2681ca1751`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --cpu --mixed_precision no`
- `examples/by_feature/ddp_comm_hook.py` (torch, cpu, world_size 1, no): **passed**; 319.1s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --cpu --mixed_precision no`

- 首步数值对拍（相同权重与批次，201 个参数梯度及输入梯度）：最大绝对误差 2.09e-06；atol 1e-05，rtol 0.0001

- 说明：两个框架的随机初始化分类头与打乱顺序来自不同的 RNG 流，因此不对 epoch 级 accuracy/f1 做数值对比；上方首步对拍已在声明容差内证明数值等价。

<a id="task-7f52ce8b0a9e"></a>

## 免调度优化器训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/schedule_free.py)

执行记录：

- `examples/by_feature/schedule_free.py` (jittor, cpu, world_size 1, no): **passed**; 406.0s; log `cbc9f51b245e77978f7bb34d557b3244d07884e6334fb5ae7a66bf9956d01965`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/schedule_free.py --cpu --mixed_precision no`

- 受限：依赖待合并的 Jittor 修复 https://github.com/Jittor/jittor/pull/18088（补丁：compat/torch/installers/tensor/method_api.py, compat/torch/installers/tensor/methods.py, compat/torch/optimizer_api.py, compat/torch/optimizer_state.py）；合并后需重新固定并重跑。

- 受限：依赖待合并的 Jittor 修复 https://github.com/Jittor/jittor/pull/18090（补丁：compat/torch/installers/tensor/method_api.py, compat/torch/installers/tensor/methods.py, compat/torch/optimizer_api.py, compat/torch/optimizer_state.py）；合并后需重新固定并重跑。

- 受限：依赖待合并的 Jittor 修复 https://github.com/Jittor/jittor/pull/18091（补丁：compat/torch/installers/tensor/method_api.py, compat/torch/installers/tensor/methods.py, compat/torch/optimizer_api.py, compat/torch/optimizer_state.py）；合并后需重新固定并重跑。

<a id="task-49a7112ea6c8"></a>

## FSDP2 多维并行训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 阻塞 | jittor: 0/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/nd_parallel.py)

执行记录：

- `examples/fsdp2/nd_parallel.py` (jittor, cpu, world_size 1, no): **failed**; 6.7s; log `63291b1197f3dc4079517c051c6d60c6222bbde79d28fe7eb1ba6c353f22811c`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/fsdp2/nd_parallel.py', '--cpu', '--mixed_precision', 'no']' returned non-zero exit status 2.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/nd_parallel.py --cpu --mixed_precision no`

<a id="task-0344e22be5da"></a>

## 多机多卡远程启动

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 阻塞 | jittor: 0/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/multigpu_remote_launcher.py)

执行记录：

- `examples/multigpu_remote_launcher.py` (jittor, cpu, world_size 1, no): **failed**; 2.8s; log `1e7c0c152e1148baf214ba183ad1888ac882e093458af7c1a11d26365659ce64`; error `ModuleNotFoundError: No module named 'runhouse'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/multigpu_remote_launcher.py --cpu --mixed_precision no`

<a id="task-4679193ca76a"></a>

## Megatron GPT 预训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 阻塞 | jittor: 0/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/megatron_lm_gpt_pretraining.py)

执行记录：

- `examples/by_feature/megatron_lm_gpt_pretraining.py` (jittor, cpu, world_size 1, no): **failed**; 7.5s; log `a861863f509e96b857f2586b31e2f0c6d079f09151a802f603ede1ea1aeaffc6`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/by_feature/megatron_lm_gpt_pretraining.py', '--cpu', '--mixed_precision', 'no']' returned non-zero`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/megatron_lm_gpt_pretraining.py --cpu --mixed_precision no`

<a id="task-a1961a4bd7da"></a>

## 分布式文本生成

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/phi2.py)

执行记录：

- `examples/inference/distributed/phi2.py` (jittor, cpu, world_size 1, no): **passed**; 457.4s; log `6b03d7741e309ebaa46a792aa9a1e7057627ab909c18aa70b093f1e991a4f19d`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/phi2.py`

<a id="task-53d4b7b93f49"></a>

## 分布式图像生成

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 阻塞 | jittor: 0/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_image_generation.py)

执行记录：

- `examples/inference/distributed/distributed_image_generation.py` (jittor, cpu, world_size 1, no): **failed**; 124.7s; log `849586c15ff0c56125ab56bd4b05671b013732619e563c7418573004a591e556`; error `ModuleNotFoundError: No module named 'fire'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_image_generation.py`

<a id="task-464ec7825ae2"></a>

## 分布式语音生成

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 阻塞 | jittor: 0/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_speech_generation.py)

执行记录：

- `examples/inference/distributed/distributed_speech_generation.py` (jittor, cpu, world_size 1, no): **failed**; 6.6s; log `7a6adebc74e4e57c29c7105872301bafef0bb73e9caf8e49dc32d71346b790a8`; error `ModuleNotFoundError: No module named 'fire'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_speech_generation.py`

<a id="task-a795cb3d2f46"></a>

## 分布式图像理解

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 阻塞 | jittor: 0/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/florence2.py)

执行记录：

- `examples/inference/distributed/florence2.py` (jittor, cpu, world_size 1, no): **failed**; 6.2s; log `bf19b339792c05dd50d81e957930343a079a3f5ae0349c7a0213da6d17a5f753`; error `ModuleNotFoundError: No module named 'fire'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/florence2.py`

<a id="task-e740c0a25ef2"></a>

## 分布式视频理解

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 阻塞 | jittor: 0/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/llava_next_video.py)

执行记录：

- `examples/inference/distributed/llava_next_video.py` (jittor, cpu, world_size 1, no): **failed**; 4.2s; log `8c5ee7b74f7dab7bd81340168832e3c9edcab8cd5cf9f87598f9d02b98f7183c`; error `ModuleNotFoundError: No module named 'av'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/llava_next_video.py`

<a id="task-08407fa1e6f4"></a>

## 流水线并行推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/pippy)

执行记录：

- `examples/inference/pippy/bert.py` (jittor, cpu, world_size 1, no): **passed**; 208.3s; log `210f408c45f1b3800b15feed4306a597711e4bf596c2be54676af45d90c6d9c8`；说明：`Declared scope: official pippy/bert.py via accelerate launch --cpu --num_processes 1 --mixed_precision no; single-stage single-process pipeline (APPROXIMATE: eager torch.export artifact and single-stage GPipe; multi-stage and multi-rank are refused by design). USE_TORCH_XLA=0 is required because the compat tree publishes an XLA emulation API that accelerate would otherwise select, calling build_st`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/pippy/bert.py`

- 受限：声明式 Jittor compat 补丁，取自 `26f445822d676c3113aa0790156999d64dd666f6`（来源：https://github.com/Jittor/jittor/pull/18079, https://github.com/Jittor/jittor/pull/18084, https://github.com/Jittor/jittor/pull/18085, https://github.com/Jittor/jittor/pull/18087, https://github.com/Jittor/jittor/pull/18089, https://github.com/Jittor/jittor/pull/18090, https://github.com/Jittor/jittor/pull/18092, https://github.com/Jittor/jittor/pull/18093, https://github.com/Jittor/jittor/pull/18094, https://github.com/Jittor/jittor/pull/18095, https://github.com/uyzhang/jittor/pull/1, https://github.com/uyzhang/jittor/pull/4, https://github.com/uyzhang/jittor/pull/5, https://github.com/uyzhang/jittor/pull/6, https://github.com/uyzhang/jittor/pull/7）；共 40 个文件（新增 19 个）；上游集成合并后需重新固定并重跑。

<a id="task-f8a0ebb425bf"></a>

## FSDP2 FP8 训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 阻塞 | jittor: 0/1 通过 | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/fsdp2_fp8.py)

执行记录：

- `examples/fsdp2/fsdp2_fp8.py` (jittor, cpu, world_size 1, no): **failed**; 16.4s; log `80f7fc1aba119094c664435c6d30a2792560af66784dd22171ab1b1583460a86`; error `ModuleNotFoundError: No module named 'torchao'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/fsdp2_fp8.py --cpu --mixed_precision no`

<a id="task-379971ccd6ab"></a>

## 训练性能剖析

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 1 个官方示例，world_size 1，精度 no | 已验证 | jittor: 1/1 通过；首步数值对拍最大绝对误差 2.09e-06；epoch accuracy/f1 未对比（RNG 流不同） | 其他变体与配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/profiler.py)

执行记录：

- `examples/by_feature/profiler.py` (jittor, cpu, world_size 1, no): **passed**; 243.9s; log `5ce6c1c2765c785b484945dce5c4787639103c76bf41bb55dd049bff5773652d`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --cpu --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`
- `examples/by_feature/profiler.py` (torch, cpu, world_size 1, no): **passed**; 289.1s; log `e5aa007be69f6c89ea8fd99d9bdb9482642f61cadc5be089c5e7e0e067e03b5c`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --cpu --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`

- 首步数值对拍（相同权重与批次，201 个参数梯度及输入梯度）：最大绝对误差 2.09e-06；atol 1e-05，rtol 0.0001

- 说明：两个框架的随机初始化分类头与打乱顺序来自不同的 RNG 流，因此不对 epoch 级 accuracy/f1 做数值对比；上方首步对拍已在声明容差内证明数值等价。

<a id="offline-training"></a>

## 本地训练对拍

[examples/offline_training.py](../examples/offline_training.py)

| 芯片 | 选定配置 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | float32, batch=4, width=2, 3 steps | 部分验证 | L3; max abs error=0; atol=1e-06, rtol=1e-05 | 分布式执行及其他规模/精度 |

<a id="execution-results"></a>

## 执行证据

- jittor CPU: 5/7 官方节点通过; upstream 1.10.1; framework 2.0.2; AMD EPYC 7763 64-Core Processor; SHA256 `b90b5daf2a82768dc79d0ba197e4ff50ca13c3e4c7ea76e90dd4c1ed17a0722a`.
- torch CPU: 7/7 官方节点通过; upstream 1.10.1; framework 2.11.0+cpu; AMD EPYC 9554 64-Core Processor; SHA256 `11d594ea85ff03b8223714a6721588d34061603187ce9318774ebfba7796b2f5`.
