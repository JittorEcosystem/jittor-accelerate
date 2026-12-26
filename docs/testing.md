# 测试与验收

[English](testing.en.md)

在两个环境中分别执行官方原始测试：

```bash
python tools/run_upstream_tests.py --backend jittor --output "$STATE/official-jittor.json"
python tools/run_upstream_tests.py --backend torch --output "$STATE/official-torch.json"
```

`--node` 可重复指定锁定的官方节点。默认节点如下。运行保留官方配置和 conftest，并校验安装包执行模块与上游提交的哈希。

两端的官方测试及 `examples/offline_training.py` 均可指定 `--device cpu`（默认）或 `--device cuda`。使用同一主机上的独立解释器；CUDA 要求同一 GPU UUID 且关闭 TF32。官方测试保留自身的设备选择及跳过规则，CUDA 环境不会把仅限 CPU 的断言移至 GPU。每个设备分别用 `tools/record_results.py --candidate-tests ... --oracle-tests ... --candidate-example ... --oracle-example ...` 导入对拍记录。旧版本证据归档，不计入当前支持状态。

官方示例在固定提交的干净 checkout 中独立执行；记录包含固定来源、完整命令、日志摘要、实际设备放置与服务端 fallback 计数：

```bash
python tools/run_example.py --backend jittor --device cpu --task examples/nlp_example.py \
  --checkout "$UPSTREAM" --cache-root "$STATE/jittor-cpu" \
  --output "$STATE/runs/nlp-jittor.json" --log "$STATE/logs/nlp-jittor.log"
python tools/record_example.py --run "$STATE/runs/nlp-jittor.json"
```

同一配置的独立原生 PyTorch 执行用 `--backend torch` 记录；`tools/compare_examples.py` 对比日志中的 epoch 指标，`tools/record_example.py --comparison` 写入对拍结果。未执行的示例保持未验证，失败记录同时保存错误与日志摘要。

每条 Jittor 记录都显式标注 `framework_source_commit`。当前集成分支头为 `upstream/lock.json:core_commit`；`previous_core_commits` 列出仍保留有效证据的先前头。记录可以使用其中任一固定提交，但其 `core_commit` 与 `framework_source_commit` 必须一致，验证页会为每条记录打印框架来源，避免两个固定提交的证据被静默混用。要迁移某任务的记录，需在新头重新执行该任务。

CUDA 示例在计算节点上以单卡 `accelerate launch` 执行；记录中的 `environment` 固定 `USE_TORCH_XLA=0` 与 `DS_ACCELERATOR=cuda`（CPU 运行为 `DS_ACCELERATOR=cpu`）。Jittor shim 提供 `torch_xla` stub，accelerate 默认会将其误判为 XLA；而只要环境安装了 DeepSpeed，accelerate 的 `prepare` 就会导入它并探测 `torch.mps`。这两个变量只选择既定设备，不改变示例或框架字节。数值对拍脚本接受 `--device cpu|cuda`，把同一模型、批次与产物移到指定设备执行。

当示例必须在已声明补丁上执行时，向 `run_example.py` 传入 `--framework-patch <manifest.json>`。清单固定基线核心提交、修复 PR（上游 `Jittor/jittor` 或开发 fork `uyzhang/jittor`）与每个补丁文件在基线和安装后的 sha256；补丁新增的文件以 `base_sha256: null` 标记，基线中必须确实不存在。运行器校验基线源码和已安装框架后，把清单摘要写入记录；可用 `--note` 记录该次执行的声明范围或排除项（例如缺少可选算子时的回退）。此类通过记录在支持表中记为已验证，并在验证页注明补丁来源与待合并的集成 PR；集成合并后需重新固定并重跑。

示例任务的声明验收范围是官方示例在文档配置下的完整执行（L1）：进程正常结束、日志完成且后端零 fallback，即记为该任务在对应设备上的已验证记录。独立原生 PyTorch 首步数值对拍（相同权重与固定批次，比较输出、全部参数梯度与输入梯度，声明 atol/rtol）与两框架 RNG 流不同的说明作为补充证据展示，不作为 L1 通过的前提。启动配置类示例的功能对拍同理。补丁上通过的记录同样记为已验证，但注明依赖的待合并 Jittor PR 与补丁摘要；各设备单元按自身证据标记，缺少硬件不阻塞其他设备。

- `tests/test_utils.py::UtilsTester::test_send_to_device`
- `tests/test_utils.py::UtilsTester::test_listify`
- `tests/test_optimizer.py::CPUOptimizerTester::test_accelerated_optimizer_pickling`
- `tests/test_utils.py::UtilsTester::test_honor_type`
- `tests/test_utils.py::UtilsTester::test_find_device`
- `tests/test_utils.py::UtilsTester::test_pad_across_processes`
- `tests/test_utils.py::UtilsTester::test_convert_to_fp32`



<a id="acceptance-criteria"></a>

## 验收标准

| 等级 | 证据 |
|---|---|
| L1 | 选定官方 API 执行完成，setup/call/teardown 全部通过。 |
| L2 | 独立原生参考，相同权重/输入/dtype/device；对比输出、全部参数与输入梯度，预先声明 atol/rtol。 |
| L3 | 三步 loss、参数与梯度轨迹；适用时验证 checkpoint 恢复。 |
| L4 | 代表规模、同步计时、内存及明确性能目标。 |

每项任务选择可运行代表配置，记录模型/checkpoint、规模、dtype、物理设备、容差与目标等级。其他变体保持未验证。CPU、CUDA、ROCm、Ascend 分别验收，记录节点和 worker 的实际张量位置及零 fallback。

本地示例使用 Linear 模型，权重固定 0.25、bias 0.1，SGD lr=0.05，三步训练，batch=4、width=2、float32；atol=1e-6、rtol=1e-5。Accelerate 执行 prepare/backward/optimizer。每步先检查输出、损失、输入梯度、全部参数梯度与更新参数的 dtype 和设备位置，再复制到 CPU 对拍。

未验证：缺少匹配执行证据。部分验证：所列配置已通过。阻塞：存在待满足前置条件或待解决失败。跳过与预期失败单独记录。

[当前结果](validation.md)

CPU nightly 重跑当前通过的 5 个官方节点及三步数值示例。默认运行器另外保留两个已记录的 nested/fullgraph 限制节点。

支持表仅展示 NVIDIA / CUDA、AMD / ROCm、Ascend。CPU 用于内部回归和数值对拍，已有 CPU 证据保留在验证记录中；每个示例无需先通过 CPU 验收。CUDA 可直接与同一设备上的独立原生 PyTorch 对拍，ROCm、Ascend 同理；前向、相关参数与输入梯度、容差、实际设备放置及零 fallback 要求保持不变。

## 训练协议回归

主仓的 Accelerate 训练控制与 scaler 协议用例在本仓 `tools/validation/` 中维护执行副本。`tools/run_integration_tests.py` 显式选择 CPU/CUDA，校验固定上游和安装后的框架源码，并记录每个节点的 setup/call/teardown、跳过、失败与回退计数。原生 PyTorch 使用独立解释器，候选使用配套的 core/compat 安装。

```bash
python tools/run_integration_tests.py --backend jittor --device cpu --output "$STATE/integration-candidate.json"
python tools/run_integration_tests.py --backend torch --device cpu --output "$STATE/integration-reference.json"
```

CUDA 将设备参数改为 `cuda`，在同一物理设备分配内执行两端。维护工具的 `pytest` 与这些真实运行时用例分别执行；协议回归不扩大官方示例的验收范围。

当前支持状态只使用与 `upstream/lock.json` 当前框架提交相符的执行；历史示例和补丁记录仍保留自身的源码身份。CUDA 协议对拍的同步配置必须在两端一致，`run_integration_tests.py` 记录 `CUDA_LAUNCH_BLOCKING`，导入器按运行时、设备和同步配置区分执行。失败保留为 finding；同步配置下通过的记录不授予异步配置支持。

## 托管 CI 与本地运行时交付

push/PR 的集成契约工作流属于 host 检查。定时/手动 CPU 运行时工作流在步骤中定义临时目录，避免在不支持 runner 上下文的 job env 位置引用它。数值执行要求能下载 `upstream/lock.json` 指定的核心提交；该集成提交尚未公开期间，应使用匹配的本地 wheel 交付复现。Host 成功不表示 GitHub 已完成定时运行时安装或 CPU/CUDA 验收。

[旧框架证据归档](../support/prior-framework-evidence.json)保留上游 main 新增的昇腾记录、原始核心版本与原始结果文件哈希；这些记录需要在当前 pin 上重新执行后，才能授予当前设备验收。
