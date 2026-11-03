# 维护说明

[English](development.en.md)

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python tools/support_matrix.py
python tools/upstream_inventory.py --checkout "$UPSTREAM_SOURCE"
```

更新上游时，从固定提交的干净 checkout 重新生成文件/运行模块哈希并发现可执行示例。保留许可证，复核任务分组，在两个环境重跑受影响官方节点。原始产物保存在仓库外，再将源码身份、选定节点、可读结果与产物哈希写入 `support/results.json`。通过 `python tools/support_matrix.py --update` 生成双语页面。

CI 检查源码完整性、证据拒绝规则与文档一致性。首次 JIT 编译串行，每次执行使用独立缓存。生成页统一由生成器维护，中英文同步更新。

```bash
python tools/record_results.py --candidate-tests "$STATE/official-jittor.json" --oracle-tests "$STATE/official-torch.json" --candidate-example "$STATE/candidate.json" --oracle-example "$STATE/oracle.json"
python tools/support_matrix.py --update
```

支持行按官方实际任务目录分组；双语语义名称只在 `support/tasks.json` 维护，同目录的模型与脚本变体合并展示。本地训练对拍保留独立[验证记录](validation.md#offline-training)。

任务按实施优先级排列：单测固定第一，其后以 `support/tasks.json` 的键顺序为准，同时用于支持页和验证页。新增任务须明确插入位置，依次考虑常用核心链路、主流扩展、分布式规模化、专项性能或小众集成，不按名称或验证状态自动排序。

支持表仅展示 NVIDIA / CUDA、AMD / ROCm、Ascend。CPU 用于内部回归和数值对拍，已有 CPU 证据保留在验证记录中；每个示例无需先通过 CPU 验收。CUDA 可直接与同一设备上的独立原生 PyTorch 对拍，ROCm、Ascend 同理；前向、相关参数与输入梯度、容差、实际设备放置及零 fallback 要求保持不变。
