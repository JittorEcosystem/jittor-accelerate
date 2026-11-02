# Accelerate on Jittor

[English](README.en.md)

Accelerate 1.10.1 的 Jittor Torch 前端集成、官方测试与可复现 CPU 示例。

离线示例通过 Accelerator.prepare/backward 执行三步 SGD 训练，对比 loss、全部参数/输入梯度及参数轨迹。

## 仓库内容

- 固定上游版本、官方测试原件及许可证
- 独立 Jittor/PyTorch 执行与数值对拍
- 任务级功能支持及分芯片验证记录
- 离线训练与测速工具

## 开始使用

1. [安装与运行](docs/quickstart.md)
2. [官方教程](docs/upstream-guide.md)
3. [测试与数值验收](docs/testing.md)
4. [测速](docs/benchmarks.md)

[功能与芯片支持](docs/support.md) · [验证记录](docs/validation.md)

## 版本与职责

| 组件 | 版本 |
|---|---|
| Accelerate | `1.10.1` / [`623cc0ba588d`](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f) |
| Jittor / jittor-compat | `2.0.2` / [`0a23c2410cf3`](https://github.com/Jittor/jittor/tree/0a23c2410cf3571e15200466b4caf4019f90d8cf) |
| 原生参考 | PyTorch `2.11.0+cpu` |
| Python | 3.11 |

本仓库维护测试与集成。公共 Torch API 问题修回 jittor-compat，计算问题修回 Jittor；确认可复现的上游私有接口不兼容后才增加运行时适配。

[维护说明](docs/development.md) · [来源与许可证](docs/sources.md)
