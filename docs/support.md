# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

任务按建议实施优先级排序。每个示例按设备显示最近实测的 Jittor 提交对应的结果。点击状态查看实测的 Jittor 提交和配置。

[测试验收](testing.md) · [验证记录](validation.md) · [官方示例](upstream-guide.md)

| 任务 | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|
| [单测](testing.md) | [部分验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) |
| [文本分类训练入门](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/nlp_example.py) | [已验证](validation.md#task-7e6f9886bced) | [未验证](validation.md#task-7e6f9886bced) | [未验证](validation.md#task-7e6f9886bced) |
| [图像分类训练入门](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/cv_example.py) | [已验证](validation.md#task-9f0ff3684dab) | [未验证](validation.md#task-9f0ff3684dab) | [未验证](validation.md#task-9f0ff3684dab) |
| [训练启动配置](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/config_yaml_templates) | [已验证](validation.md#task-ebb201a6c982) | [未验证](validation.md#task-ebb201a6c982) | [未验证](validation.md#task-ebb201a6c982) |
| [梯度累积](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/gradient_accumulation.py) | [已验证](validation.md#task-4d78c33f6365) | [未验证](validation.md#task-4d78c33f6365) | [未验证](validation.md#task-4d78c33f6365) |
| [检查点保存与恢复](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/checkpointing.py) | [已验证](validation.md#task-23ec68d05d8c) | [未验证](validation.md#task-23ec68d05d8c) | [未验证](validation.md#task-23ec68d05d8c) |
| [训练日志与实验跟踪](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/tracking.py) | [已验证](validation.md#task-3d37e4862cb5) | [未验证](validation.md#task-3d37e4862cb5) | [未验证](validation.md#task-3d37e4862cb5) |
| [多进程指标聚合](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/multi_process_metrics.py) | [已验证](validation.md#task-001b150cf380) | [未验证](validation.md#task-001b150cf380) | [未验证](validation.md#task-001b150cf380) |
| [早停训练](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/early_stopping.py) | [已验证](validation.md#task-623b36d9ba4d) | [未验证](validation.md#task-623b36d9ba4d) | [未验证](validation.md#task-623b36d9ba4d) |
| [交叉验证](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/cross_validation.py) | [已验证](validation.md#task-3c2931c28157) | [未验证](validation.md#task-3c2931c28157) | [未验证](validation.md#task-3c2931c28157) |
| [自适应批大小与显存管理](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/memory.py) | [已验证](validation.md#task-86bf164d410a) | [未验证](validation.md#task-86bf164d410a) | [未验证](validation.md#task-86bf164d410a) |
| [DeepSpeed 配置训练](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/deepspeed_with_config_support.py) | [已验证](validation.md#task-7380eb5eb7ea) | [未验证](validation.md#task-7380eb5eb7ea) | [未验证](validation.md#task-7380eb5eb7ea) |
| [FSDP 分片与峰值显存跟踪](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/fsdp_with_peak_mem_tracking.py) | [已验证](validation.md#task-2b5614e83908) | [未验证](validation.md#task-2b5614e83908) | [未验证](validation.md#task-2b5614e83908) |
| [Local SGD 训练](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/local_sgd.py) | [已验证](validation.md#task-4c87855a4d6a) | [未验证](validation.md#task-4c87855a4d6a) | [未验证](validation.md#task-4c87855a4d6a) |
| [DDP 通信钩子](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/ddp_comm_hook.py) | [已验证](validation.md#task-1ec97a9a830a) | [未验证](validation.md#task-1ec97a9a830a) | [未验证](validation.md#task-1ec97a9a830a) |
| [免调度优化器训练](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/schedule_free.py) | [已验证](validation.md#task-7f52ce8b0a9e) | [未验证](validation.md#task-7f52ce8b0a9e) | [未验证](validation.md#task-7f52ce8b0a9e) |
| [FSDP2 多维并行训练](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/nd_parallel.py) | [已验证](validation.md#task-49a7112ea6c8) | [未验证](validation.md#task-49a7112ea6c8) | [未验证](validation.md#task-49a7112ea6c8) |
| [多机多卡远程启动](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/multigpu_remote_launcher.py) | [阻塞](validation.md#task-0344e22be5da) | [未验证](validation.md#task-0344e22be5da) | [未验证](validation.md#task-0344e22be5da) |
| [Megatron GPT 预训练](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/megatron_lm_gpt_pretraining.py) | [阻塞](validation.md#task-4679193ca76a) | [未验证](validation.md#task-4679193ca76a) | [未验证](validation.md#task-4679193ca76a) |
| [分布式文本生成](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/phi2.py) | [已验证](validation.md#task-a1961a4bd7da) | [未验证](validation.md#task-a1961a4bd7da) | [未验证](validation.md#task-a1961a4bd7da) |
| [分布式图像生成](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_image_generation.py) | [已验证](validation.md#task-53d4b7b93f49) | [未验证](validation.md#task-53d4b7b93f49) | [未验证](validation.md#task-53d4b7b93f49) |
| [分布式语音生成](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_speech_generation.py) | [已验证](validation.md#task-464ec7825ae2) | [未验证](validation.md#task-464ec7825ae2) | [未验证](validation.md#task-464ec7825ae2) |
| [分布式图像理解](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/florence2.py) | [阻塞](validation.md#task-a795cb3d2f46) | [未验证](validation.md#task-a795cb3d2f46) | [未验证](validation.md#task-a795cb3d2f46) |
| [分布式视频理解](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/llava_next_video.py) | [阻塞](validation.md#task-e740c0a25ef2) | [未验证](validation.md#task-e740c0a25ef2) | [未验证](validation.md#task-e740c0a25ef2) |
| [流水线并行推理](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/pippy) | [已验证](validation.md#task-08407fa1e6f4) | [未验证](validation.md#task-08407fa1e6f4) | [未验证](validation.md#task-08407fa1e6f4) |
| [FSDP2 FP8 训练](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/fsdp2_fp8.py) | [阻塞](validation.md#task-f8a0ebb425bf) | [未验证](validation.md#task-f8a0ebb425bf) | [未验证](validation.md#task-f8a0ebb425bf) |
| [训练性能剖析](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/profiler.py) | [已验证](validation.md#task-379971ccd6ab) | [未验证](validation.md#task-379971ccd6ab) | [未验证](validation.md#task-379971ccd6ab) |
