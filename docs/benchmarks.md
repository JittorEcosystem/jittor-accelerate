# 任务测速

[English](benchmarks.en.md)

测量三步 CPU 训练任务，计时包含初始化及张量实际求值。先完成数值对拍，再固定规模、线程数及硬件测速。

```bash
python tools/benchmark.py --backend jittor --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-jittor.json"
python tools/benchmark.py --backend torch --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-torch.json"
```

报告包含逐轮样本与墙钟中位耗时。设定性能目标前先选择代表工作负载规模。硬件性能结果待补充。
