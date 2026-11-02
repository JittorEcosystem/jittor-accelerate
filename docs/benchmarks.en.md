# Task benchmarks

[中文](benchmarks.md)

Measure the three-step CPU training task, including setup and tensor materialization. Run correctness comparison first, then use matching dimensions, thread count and hardware for timing.

```bash
python tools/benchmark.py --backend jittor --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-jittor.json"
python tools/benchmark.py --backend torch --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-torch.json"
```

Reports contain individual samples and median wall time. Choose representative workload dimensions before setting performance targets. Hardware performance results are pending.
