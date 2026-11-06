# 任务测速

[English](benchmarks.en.md)

本页在单张 NVIDIA GeForce RTX 4090 上对比 accelerate 1.10.1 三个官方示例在 Jittor Torch 前端与原生 PyTorch CUDA 上的逐步耗时和端到端墙钟。两边使用相同的数据、模型、批大小、随机种子和 fp32 精度；Jittor 使用 strict CUDA 数学，原生 PyTorch 关闭 TF32。文末保留原有的 CPU 三步任务测量。

## 对比方法

| 组件 | Jittor | 原生 PyTorch |
|---|---|---|
| 框架 | Jittor 2.0.2（core `2be8a7ca`） | PyTorch 2.11.0+cu126 |
| accelerate | 1.10.1 | 1.10.1 |
| CUDA | 13.0 pip wheels | 12.6 pip wheels |
| transformers / datasets / timm | 4.55.2 / 4.0.0 / 1.0.31 | 4.55.2 / 4.0.0 / 1.0.31 |
| 精度 | fp32，`JT_CUDA_KERNEL_MATH=strict` | fp32，`allow_tf32=False`、`fp32_precision=ieee` |
| 设备 | `cuda`，fallback 计数 0 | `cuda` |

工作负载为固定上游版本 `623cc0ba588d` 的三个官方示例，均由 `accelerate launch --num_processes 1 --mixed_precision no` 启动：

- `nlp_example`：GLUE/MRPC，`bert-base-cased`，batch 16，3 epoch（687 步）。
- `cv_example`：Oxford-IIIT Pets（3680 张），`resnet50d`，batch 64，3 epoch（138 步）。
- `inference/pippy/bert.py`：`bert-base-uncased`，序列长度 512，单 rank 推理。示例的第二条输入批大小按 rank 数硬编码为 2；单卡下两侧都把该维度截到 1，使原生 pipeline 接受。

计时规则：每次 `optimizer.step` 前同步 CUDA 并记录时刻，相邻时刻之差为一步；排除前 5 步后给出中位数和 p90。端到端为 `accelerate launch` 子进程墙钟。所有 Jittor 运行使用独立于仓库的 JIT 缓存；先做一次冷缓存运行，再在同一缓存上做热运行。数据加载等待时间通过包裹 `DataLoader.__iter__` 单独统计。

## 稳态结果

热缓存、官方工作流、单进程 fp32：

| 工作负载 | Jittor 中位 | PyTorch 中位 | Jittor 相对速度 | Jittor p90 | PyTorch p90 | Jittor 吞吐 | PyTorch 吞吐 |
|---|---|---|---|---|---|---|---|
| nlp_example | 55.6 ms/步 | 35.9 ms/步 | 0.65x | 59.3 ms | 39.7 ms | 287.8 样本/秒 | 445.4 样本/秒 |
| cv_example | 213.3 ms/步 | 144.8 ms/步 | 0.68x | 232.9 ms | 357.5 ms | 300.0 样本/秒 | 442.0 样本/秒 |
| pippy bert 推理 | 24.4 ms/batch | 23.9 ms/batch | 0.98x | - | - | 41.0 batch/秒 | 41.9 batch/秒 |

“相对速度”为 PyTorch 中位耗时除以 Jittor 中位耗时；小于 1 表示 Jittor 更慢。

| 工作负载 | Jittor 端到端 | PyTorch 端到端 | Jittor 首个计时点 | PyTorch 首个计时点 |
|---|---|---|---|---|
| nlp_example | 119.3 s | 59.1 s | 10.3 s | 24.8 s |
| cv_example | 51.6 s | 47.4 s | 8.6 s | 6.1 s |
| pippy bert 推理 | 12.3 s | 11.3 s | 0.36 s | 0.16 s |

端到端包含进程导入、数据与模型加载、全部训练/评测轮次。nlp 的差距主要来自评测轮次中 Jittor 张量的 gather、指标累计与转换开销：训练步本身只占约 38 s（687 × 55.6 ms）。

## 首次编译

Jittor 按张量形状特化 JIT 编译。空缓存下的第一次运行既构建 core（约 8 分钟，只发生一次），也为每个新形状编译内核：

| 工作负载 | Jittor 冷缓存端到端 | Jittor 冷缓存首个计时点 | Jittor 热缓存端到端 |
|---|---|---|---|
| nlp_example | 3179.3 s | 370.5 s | 119.3 s |
| cv_example | 273.6 s | 149.5 s | 51.6 s |
| pippy bert 推理 | 95.4 s | 59.5 s（首次前向） | 12.3 s |

nlp 的动态 padding 使几乎每个 batch 的最大序列长度都不同，冷缓存运行的第 0 个 epoch 出现 50 s 以上的编译停顿（p90 55.9 s，最大 215.9 s）；第 1、2 个 epoch 的 p90 已降到约 60 ms，与热运行一致。原生 PyTorch 无此编译阶段。

## 诊断与优化结论

| 诊断 | Jittor | PyTorch |
|---|---|---|
| cv 官方 `num_workers=4` 每步 | 213.3 ms | 144.8 ms |
| cv `num_workers=0` 每步（两侧串行加载） | 208.9 ms | 205.7 ms |
| cv 每步 DataLoader 等待（中位） | 163.4 ms | 10.4 ms |
| nlp 每步 DataLoader 等待（中位） | 2.3 ms | 可忽略 |
| nlp 第 0 个 epoch / 第 1+2 个 epoch p90 | 55.9 s / 60 ms | 40 ms / 40 ms |

- cv 的差距来自数据加载，而不是卷积计算。Jittor 兼容层在 core `2be8a7ca` 中把 `num_workers>0` 退化为训练线程上的串行获取；把两侧都设为 `num_workers=0` 后，每步耗时回到同一水平（208.9 ms 对 205.7 ms）。要缩小官方工作流的差距，需要在兼容层恢复后台预取（纯张量管线）或把图像解码/变换移出训练线程。
- nlp 的稳态差距（约 1.55x）来自逐算子调度与评测轮次开销；两边的 DataLoader 等待都可忽略。冷启动差距则完全由按形状的 JIT 编译造成，缓存后可消除。
- pippy 单 rank 推理在热缓存下与原生 PyTorch 相差约 7%。
- 已确认 Jittor 使用 cuDNN 与 cuBLAS（`get_library_ops("cudnn")`/`("cublas")` 均可用），cuDNN 卷积路径生效。
- 兼容层下必须显式设置 `USE_TORCH_XLA=0`。否则其对未知子模块的按需伪造会让 accelerate 误判为 XLA，`PartialState.local_process_index` 变成 -1，pippy 构建 stage 失败。
- 没有通过运行期开关取得稳态加速。在清掉内核缓存的 pippy 冷运行中，`JT_USE_PARALLEL_OP_COMPILER=16` 相对 `0` 没有可测收益：core 构建之后的总时间为 218.5 s 对 215.3 s，首次前向为 90.6 s 对 88.4 s（core 构建本身约 328–359 s，受节点负载波动）。

### 注意力实现（pippy 单 rank）

| 配置 | Jittor | PyTorch |
|---|---|---|
| 默认（SDPA） | 24.4 ms/batch | 23.9 ms/batch |
| eager | 21.6 ms/batch | 24.4 ms/batch |

单 rank pippy 推理中，兼容层的 SDPA 包装每次前向都会把注意力掩码读回主机，阻止 Jittor 的图重放。把两侧都切到 transformers 的 eager 实现后（注意力数学相同，仅规约顺序不同），Jittor 为 21.6 ms/batch：比自身默认快约 13%，并从比原生默认慢约 2% 变为快约 11%。nlp 训练没有收益（Jittor 58.0 ms/步对默认 55.6 ms/步；原生 36.4 对 35.9），因此训练工作流仍应使用默认 SDPA。表中为 3–4 次运行的中位数，单次运行波动约 ±8%；用 `--eager-attention` 复现。

## 复现

```bash
STATE=$HOME/.local/state/jittor-accelerate
JITTOR_PY=$HOME/envs/jittor-accelerate-2be8a7c/bin/python
TORCH_PY=$HOME/envs/accelerate-oracle-cuda/bin/python
CHECKOUT=$STATE/checkout-bench

# Jittor：先冷缓存运行，再在同一缓存上热运行
python tools/bench_examples.py --backend jittor --example nlp --python "$JITTOR_PY" \
  --checkout "$CHECKOUT" --cache-root "$STATE/jittor-bench" \
  --output "$STATE/bench/runs/nlp-jittor.json" --log "$STATE/bench/logs/nlp-jittor.log"
python tools/bench_examples.py --backend jittor --example cv --python "$JITTOR_PY" \
  --checkout "$CHECKOUT" --cache-root "$STATE/jittor-bench" --time-data \
  --data-dir "$STATE/extras/pets" \
  --output "$STATE/bench/runs/cv-jittor.json" --log "$STATE/bench/logs/cv-jittor.log"

# 原生 PyTorch
python tools/bench_examples.py --backend torch --example nlp --python "$TORCH_PY" \
  --checkout "$CHECKOUT" \
  --output "$STATE/bench/runs/nlp-torch.json" --log "$STATE/bench/logs/nlp-torch.log"

# 单 rank pippy 推理（两侧都加 --hf-home 指向本地 bert-base-uncased 缓存）
python tools/bench_examples.py --backend jittor --example pippy --python "$JITTOR_PY" \
  --checkout "$CHECKOUT" --cache-root "$STATE/jittor-bench" \
  --hf-home "$STATE/assets/pippy/hf-cache" \
  --output "$STATE/bench/runs/pippy-jittor.json" --log "$STATE/bench/logs/pippy-jittor.log"

# 汇总成表格
python tools/bench_report.py --run "$STATE/bench/runs/nlp-jittor.json" \
  --run "$STATE/bench/runs/nlp-torch.json"
```

热运行使用相同的命令和缓存，只更换 `--output`/`--log` 路径；冷运行与热运行的差值即首次编译成本。

每个 JSON 记录包含命令行、环境、脚本摘要、设备放置、fallback 计数、逐步区间、DataLoader 等待和框架版本；原始日志与数组保存在仓库之外。

## CPU 三步任务

测量三步 CPU 训练任务，计时包含初始化及张量实际求值。先完成数值对拍，再固定规模、线程数及硬件测速。

```bash
python tools/benchmark.py --backend jittor --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-jittor.json"
python tools/benchmark.py --backend torch --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-torch.json"
```

报告包含逐轮样本与墙钟中位耗时。设定性能目标前先选择代表工作负载规模。
