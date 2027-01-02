# 任务测速

[English](benchmarks.en.md)

本页在单张 NVIDIA GeForce RTX 4090 上对比 accelerate 1.10.1 三个官方示例在 Jittor Torch 前端与原生 PyTorch CUDA 上的耗时。每一行都标注比较模式；不同模式之间不做头对头结论。文末保留原有的 CPU 三步任务测量。

## 方法与硬件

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
- `inference/pippy/bert.py`：`bert-base-uncased`，序列长度 512，单 rank 推理。示例的测量批大小等于 rank 数（硬编码 2）；单卡下两侧都把它截到 1。

计时规则：每次 `optimizer.step` 前同步 CUDA 并记录时刻，相邻时刻之差为一步；排除前 5 步后给出中位数和 p90。端到端为 `accelerate launch` 子进程墙钟。Jittor 使用独立于仓库的 JIT 缓存，先冷缓存运行、再在同一缓存上热运行。cv 的重复运行会随页缓存变热而变快，因此表内使用同一时间窗内的重复运行中位数。

## 比较模式

- **eager（默认）**：不使用 `torch.compile`。原生 PyTorch 以 eager 执行（transformers 默认 SDPA 注意力核）；Jittor 走兼容层，训练调用不做图重放。
- **compiled**：`torch.compile(backend="inductor")`。原生侧 nlp 用 `mode=default, dynamic=True`（动态 padding 下避免 Dynamo 重编译上限导致的回退），cv 用 `mode=reduce-overhead`（固定形状），pippy 见下文。Jittor 侧用 `mode=reduce-overhead`；兼容层把它映射为 `OptimizedModule` 图重放：无梯度调用重放，带梯度调用按 eager 执行。

## 训练结果（热缓存，单进程，fp32）

| 工作负载 | 模式 | Jittor 中位 | PyTorch 中位 | Jittor 相对速度 | Jittor p90 | PyTorch p90 | Jittor 吞吐 | PyTorch 吞吐 |
|---|---|---|---|---|---|---|---|---|
| nlp_example | eager | 55.6 ms/步 | 35.9 ms/步 | 0.65x | 59.3 ms | 39.7 ms | 287.8 样本/秒 | 445.4 样本/秒 |
| nlp_example | compiled | 54.6 ms/步 | 35.2 ms/步 | 0.64x | 58.6 ms | 39.4 ms | 292.8 样本/秒 | 454.4 样本/秒 |
| cv_example | eager | 187.6 ms/步 | 135.6 ms/步 | 0.72x | 208.4 ms | 324.2 ms | 341.2 样本/秒 | 472.0 样本/秒 |
| cv_example | compiled | 186.4 ms/步 | 138.7 ms/步 | 0.74x | 209.7 ms | 316.6 ms | 343.3 样本/秒 | 461.4 样本/秒 |

“Jittor 相对速度”为 PyTorch 中位耗时除以 Jittor 中位耗时；小于 1 表示 Jittor 更慢。每格为同一模式 1–2 次运行的步级中位数；正式记录见下方“复现”。

| 工作负载 | 模式 | Jittor 端到端 | PyTorch 端到端 | Jittor 首个计时点 | PyTorch 首个计时点 |
|---|---|---|---|---|---|
| nlp_example | eager | 119.3 s | 59.1 s | 10.3 s | 24.8 s |
| nlp_example | compiled | 103.4 s | 163.3 s | 16.6 s | 59.1 s |
| cv_example | eager | 44.1 s | 48.7 s | 5.8 s | 9.7 s |
| cv_example | compiled | 55.7 s | 83.3 s | 6.4 s | 29.1 s |

端到端包含进程导入、数据与模型加载、全部训练/评测轮次；compiled 侧还包含首次 Inductor 编译。所谓“首个计时点”是从进程启动到第一次 `optimizer.step` 的时间。

### 编译参考的核实

- 原生 nlp（`mode=default, dynamic=True`）：Inductor 生成 650 个 Triton 内核、3 个唯一图，Dynamo 捕获 2094 次调用；日志中没有 `recompile_limit`、graph break 或回退信息。若不传 `dynamic=True`，动态 padding 会触发 `config.recompile_limit (8)`，第 9 个形状起回退到 eager，所以参考实现必须开启动态形状。
- 原生 cv（`mode=reduce-overhead`）：418 个 Triton 内核、3 个唯一图、607 次捕获，无回退。
- Jittor（`mode=reduce-overhead`）的重放计数直接说明训练调用没有重放：nlp 为 `captured=33, replayed=39`，cv 为 `captured=6, replayed=36`，这些正是三段评测循环的 forward；687/138 个训练步按 eager 执行。因此 compiled 模式下 Jittor 的训练步耗时与 eager 基本相同（54.6 对 55.6 ms；186.4 对 187.6 ms），而评测阶段被重放，nlp 端到端从 119.3 s 降到 103.4 s。
- 原生 torch.compile 对这两个小模型训练几乎没有收益：nlp 35.2 对 eager 35.9 ms，cv 138.7 对 eager 135.6 ms（略慢）。差距仍在 0.64–0.74x。

## 单 rank pippy 推理

| 模式 | Jittor | PyTorch | Jittor 相对速度 | 说明 |
|---|---|---|---|---|
| eager（默认 SDPA） | 24.6 ms/batch | 23.9 ms/batch | 0.97x | 两侧标题相同、无 `torch.compile` |
| eager 注意力（两侧成对） | 21.6 ms/batch | 24.4 ms/batch | 1.13x | `attn_implementation="eager"` 同时用于两侧；数学等价 |
| compiled（reduce-overhead） | 7.4 ms/batch | 不支持 | - | 原生 `torch.compile` 在该 pipeline 上无法运行 |

- Jittor 的 7.4 ms/batch 来自兼容层图重放：`captured/replayed` 生效，且重放输出与 eager 逐位相同（64 个样本的最大绝对误差 0.0）。它比 Jittor 自身默认快 3.2x，也约为原生 eager 参考（23.9 ms）的 3.2x。
- 原生 `torch.compile` 在 `bert.py` 的 `torch.distributed.pipelining` 阶段失败：`mode=default` 与 `mode=reduce-overhead` 都报 `AttributeError: 'Tensor' object has no attribute 'output'`（编译后的 stage 改变了输出结构）。因此这里不存在同模式的“优化对优化”参照；上表最后一行不是编译对编译的胜利，原生侧唯一能运行的参照是 eager 23.9 ms。
- eager 注意力的成对结果（21.6 对 24.4）与默认模式（24.6 对 23.9）方向相反，说明这一项对注意力实现和运行窗口都敏感；单次运行波动约 ±8%，表中为 3–4 次运行的中位数。

## 数据加载诊断（cv）

| 诊断 | Jittor | PyTorch |
|---|---|---|
| 官方工作流（`num_workers=4`）每步 | 187.6 ms | 135.6 ms |
| 每步 DataLoader 等待（中位） | 约 136–144 ms | 12.5 ms |
| 两侧都 `num_workers=0`（同一时间窗） | 191.3 ms | 200.5 ms |

Jittor 兼容层在 core `2be8a7ca` 中把 `num_workers>0` 退化为训练线程上的串行获取；原生 PyTorch 用 4 个 worker 进程预取。把两侧都设为串行加载后，每步耗时回到同一水平（Jittor 略快 5%）。因此官方工作流的 cv 差距是**数据加载驱动**的，而不是卷积计算；cuDNN 与 cuBLAS 均已被 Jittor 使用。

### 多进程 DataLoader 与 FSDP2 复测（core `48f3e7267264`，已合入 `#19613`/`#19697`/`#19698`/`#19706`/`#19712`/`#19716`）

在单张独占空闲 NVIDIA GeForce RTX 4090 上，对同一共享权重与裁剪计划（`resnet50d`、Oxford-IIIT Pets 3680 张图像、batch 64、3 epoch × 46 步、4 个非持久化 worker、严格 FP32 且关闭 TF32、`JT_CUDA_KERNEL_MATH=strict`、独立热缓存、fallback 计数 0）复测：

| 运行版本 | 均值 | 中位数 | P95 | 吞吐 | 数据等待均值 | Epoch 1/2 重启等待 | 端到端 | 最大 loss 差 |
|---|---|---|---|---|---|---|---|---|
| 原生 PyTorch 2.11.0+cu128（eager，成对复测 `57a8ac6a` 窗口） | 65.63 ms | 55.98 ms | 76.59 ms | 975.1 img/s | 32.21 ms | 415 / 433 ms | 13.27 s | — |
| Jittor `4498ab1fd689`（合入 `#19613` 前基线） | 100.19 ms | 46.84 ms | 69.98 ms | 638.8 img/s | 53.85 ms | 3308 / 3145 ms | 28.97 s | 4.77e-07 |
| Jittor `57a8ac6af41f`（未打补丁，已合入 [PR #19613](https://github.com/Jittor/jittor/pull/19613)） | 66.82 ms | 44.99 ms | 131.36 ms | 957.8 img/s | 22.47 ms | 642 / 653 ms | 16.07 s | 4.77e-07 |
| 原生 PyTorch 2.11.0+cu128（eager，成对复测 `48f3e726` 窗口） | 67.86 ms | 58.84 ms | 88.89 ms | 943.1 img/s | 34.45 ms | 428 / 408 ms | 16.59 s | — |
| Jittor `48f3e7267264`（未打补丁，已合入 `#19613`/`#19697`/`#19698`/`#19706`） | 61.95 ms | 45.09 ms | 106.56 ms | 1033.1 img/s | 16.22 ms | 618 / 674 ms | 14.97 s | 4.77e-07 |

- 已合入的 [Jittor PR #19613](https://github.com/Jittor/jittor/pull/19613) 让纯 CPU Jittor 进程在 CUDA 构建下保持单线程，并为默认 DataLoader worker 复用单线程 CPU forkserver；叠加后续已合入的 `#19697`/`#19698`/`#19706` 算子优化后，未打补丁的 `48f3e7267264` 在成对复测中均值 61.95 ms/步（相对原生 PyTorch eager 67.86 ms 约 1.10×）、中位数 45.09 ms/步（相对 58.84 ms 约 1.30×）、端到端 14.97 s（相对 16.59 s 约 1.11×），最大 loss 差 `4.77e-07`，0 fallback。
- 在同一未打补丁 `57a8ac6af41f` / `48f3e7267264` 固定版本上：
  - 官方 `examples/cv_example.py` 端到端由 54.0 s 降至 24.1 s（热缓存；原生 PyTorch 23.0 s），0 fallback；共享输入 8 步对拍全部通过，3 步原始像素输入梯度最大绝对误差 `2.42e-08`（28,901,376 个元素全部通过，0 fallback），首步 L2 数值对拍最大绝对误差 `1.68e-08`。
  - 官方单卡 `examples/by_feature/fsdp_with_peak_mem_tracking.py`（`bert-base-cased`、GLUE/MRPC、3 epoch、严格 FP32）热缓存端到端 44.97 s（原生 PyTorch 43.90 s），训练前显存 413 MB（与原生完全一致），训练峰值显存 2335 MB（原生 2376–2385 MB），0 fallback；在 `48f3e7267264`（已合入 [PR #19716](https://github.com/Jittor/jittor/pull/19716)）上，双卡 FSDP2（默认 `auto_flush_ops=128`）全流程通过且 0 fallback，训练前显存 206 MB（原生 210 MB），3 epoch 训练峰值显存 2082 / 2082 / 2006 MB（原生 2503 / 2544 / 2550 MB），评测峰值显存 1107 MB（原生 1570 MB），epoch 2 accuracy/F1 为 `0.8333 / 0.8828`（原生 `0.8431 / 0.8904`）。
  - 官方双卡 `examples/fsdp2/nd_parallel.py --dp-shard-size 2`（`SmolLM2-135M`、`bf16`）在 `48f3e7267264`（已合入 [PR #19712](https://github.com/Jittor/jittor/pull/19712)）上未打补丁端到端 60.56 s（原生 PyTorch 双卡参考 216.98 s），0 fallback；导出的 `model.safetensors` 全部 `272/272` 个张量（538,090,408 字节）与原生 PyTorch 双卡参考最大绝对误差 `2.43e-06`。
- 在后续未打补丁固定版本 `b3f8c3ee832d`（已合入 [PR #19736](https://github.com/Jittor/jittor/pull/19736)、[PR #19740](https://github.com/Jittor/jittor/pull/19740) 与 [PR #19741](https://github.com/Jittor/jittor/pull/19741)）上，双卡 RTX 4090 分布式推理验证通过且 0 fallback：
  - 官方双卡 `examples/inference/distributed/distributed_speech_generation.py`（`facebook/mms-tts-eng`，`svjack/pokemon-blip-captions-en-zh` `train[:16]`，`batch_size=4`，`num_workers=2`，严格 FP32 / 关闭 TF32）：热缓存端到端 14.85 s（原生 PyTorch 2.11.0+cu128 参考 14.45 s，0.97×；冷编译 126.05 s），生成全部 16/16 个 WAV 与元数据文件；确定性波形对拍（`(1, 48896)`）平均绝对误差 `1.27e-06`、最大绝对误差 `5.62e-05`、余弦相似度 `1.000000`。
  - 官方双卡 `examples/inference/distributed/distributed_image_generation.py`（`stable-diffusion-v1-5/stable-diffusion-v1-5`，外部 wrapper 将 `nateraw/parti-prompts` 限定为 `train[:4]` 以避开上游数据集中长于 255 字符的 prompt 导致的 Linux `ENAMETOOLONG`，`fp16`，4 步采样）：热缓存端到端 26.77 s（原生 PyTorch 2.11.0+cu128 参考 16.50 s；冷编译 320.81 s），生成全部 4/4 张 512×512 RGB PNG；共享潜变量对拍（开启 `safety_checker`、CPU `torch.manual_seed(1)`）在严格 FP32 下两张图均达到最大 1/255 像素差（`mean_abs <= 8e-06`、`cos = 1.000000`），FP16 下余弦相似度 `>= 0.9989`。

## 首次编译

Jittor 按张量形状特化 JIT 编译。空缓存下的第一次运行既构建 core（约 8 分钟，只发生一次），也为每个新形状编译内核：

| 工作负载 | Jittor 冷缓存端到端 | Jittor 冷缓存首个计时点 | Jittor 热缓存端到端 |
|---|---|---|---|
| nlp_example | 3179.3 s | 370.5 s | 119.3 s |
| cv_example | 273.6 s | 149.5 s | 44.1 s |
| pippy bert 推理 | 95.4 s | 59.5 s（首次前向） | 12.3 s |

nlp 的动态 padding 使几乎每个 batch 的最大序列长度都不同，冷缓存运行的第 0 个 epoch 出现 50 s 以上的编译停顿（p90 55.9 s，最大 215.9 s）；第 1、2 个 epoch 的 p90 已降到约 60 ms。冷缓存数据来自 eager/默认模式的运行。原生 PyTorch 无此编译阶段，但 compiled 模式有自己的首次编译（见上表端到端）。

## 结论

- **默认（eager）模式**：Jittor 在 nlp 和 cv 上分别为 0.65x、0.72x，pippy 为 0.97x（基本持平）。没有任何一行显示 Jittor 在训练上更快。
- **compiled 模式**：原生 Inductor 对这些小模型训练没有实质加速（nlp 35.2 对 35.9 ms；cv 138.7 对 135.6 ms）。Jittor 的模型级编译无法重放带梯度的调用，训练步仍是 eager；它重放评测调用，使 nlp 端到端降到 103.4 s。相对速度仍为 0.64x / 0.74x。
- **pippy 推理**：Jittor 显式重放把它从 24.6 ms/batch 降到 7.4 ms/batch（3.2x），输出与 eager 逐位相同；原生 `torch.compile` 无法运行该示例，所以这不是同模式对比，也不能据此声称“编译对编译”的胜利。
- cv 的官方工作流差距由串行 DataLoader 驱动；两侧同为串行加载时基本持平。要缩小官方差距，需要在兼容层恢复后台预取，或把图像解码/变换移出训练线程。
- 兼容层下必须显式设置 `USE_TORCH_XLA=0`，否则 accelerate 会误判为 XLA，pippy 的 `local_process_index` 变为 -1。
- `JT_USE_PARALLEL_OP_COMPILER=16` 相对 0 没有可测收益（清掉内核缓存的 pippy 冷运行：core 构建之后 218.5 s 对 215.3 s，首次前向 90.6 s 对 88.4 s）。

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

# 原生 PyTorch：eager 与 compiled
python tools/bench_examples.py --backend torch --example nlp --python "$TORCH_PY" \
  --checkout "$CHECKOUT" \
  --output "$STATE/bench/runs/nlp-torch.json" --log "$STATE/bench/logs/nlp-torch.log"
python tools/bench_examples.py --backend torch --example nlp --python "$TORCH_PY" \
  --checkout "$CHECKOUT" --dynamo default --dynamo-dynamic \
  --output "$STATE/bench/runs/nlp-torch-compiled.json" \
  --log "$STATE/bench/logs/nlp-torch-compiled.log"

# 单 rank pippy 推理（compiled 行加 --dynamo reduce-overhead）
python tools/bench_examples.py --backend jittor --example pippy --python "$JITTOR_PY" \
  --checkout "$CHECKOUT" --cache-root "$STATE/jittor-bench" \
  --hf-home "$STATE/assets/pippy/hf-cache" --dynamo reduce-overhead \
  --output "$STATE/bench/runs/pippy-jittor.json" --log "$STATE/bench/logs/pippy-jittor.log"

# 汇总成表格
python tools/bench_report.py --run "$STATE/bench/runs/nlp-jittor.json" \
  --run "$STATE/bench/runs/nlp-torch.json"
```

热运行使用相同的命令和缓存，只更换 `--output`/`--log` 路径。每个 JSON 记录包含命令行、环境、模式、脚本摘要、设备放置、fallback 计数、逐步区间、DataLoader 等待、注意力实现、编译调用、Dynamo/Inductor 计数和 Jittor 重放计数；原始日志与数组保存在仓库之外。

## NLP 训练诊断

`tools/bench_nlp.py` 使用真实 MRPC 数据的小规模确定性子集，执行固定版本官方 NLP
训练函数。它从各个 token 长度分层抽取一个 batch，在多个短 epoch 中重复这些 batch；
默认三个 batch、六个 epoch。首个 epoch 预热各形状。每个 epoch 额外运行一个验证
batch，不计入训练计时。这些运行只衡量短程 step，不代表完整训练收敛或全数据集准确率。
保持原生 Torch 与 Jittor 环境独立，使用同一 CUDA 设备，测量前准备好模型和数据缓存。

```bash
# 分别在配置好的独立环境中执行；输出目录不能已存在。
python tools/bench_nlp.py --checkout "$CHECKOUT" --backend torch --output "$STATE/nlp-torch"
python tools/bench_nlp.py --checkout "$CHECKOUT" --backend jittor --output "$STATE/nlp-jittor"
```

长时间连续训练可加 `--cycles 100 --epochs 2 --warmup-steps 30`：每个 epoch 将
所选的三个 batch 循环 100 次，共 600 步，前 30 步排除在统计外。它仍是重复真实
batch 的性能实验，不是完整 MRPC 训练。`--warmup-steps` 覆盖 `--warmup-epochs`；
未指定时按整个 epoch 排除预热。`--window-steps 30` 控制窗口统计，JSON 保留各窗口
中位数、P95、吞吐和首尾 loss，以及逐步时间和 loss。非有限 loss 会使运行失败。
安装 `nvidia-ml-py` 后运行；每个窗口在计时区间外采样 NVML 的本进程显存，便于检查
长训练的显存漂移。这些离散采样不是峰值显存。4090、5090 等设备分别记录与比较，
不能把不同卡的两侧耗时合成框架速度比。
优先用 GPU UUID 设置 `CUDA_VISIBLE_DEVICES`，并用
`--expected-device 'NVIDIA GeForce RTX 5090'` 等参数核对实际名称：CUDA 默认编号
不一定与 `nvidia-smi` 的编号一致。结果记录实际加载的 CUDA 库路径。

Linux 上同时采样当前 CPU 频率和 GPU SM 时钟，并记录 CPU affinity 与实际
utilization clamp。相同 affinity 不保证相同 CPU 频率；比较前先核对这些字段。
支持 `uclampset` 的主机可给**两侧**启动命令都加 `uclampset -m 1024 -M 1024`，
再检查采样频率是否稳定。这只约束该进程，不是固定硬件时钟的保证。
时钟和显存采样都在 step 计时之外；频率未知或两侧状态明显不同时，保留时间数据，
但不能把差异直接归因于框架。

计时器在 step 边界同步，包括数据传输、前向、反向、调度器、优化器更新与梯度清理。
相比相邻 optimizer 调用之间的间隔，这种计时排除了 epoch 之间的验证开销。先运行
一次填充 JIT 缓存，再复跑获得热缓存结果。若分配器或算子选择仍未稳定，用
`--warmup-epochs` 增加预热轮数。`--phases` 在前向、反向、更新阶段分别
同步用于归因，其结果须与普通吞吐量分开报告。`--profile-step 9` 保存 Python 调用
profile，以及 Jittor 的原生算子和设备 trace。`--metric /path/to/glue.py` 可使用
本地缓存的官方指标脚本。

数值验证时，Torch 使用 `--parity --epochs 1`，Jittor 使用相同参数并增加
`--initial-state "$STATE/reference/initial.safetensors"`。该检查在两侧关闭 dropout，
逐步保存每个参数的梯度及更新后参数，以及 loss、设备和 fallback 信息。整数 token
输入没有输入梯度。快照较大，其 I/O 明确不作为性能证据。

```bash
python tools/compare_nlp.py --reference "$STATE/reference" \
  --candidate "$STATE/candidate" --output "$STATE/nlp-parity.json"
```

对比会拒绝缺失张量、形状或 dtype 不匹配、非有限值及超出容差的结果。原始 profile、
快照和运行记录放在仓库外，实测结论记录到任务 issue/PR。

## CPU 三步任务

测量三步 CPU 训练任务，计时包含初始化及张量实际求值。先完成数值对拍，再固定规模、线程数及硬件测速。

```bash
python tools/benchmark.py --backend jittor --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-jittor.json"
python tools/benchmark.py --backend torch --batch 64 --width 128 --warmup 2 --iterations 5 --output "$STATE/benchmark-torch.json"
```

报告包含逐轮样本与墙钟中位耗时。设定性能目标前先选择代表工作负载规模。
