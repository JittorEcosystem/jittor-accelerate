# 测试与验收

[English](testing.en.md)

在两个环境中分别执行官方原始测试：

```bash
python tools/run_upstream_tests.py --backend jittor --output "$STATE/official-jittor.json"
python tools/run_upstream_tests.py --backend torch --output "$STATE/official-torch.json"
```

`--node` 可重复指定锁定的官方节点。默认节点如下。运行保留官方配置和 conftest，并校验安装包执行模块与上游提交的哈希。

两端的官方测试及 `examples/offline_training.py` 均可指定 `--device cpu`（默认）或 `--device cuda`。使用同一主机上的独立解释器；CUDA 要求同一 GPU UUID 且关闭 TF32。官方测试保留自身的设备选择及跳过规则，CUDA 环境不会把仅限 CPU 的断言移至 GPU。每个设备分别用 `tools/record_results.py --candidate-tests ... --oracle-tests ... --candidate-example ... --oracle-example ...` 导入对拍记录。官方单测只使用当前 Jittor 提交的结果。历史单测单独归档。

官方示例在固定提交的干净 checkout 中独立执行；记录包含固定来源、完整命令、日志摘要、实际设备放置与服务端 fallback 计数：

```bash
python tools/run_example.py --backend jittor --device cpu --task examples/nlp_example.py \
  --checkout "$UPSTREAM" --cache-root "$STATE/jittor-cpu" \
  --output "$STATE/runs/nlp-jittor.json" --log "$STATE/logs/nlp-jittor.log"
python tools/record_example.py --run "$STATE/runs/nlp-jittor.json"
```

同一配置的独立原生 PyTorch 执行用 `--backend torch` 记录；`tools/compare_examples.py` 对比日志中的 epoch 指标，`tools/record_example.py --comparison` 写入对拍结果。未执行的示例保持未验证，失败记录同时保存错误与日志摘要。

官方示例按任务和设备分别选择 `support/results.json` 中的 Jittor 执行记录。优先使用 `upstream/lock.json` 的 `core_commit`。若该提交尚无记录，按 `previous_core_commits` 从新到旧查找，使用首个有记录的提交。只统计该提交的结果。代表配置通过则显示“已验证”，有记录但没有通过则显示“阻塞”，没有记录才显示“未验证”。当前提交一旦有执行记录，就会取代历史状态，旧的通过记录无法掩盖新的失败。

验证页列出实测提交，并标明当前提交是否待复验。每条记录的 `framework_source_commit` 如有填写，必须与 `core_commit` 一致。历史记录及补丁保留原始来源。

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

CUDA 协议对拍的同步配置必须在两端一致，`run_integration_tests.py` 记录 `CUDA_LAUNCH_BLOCKING`，导入器按运行时、设备和同步配置区分执行。失败保留为 finding；同步配置下通过的记录不授予异步配置支持。

## 托管 CI 与本地运行时交付

push/PR 的集成契约工作流属于 host 检查。定时/手动 CPU 运行时工作流在步骤中定义临时目录，避免在不支持 runner 上下文的 job env 位置引用它。数值执行要求能下载 `upstream/lock.json` 指定的核心提交；该集成提交尚未公开期间，应使用匹配的本地 wheel 交付复现。Host 成功不表示 GitHub 已完成定时运行时安装或 CPU/CUDA 验收。

[旧框架证据归档](../support/prior-framework-evidence.json)保留上游 main 新增的昇腾记录、原始核心版本与原始结果文件哈希；这些记录需要在当前 pin 上重新执行后，才能授予当前设备验收。

## NLP 训练步测速

`tools/bench_nlp.py` 默认 `--execution official-eager`，执行固定版本官方 NLP
训练函数。`--execution step-eager` 和 `--execution compiled-step` 使用
`tools/nlp_step_loop.py` 的等价训练步：保持 BERT、真实 MRPC batch、AdamW 与
学习率计划，编译模式将前向、反向、更新和清梯度放进一个步函数，按输入签名复用。
这些模式必须分别报告，不能把编译结果称为未修改官方 eager 的性能。

使用 `--cycles` 增加每个 epoch 内的步数，`--warmup-steps` 排除预热，
`--window-steps` 输出连续窗口。稳定用时包含数据准备、设备传输、训练步、学习率
更新和最终同步；首次编译保留在原始记录中。`--parity --initial-state PATH`
关闭普通及注意力 dropout，并保存全部梯度、参数和输入指纹用于数值对拍；
性能测试不启用 `--parity`。编译模式的观测与文件写入均在被捕获函数外。
数值模式额外保存更新前的 `logits-N.safetensors`，其中包含分类 logits 和实际 labels；
默认 logits 与梯度一起从训练步返回独立副本，避免观测到优化器更新后的重新计算值。
可从这些数据独立重建交叉熵、比较预测概率与类别；正常测速不创建这些副本。
在 `step-eager` 或 `compiled-step` 数值验证中，可用 `--parity-shared-snapshots`
在更新前将全部梯度复制到同一组
预分配缓冲区，并在下一步之前立即保存 CPU 副本；不同输入形状共享这些缓冲区，
避免每个捕获图保留整套梯度副本。观测直接读取持久缓冲区，训练函数不再返回整套
梯度以免重放层再次复制；缓冲区会在下一步覆盖，不能跨步持有其视图。
该选项不改变训练精度、计算、更新或逐元素容差，也不用于吞吐量测量。
`compare_nlp.compare_files` 同时记录全部元素的参考范数、误差范数和相对 L2，
但这些观测不改变原有逐元素通过判据。若要接受有边界的 FP32 差异，应另行记录
相同状态下的独立高精度核查、多步输出/更新及验证集指标，并保留原严格检查的失败。
仅 `--phases` 在取完数据后增加阶段同步；正常计时只在整步边界同步，保留步内重叠。
学习率观测位于计时结束后，记录调度器更新后的值，避免为观测增加 GPU clone。

NLP 可用 `--num-workers` 指定 CPU 数据 worker 数（默认 0）。两侧同时测试相同
worker 配置，记录各自最快的有效参考；预取、IPC、传输和每轮 worker 启动均保留
在对应计时范围，不能只用数据等待变短推断整步加速。开启 `--profile-step` 的记录
不纳入单卡或双卡稳定时延与吞吐，但原始逐步记录保留。
等价 step 模式在每轮评估后同步设备并对齐各 rank；评估时间与等待其它 rank 的
时间单独记录，也计入进程总用时。训练步从该边界之后计时。
`drop_last=True` 会丢弃不足一个全局 batch 的尾部；每 rank 的 epoch 步数按
实际分片取整，奇数个 batch 的两卡短跑不能按向上取整推算。等价 step 模式可用
`--ddp-bucket-cap-mb` 比较通信桶，记录该配置，并在原生 Torch 上验证相同配置；
该选项不修改固定官方源码。

每个窗口在计时区间外采样进程显存、分配器占用与保留量、GPU 温度、功耗及频率；
Jittor 还记录内存池统计和存活变量／算子数。比较相同形状和相同统计量的前后窗口，
区分内存持续增长、缓存保留与硬件频率变化。进程显存包括运行时和设备图开销，
不能用一端的进程显存与另一端的张量分配量直接比较。

原生 Torch 编译参考可以加 `--tensor-learning-rate`，让学习率计划更新 CUDA 标量，
避免 Python 浮点学习率每步变化导致重复编译；该设置单独写入结果。CUDA 12.8
对照中须同时设置 `TRITON_PTXAS_PATH` 和 `TRITON_PTXAS_BLACKWELL_PATH`，并检查
Triton 实际选择的汇编器，不能仅凭 `torch.version.cuda` 判断编译工具版本。

## CV 与两卡训练步测速

### 扩展模型架构

`bench_nlp.py --model CHECKPOINT` 同时替换序列分类模型和官方数据加载器中的
分词器；`--model-revision SHA` 固定 Hub 提交，也可以传入已固定的本地模型目录。
解码器分类器没有 padding token 时复用 EOS，不新增词表项；训练模型关闭不使用的
KV cache。两端必须使用同一 checkpoint、分词器、真实输入和初始分类头，不能仅设置
相同随机种子就认为权重相同。结果记录模型、分词器输入字段和共享初值摘要。
数值对拍导出 `initial.safetensors` 时也会记录该文件的 SHA-256，便于与通过
`--initial-state` 加载这份权重的运行核对。

`bench_cv.py --model TIMM_MODEL` 与 `cv_parity.py --model TIMM_MODEL` 使用相同
模型入口，保持 224×224 输入、冻结主干、训练 `get_classifier()` 的参数及训练态
buffer 更新。`--initial-state` 提供完整状态时不再额外下载预训练权重；状态严格加载，
归一化仍使用该模型的 mean/std。不同模型的 buffer 与分类头名称不要求和 ResNet 相同。
特征编译封装保留原方法的位置参数和关键字参数，包括 ViT 的 `attn_mask`；训练和评估
分别缓存，不把分类头放进无梯度区域。

Swin 的窗口注意力在 timm 中默认使用普通矩阵运算。可在两端同时设置公开配置
`TIMM_FUSED_ATTN=2`，测试该库标为实验性的 SDPA 路径；先重新对拍数值，再比较速度。
记录同时保存环境配置和各注意力模块实际的 `fused_attn` 值。不同配置分别报告，原生
参考取已测试配置中最快的有效模式，不能仅为候选开启该路径后与较慢的原生配置比较。

SDPA 开启不等于实际使用 FlashAttention。`bench_cv.py` 和 `cv_parity.py` 的
`--mixed-precision bf16` 显式启用 BF16 autocast，参数仍保留 FP32；这些结果必须与
默认 FP32 分开报告。FlashAttention 对拍使用 `cv_parity.py --mixed-precision bf16
--attention-reference flash`：原生 Torch 只允许 Flash 后端；Jittor 必须配置官方源码
`JITTOR_FLASH_ATTN_JITTOR_SRC`，要求真实 Flash 命中且不允许 FP32 隐式降精度或
其它注意力路径。首次源码编译串行执行，并保存源码提交、CUDA 编译器和实际设备信息。
正式测速还须核实两端实际执行的 CUDA 内核，不能把开关值或导入成功当作执行证据。

数值探针关闭普通 dropout、T5 等模型直接使用的概率值和 timm DropPath，原生参考选择
math SDPA；正常测速保留模型的训练配置与默认注意力后端。先在实际设备比较 loss、全部相关梯度、更新参数与 buffer，再记录
预热后的性能；不支持、编译拒绝与数值失败分别保留，不以其它模型的通过结果替代。
模型变体属于本地适配测速，不改变锁定的官方示例，也不扩大官方支持表的验收范围。

大模型可用 `--batch-size` 显式选择每个进程的 batch：NLP 默认 16，CV 默认 64。
两端及对应数值探针必须使用同一值；CV 的共享图片快照第二维须与此值一致。
结果同时记录本地和全局 batch，改变 batch 后须按实际 epoch 步数设置预热与窗口，
不能跨 batch 直接比较步时。NLP 保持全部参数训练，CV 保持官方示例的冻结主干协议。
固定版本的 NLP 官方脚本将每卡 batch 限制为 16，更大的请求会进入梯度累积逻辑。
每卡 batch 超过 16 时，请选择 `step-eager` 或 `compiled-step`，确保每个计时步对应一次优化器更新。
`bench_cv.py --save-evaluation` 可在评估阶段保存每个 epoch 的完整 logits 和 labels，
同时保存训练参数和 buffer 的状态，便于用同一状态交叉评估。`--audit-training` 是诊断模式，
逐步核对实际输入摘要、更新前后的 LR/betas；不要将审计运行当作正式吞吐量结果。
这些记录用于检查参数的 FP32 舍入差异是否影响任务输出。各 rank 在写完评估快照后同步，
再开始下一轮训练。快照写入、评估和等待时间单独记录。严格梯度和
参数预算的失败仍须原样保留，任务输出接近不能自动将其改为通过。

`tools/bench_cv.py` 使用固定官方示例的 PetsDataset、真实 JPEG、切分、224×224
变换、预训练 ResNet50d、冻结主干、分类头训练以及 Adam / OneCycleLR。
这是等价训练循环，不是未修改官方脚本的用时。`--execution eager` 保留普通调用；
`compiled-features` 只编译冻结的 `forward_features`，分类头和训练更新仍正常运行，
训练态 BatchNorm 的 running stats 与计数器继续更新。

两端显式设置 `cudnn.benchmark=False`，使卷积算法选择保持可复现。数值对拍和测速
默认使用 FP32 并关闭 TF32。

`compiled-step` 将前向、反向、Adam 更新和梯度清理放入整步编译函数，取数、传输和
原有 OneCycleLR 调度仍位于外部并计入步时。两端均可选择该模式；原生 Torch 使用
稳定的 CUDA 标量 LR/betas 保存每次调度值，避免随调度重编译，模型和梯度仍是 FP32。
数值探针从步函数返回更新前的梯度副本，同时核对更新后参数与所有 buffer。
性能报告保留原生 eager、特征编译与整步编译的有效结果，以较快者为参考。
整步模式不支持 `--phases`，阶段同步只用于其它模式的诊断。

`--cycles` 在每个 epoch 内重复完整的打乱遍历，每次重新解码和变换图片。
`--warmup-steps` 排除预热，原始记录仍包含首次编译。计时包含迭代器创建、取数、
传输、训练、优化器、调度器与同步，评估单独记录。两端使用相同 worker 数和每
rank CPU 预算；调整 `--num-workers` 时同时调整参考和候选。rank 的 `wall_seconds`
覆盖训练与评估循环，launcher 的同名字段覆盖整个子进程生命周期。
用 `--persistent-workers` 在两端复用训练 worker，评估仍使用独立迭代器。
训练轮切换仍计入原始用时；报告是否开启复用，避免把重启 worker 的停顿当作 GPU 开销。

跨框架公平性审计使用 `--shared-input-pipeline --initial-state PATH`。共享的
PIL / NumPy 通路按 pass 和样本索引确定裁剪，使用对数均匀宽高比、同样的插值、
像素缩放和抽样顺序；每次仍重新解码 JPEG。结果记录输入计划、实现及初值哈希。
框架默认 transforms 使用各自实现，即便参数同名也不能据此认定像素或分布一致。
同时比较两端 `compiled-features`，并保留原生 Torch eager 的有效结果，明确区分
同模式对照与较快配置对照。预热后的 step 用时、包含观测的整轮训练用时、冷编译
及评估分别报告；小幅差异需要交替复跑，不能从单次运行推导普遍胜负。
这里的 step 指每步边界同步后的时延；它不等同于取消逐步同步后的流水吞吐。
排除冷编译的数字也不能代表新机器首次运行或未修改官方脚本的完整总用时。

`tools/cv_parity.py` 接收外部共享 safetensors 权重、真实裁剪 images / labels 数组，
每一步将更新前的 logits 和标签保存到 `logits-N.safetensors`，同时保存全部分类头
梯度、更新后的参数和 BatchNorm buffer，并验证冻结权重未变化。
两卡每 rank 选择不同图片 batch，和独立 Torch 的同一 rank 对拍。
`tools/compare_cv.py` 对 logits 等浮点输出使用通用 FP32 L2 预算
`atol=1e-5, rtol=1e-4`。标签和整数计数必须精确一致。预测快照缺失或为空时，
对拍失败。可以另跑严格预算并保留其失败。数值快照与性能测试分别执行。
原生 Torch 的 `--fp64-reference` 仅用于诊断近零梯度的舍入和优化器放大效应，
不参与 FP32 性能比较；比较工具会拒绝混合 dtype 的轨迹。

`tools/bench_distributed.py` 启动一或两个真实 CUDA rank，设置独立编译缓存、CPU
亲和性、rank 来源与外部超时。`--example nlp` / `cv` 运行对应测速工具，
`cv-parity` 保存数值轨迹。MPI-free NCCL 的 include / library 路径由环境显式提供。

```bash
python tools/bench_distributed.py --backend jittor --example cv --python "$CANDIDATE_PYTHON" \
  --gpus "$GPU_UUIDS" --cpus "$RANK_CPU_AFFINITIES" --cache-roots "$RANK_CACHES" \
  --output "$STATE/cv-two-ranks" -- --checkout "$UPSTREAM_CHECKOUT" \
  --data-dir "$PETS_IMAGES" --execution compiled-features --cycles 32 \
  --warmup-steps 736 --num-workers 8
```

每卡 batch 默认为 NLP 16、CV 64，两卡 global batch 分别为 32、128。聚合 step 取
两 rank 相同步编号的最大值，同时报告最慢 rank 的均值。总吞吐等于 global batch
除以聚合 step 用时；弱扩展效率等于两卡吞吐除以单卡吞吐的两倍。单卡参考保持
相同精度、执行模式和每 rank CPU 预算。记录物理卡型、互连、编译成本、末段和
显存；异构组合、不同精度或统计量不能混为同一比较。

NLP `--ddp-diagnostics` 记录实际同步调用、张量数量、原生分组参数与遗留调用位置，
用于排查通路；诊断与最终性能验收分别执行。JSON、原始日志和数组保留在仓库外，
执行结论和未解决事项记在 GitHub issue / PR。
