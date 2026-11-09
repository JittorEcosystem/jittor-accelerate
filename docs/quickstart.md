# 安装与运行

当前工作分支固定到本地集成提交。请先使用文末的本地 wheel 交付步骤；随附源码归档、Git 增量 bundle 和清单保留完整源码身份。

[English](quickstart.en.md)

分别准备 Jittor 与原生 PyTorch 环境。Jittor 需要 C++ 编译器和完整的 Python 开发头文件。

```bash
export STATE="${XDG_STATE_HOME:-$HOME/.local/state}/jittor-accelerate"
python3.11 -m venv "$STATE/candidate"
source "$STATE/candidate/bin/activate"
python -m pip install -r requirements.txt
export JITTOR_SOURCE_ROOT="$STATE/jittor-source"
git clone https://github.com/Jittor/jittor.git "$JITTOR_SOURCE_ROOT"
git -C "$JITTOR_SOURCE_ROOT" checkout 367faf24d1021b0192625b6d04f6de22ad89b409
python -m pip install "$JITTOR_SOURCE_ROOT" "$JITTOR_SOURCE_ROOT/compat"
export JITTOR_HOME="$STATE/cache/candidate"
export JT_BACKEND=cpu JT_USE_CUDA=0 use_cuda=0 CUDA_VISIBLE_DEVICES=""
export JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0 JT_BUILD_USE_MKL=0 JT_BUILD_USE_CUTT=0
export JT_BUILD_NVCC_PATH="" nvcc_path="" DISABLE_MULTIPROCESSING=1 JT_USE_PARALLEL_OP_COMPILER=0
export JITTOR_TORCH_SHIM=1
python -m jittor.compat.shim.deploy --target "$STATE/shim"
python -m jittor.compat.shim.deploy --check --target "$STATE/shim"
export PYTHONPATH="$STATE/shim"
python examples/offline_training.py --backend jittor --output "$STATE/candidate.json"
```

运行器校验候选框架来自这一干净源码提交。

```bash
unset PYTHONPATH JITTOR_TORCH_SHIM JITTOR_SOURCE_ROOT
export JITTOR_HOME="$STATE/cache/oracle"
python3.11 -m venv "$STATE/oracle"
source "$STATE/oracle/bin/activate"
python -m pip install -r requirements.txt
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python examples/offline_training.py --backend torch --output "$STATE/oracle.json"
python tools/compare.py --candidate "$STATE/candidate.json" --oracle "$STATE/oracle.json" --output "$STATE/comparison.json"
```

内置任务使用 CPU 及固定 float32 权重/输入。原始观测、缓存与报告放在 `$STATE`，每次运行使用新的输出文件。GPU 任务需要相应平台 SDK 和独立验收。

[官方示例](upstream-guide.md) · [测试](testing.md)

## 本地 wheel 交付

尚未发布的框架集成提交可以通过源码与 wheel 交付。使用此类交付时，应先准备固定上游依赖的独立环境，再运行交付目录的 `install.py` 安装随附 core/compat 与集成 wheel，并加载其 `activate.sh`。安装器校验产物哈希，避免解析尚未发布的 GitHub 源码 URL。源码身份以本仓兼容性配置中的完整提交及 Git 派生的运行时锁为准。Accelerate 继续使用官方安装包，本仓提供验收工具，不增加运行时 adapter。
