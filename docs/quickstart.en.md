# Install and run

This working branch uses a local integration commit. Install the local wheel delivery described below; its source archive, Git bundle and manifest preserve the full source identity.

[中文](quickstart.md)

Use separate Jittor and native PyTorch environments. Jittor needs a C++ compiler and complete Python development headers.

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

The runner checks that the installed candidate comes from this clean source commit.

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

The included task uses CPU and fixed float32 weights/inputs. Raw observations, caches and reports live under `$STATE`; use a new output filename for each run. GPU tasks require their platform SDK and separate validation.

[Official examples](upstream-guide.en.md) · [Testing](testing.en.md)

## Local wheel delivery

An unpublished framework integration commit can be delivered as source and wheels. For that delivery, use its `install.py` to install the supplied core/compat and integration wheels into an independent environment with the pinned upstream dependencies, then source its `activate.sh`. The installer verifies artifact hashes and avoids resolving unpublished GitHub archive URLs. Treat the full commit in this repository's compatibility configuration and the Git-derived runtime locks as the source identity. Accelerate retains its official package; this repository supplies validation tools rather than a runtime adapter.
