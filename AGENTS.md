# Repository rules

- Fetch and integrate main before editing; preserve existing work.
- Keep maintained Chinese and English pages paired.
- This repository owns integration tests and examples. Generic computation belongs in Jittor; Torch API semantics belong in jittor-compat.
- Preserve official source bytes and licenses; verify upstream/lock.json before execution.
- Generate support and validation pages with `python tools/support_matrix.py --update`. Maintain evidence in support/results.json; keep raw logs and arrays outside Git. Do not create dated reports.
- Run `python -m pytest -q` and `python tools/support_matrix.py` after changes. Record each physical device separately.
- Use independent native PyTorch and Jittor interpreters, explicit CPU selection, and separate compilation caches. Serialize first JIT compilation.
- Stage task files explicitly and commit with a concise English message.
