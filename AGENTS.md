# Repository rules

- Fetch and integrate main before editing; preserve existing work.
- Keep maintained Chinese and English pages paired.
- This repository owns integration tests and examples. Generic computation belongs in Jittor; Torch API semantics belong in jittor-compat.
- Preserve official source bytes and licenses; verify upstream/lock.json before execution.
- Generate support and validation pages with `python tools/support_matrix.py --update`. Maintain evidence in support/results.json; keep raw logs and arrays outside Git. Do not create dated reports.
- Run `python -m pytest -q` and `python tools/support_matrix.py` after changes. Record each physical device separately.
- Use independent native PyTorch and Jittor interpreters, explicit CPU selection, and separate compilation caches. Serialize first JIT compilation.
- Stage task files explicitly and commit with a concise English message.

- Follow the vLLM support/validation template: one unit-test row first, then semantic official example tasks (real directories or representative files for flat layouts). Never manufacture a directory from a script filename or add a row per model/device variant. Keep all discovered scripts assigned exactly once.
- Keep bilingual semantic task names only in `support/tasks.json`. Each row has three accelerator links to its stable validation section. Show representative selections and results there; keep acceptance rules in testing docs.
- Local integration examples retain their own validation anchors and evidence, outside the official-example support table. Preserve actual selected test nodes, failed assertions and source identities when regrouping. Never promote an official directory from a local example result.
- Run generated-page checks and template host regressions after changes; preserve upstream source snapshots and licenses in release archives.

- Implementation priority: keep unit tests first; `support/tasks.json` key order is the sole manual order for the remaining tasks in both support and validation pages. Review priorities by common workflows, mainstream extensions, distributed scaling, then specialist performance/integrations. Explicitly place each new task; never sort alphabetically or by validation status. Keep states, evidence, grouping and anchors unchanged when reordering.

- Display and evidence devices are separate: support pages show CUDA, ROCm and Ascend; validation records, scopes and runners retain CPU. CPU is an internal regression/numerical reference path, not a per-example prerequisite for accelerator acceptance. Compare directly with independent native PyTorch on the same accelerator, preserving numerical, gradient, device-placement and zero-fallback criteria.

- Validation pages show a CPU row only when that task has a recorded CPU selection, state or run. Omit empty CPU placeholders; preserve recorded CPU tests and comparisons.

- Collection folders such as `examples/by_feature` are not tasks. Review each semantic feature; flat scripts use a real representative file, with same-task model/launcher variants grouped in `tools/task_groups.py`. Reject new unclassified source entries.

## Git identity and integration

- Before each task, fetch origin/main and integrate it in a clean task worktree; preserve existing changes. Recheck main before merging.
- New commits use user.name=changgaoqin and user.email=120615472+changgaoqin@users.noreply.github.com. Preserve existing authors and commit identities.
- Use codex/ task branches. After the applicable tests and required checks pass, merge into main through a PR and push as changgaoqin; follow branch protections and do not force-push. The user has authorized this normal integration flow.
- Do not push any branch or tag to Jittor/jittor. Keep unpublished core work local unless the user explicitly authorizes a separate publication target.
