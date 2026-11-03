# Maintenance

[中文](development.md)

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python tools/support_matrix.py
python tools/upstream_inventory.py --checkout "$UPSTREAM_SOURCE"
```

When updating upstream, regenerate file/runtime hashes and discover executable examples from the clean pinned checkout. Preserve licenses, review task grouping and rerun affected official nodes in both environments. Record raw artifacts outside the repository, then update `support/results.json` with source identities, selected nodes, readable results and artifact hashes. Generate bilingual pages with `python tools/support_matrix.py --update`.

CI checks source integrity, evidence rejection rules and document consistency. First JIT compilation is serial; each execution uses a separate cache. Keep generated pages managed by the generator and maintain Chinese/English together.

```bash
python tools/record_results.py --candidate-tests "$STATE/official-jittor.json" --oracle-tests "$STATE/official-torch.json" --candidate-example "$STATE/candidate.json" --oracle-example "$STATE/oracle.json"
python tools/support_matrix.py --update
```

Support rows follow actual official task directories. Maintain semantic bilingual names in `support/tasks.json`; model and script variants stay in the same directory row. The local training comparison keeps its [validation record](validation.en.md#offline-training).

Task order follows implementation priority: unit tests first, then the key order in `support/tasks.json` for both support and validation pages. Explicitly place new tasks by common workflows, mainstream extensions, distributed scaling, then specialist performance or integrations; do not alphabetize or sort by verification status.

The support table shows NVIDIA / CUDA, AMD / ROCm and Ascend. CPU remains available for internal regressions and numerical comparisons, with existing CPU evidence retained in validation records; CPU acceptance is not a prerequisite for each example. Validate CUDA directly against independent native PyTorch on the same device, and follow the same rule for ROCm and Ascend. Forward outputs, relevant parameter and input gradients, tolerances, actual device placement and zero fallback remain required.
