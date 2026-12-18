# xray-llm tasks

Workflow rules (hard):
- Every task has a page in `tasks/` BEFORE work starts.
- Always start from a clean git state (`git status` empty).
- Each task gets its own commit(s); task page committed before implementation.
- Checkboxes below are updated when a task completes.

## Backlog

### Tier 1 — static file analysis

- [x] [task-01: vocab — tokenizer x-ray](tasks/task-01-vocab.md) — done 2026-12-17
- [x] [task-02: diff — compare two GGUF files](tasks/task-02-diff.md) — done 2026-12-17
- [x] [task-03: rank — SVD effective rank + spectra](tasks/task-03-rank.md) — done 2026-12-17
- [x] [task-04: head-sim — head similarity matrix](tasks/task-04-head-sim.md) — done 2026-12-17
- [x] [task-05: quant-report — quantization audit](tasks/task-05-quant-report.md) — done 2026-12-17
- [x] [task-06: health — NaN/Inf/outlier health checks](tasks/task-06-health.md) — done 2026-12-17
- [x] [task-07: footprint — memory/KV-cache estimator](tasks/task-07-footprint.md) — done 2026-12-17

_Tier 1 (static file analysis) complete — 7/7._

### Tier 2 — surgery (--execute gated)

- [ ] [task-08: surgery — replace/add tensors](tasks/task-08-surgery.md) — **A (replace) done; B (add) pending**
- [ ] [task-09: merge — slerp/ties model merge](tasks/task-09-merge.md)

### Tier 3 — inference (llama-cpp-python)

- [ ] [task-10: attention — attention heatmaps](tasks/task-10-attention.md)
- [ ] [task-11: ablation — head ablation importance](tasks/task-11-ablation.md)
- [ ] [task-12: logit-lens — layer-by-layer predictions](tasks/task-12-logit-lens.md)
- [ ] [task-13: activations — hidden-state stats](tasks/task-13-activations.md)

### Capstone

- [x] [task-16: report — one-command full-body-scan artifact](tasks/task-16-report.md) — done 2026-12-18

### Tier 4 — other formats / model classes

- [ ] [task-14: safetensors — second file format](tasks/task-14-safetensors.md)
- [ ] [task-15: emb-xray — embedding model analysis](tasks/task-15-emb-xray.md)