# task-10: attention — attention heatmaps

**Status**: planned
**Depends on**: task-13 machinery (inference plumbing)
**Effort**: L

## Goal

Run a prompt through the model and extract per-layer/per-head attention
patterns; classify heads (induction, previous-token, etc.).

## Scope

- Add optional dep `llama-cpp-python` (extras group, not core).
- `xray attention FILE --prompt "..." [--layer N | --all] --out png`:
  attention heatmaps per head for chosen layer(s).
- Head classification heuristics: previous-token score, induction score
  (two-token copy behavior).
- Needs access to attention tensors (llama.cpp exposes via logits hook /
  eval callbacks — verify feasibility during implementation; fallback:
  manual forward via extracted weights is NOT in scope).

## Acceptance

- Heatmaps render for Qwen3-0.6B on a sample prompt.
- Induction-head detection finds at least one plausible head in a later
  layer (qualitative check).

## Log

- (empty)