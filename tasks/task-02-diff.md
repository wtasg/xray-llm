# task-02: diff — compare two GGUF files

**Status**: done (2026-12-17)
**Depends on**: —
**Effort**: M

## Goal

Tensor-level diff between two GGUF files: what changed, by how much.
Answers "what did this finetune/quant actually change?".

## Scope

- `xray diff A.gguf B.gguf`: match tensors by name; report added /
  removed / shared.
- Per shared tensor: delta stats — max |Δ|, mean |Δ|, cosine
  similarity, changed-element fraction (above epsilon).
- Summary rollup: layers most changed, quant-type differences.
- `--pattern RE` filter, `--top N` (most-changed tensors), `--json`.
- Handle shape mismatches gracefully (report as incompatible).

## Acceptance

- Diff of SmolLM2 Q4_K_M vs its own F16-equivalent (or any two files)
  produces sensible numbers.
- Self-diff (A vs A) shows zero deltas everywhere.

## Log

- 2026-12-17: implemented src/xray_llm/diff.py + `xray diff` (--pattern,
  --top, --eps, --json). Per-tensor: max/mean |Δ|, cosine, %changed;
  added/removed/incompatible buckets; layer rollup of drift energy.
- Bug fixed: dequantize() returns 2-D logical shapes while float path
  returns 1-D → ravel() before dot/norm in diff.
- Bug fixed: incompatible tensors (no deltas) crashed the display
  formatter → reported separately with shapes.
- Verified: self-diff = 272/272 same; MiniLM q4_0-vs-f16 drift
  (cosine ≈ 0.996, 96.8% elements changed — plausible quant noise);
  cross-arch (SmolLM2 vs Qwen3) → 254 incompatible + 56 added/18
  removed, no crash.