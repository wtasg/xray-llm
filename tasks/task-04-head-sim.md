# task-04: head-sim — head similarity matrix

**Status**: done (2026-12-17)
**Depends on**: —
**Effort**: S

## Goal

Cosine-similarity structure between attention heads (weights-only view):
redundancy, specialization, GQA grouping.

## Scope

- `xray head-sim FILE --layer N [--proj q|k|v] [--plot]`: pairwise cosine
  similarity between head weight vectors; heatmap plot; report most
  similar / most distinct pairs.
- Optional: q-head ↔ k-head cross-similarity (which q heads attend to
  which k heads by weight alignment — weak signal, label as such).

## Acceptance

- Heatmap renders for SmolLM2 layer 0 (9 q heads) and Qwen3 layer 14
  (16 q heads).
- Self-similarity = 1 on the diagonal.

## Log

- 2026-12-17: implemented src/xray_llm/headsims.py + `xray head-sim`
  (--layer/--proj/--top/--plot/--json). Pairwise cosine between head
  weight vectors; q/k/v/o extraction reuses core role mapping + GQA
  head counts.
- Verified: SmolLM2 l0 (9 heads), Qwen3 l14 (16 q / 8 kv heads),
  diagonal = 1.00; heatmap renders (`xray head-sim --plot` regenerates).
- Finding: heads are near-orthogonal in WEIGHT space (|cos| < 0.1);
  weight-space redundancy is low. Head specialization shows up in
  activations, not raw weights — noted for task-10 (attention).