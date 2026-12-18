# task-13: activations — hidden-state stats

**Status**: planned
**Depends on**: inference plumbing (llama-cpp-python)
**Effort**: M

## Goal

Per-layer activation statistics on real text: hidden-state norms,
residual-stream growth, where things blow up.

## Scope

- `xray activations FILE --text corpus.txt [--layer N]`: per-layer
  mean/std/max of hidden states, norm growth curve plot.
- Compare across the test models (SmolLM2 vs Qwen3).
- Prerequisite plumbing task: shared inference session helper used by
  task-10/11/12/13 (extract once, reuse).

## Acceptance

- Norm-growth plot for SmolLM2 + Qwen3 on identical text.
- Numbers reproducible across runs (fixed seed / deterministic eval).

## Log

- (empty)