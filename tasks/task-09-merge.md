# task-09: merge — slerp/ties model merge

**Status**: planned
**Depends on**: task-08 (surgery writer machinery)
**Effort**: M

## Goal

Tensor-level model merging: produce a new GGUF that interpolates or
combines two source models.

## Scope

- `xray merge A.gguf B.gguf --out M.gguf --method slerp|linear [--t 0.5]`:
  shared tensors merged, name-matched; report unmatched tensors.
- `--method ties` (task arithmetic: sign consensus + magnitude) as
  stretch goal.
- Requires identical architectures/shapes for shared tensors; skip or
  error with clear message otherwise.
- `--execute` gate (writes a new file; originals untouched).
- Verify output parses + health-clean.

## Acceptance

- Self-merge (A+A, t=0.5) ≈ A (delta ~0 via task-02 diff).
- Linear merge at t=0/1 returns tensors identical to A/B respectively.

## Log

- (empty)