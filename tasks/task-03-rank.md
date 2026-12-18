# task-03: rank — SVD effective rank + spectra

**Status**: done (2026-12-17)
**Depends on**: —
**Effort**: M

## Goal

Per-tensor singular value spectra and effective rank — which layers are
low-rank (compression/pruning candidates), how weight energy distributes.

## Scope

- `xray rank FILE [--pattern RE | --layer N]`: SVD per 2-D tensor
  (use randomized SVD / truncated for big tensors), report: top-k
  singular values, energy-capture ratios (90%/99%), effective rank
  (entropy-based or threshold-based), stable rank (||W||_F^2 / ||W||_2^2).
- `--plot`: spectra plot (log-log) to PNG.
- `--json`.

## Acceptance

- Runs on Qwen3 (28 layers) in reasonable time (truncated SVD).
- Sanity: effective rank <= min(shape); identity-like matrices show
  full rank.

## Log

- 2026-12-17: implemented src/xray_llm/rank.py + `xray rank`
  (--pattern/--layer/--k/--plot/--json). Randomized (Halko) SVD,
  numpy-only — no scipy dep.
- Metrics: sigma_max, stable rank (exact Frobenius numerator),
  entropy effective rank, N90/N99 energy capture; truncation caveats
  printed with output.
- Full Qwen3 scan: 197 2-D tensors, fast. Sanity: eff_rank <= min(shape),
  N90/N99 <= k everywhere.
- Signal found: SmolLM2 blk.0.attn_q stable rank 3.9 (sigma_max 82 vs
  ~10-16 elsewhere) — layer-0 query projection is dominated by one
  direction; Qwen3 attn_q stable rank rises 32 -> 65 from layer 0 to 27.