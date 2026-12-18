# task-06: health — NaN/Inf/outlier health checks

**Status**: done (2026-12-17)
**Depends on**: —
**Effort**: S

## Goal

Sanity-check a model file for pathologies: non-finite weights, outlier
channels (massive activations in weights), degenerate norms.

## Scope

- `xray health FILE`: scan every tensor for NaN/Inf (dequantizing as
  needed); report offending tensors + counts.
- Per-tensor outlier scan: fraction of |w| > k*std, top outlier
  channels/rows; flag known massive-activation patterns if obvious.
- Norm checks: zero/near-zero norms (dead rows), embedding norm
  distribution summary.
- `--json`, non-zero exit code when problems found (useful in CI).

## Acceptance

- All four test models pass clean (no false positives).
- Synthetic broken file (crafted .npy → GGUF via writer, or corrupted
  copy) is detected.

## Log

- 2026-12-17: implemented src/xray_llm/health.py + `xray health`
  (--outlier-k, --json; exit 1 on errors). Scans NaN/Inf, dead rows,
  outlier fraction (>1% beyond k*std), embedding-norm percentiles.
- scripts/make_broken_gguf.py synthesizes a 4-tensor F32 GGUF
  (clean/nan/inf/dead-rows) via GGUFWriter for the detection test.
  Writer sequence fix: write_tensors_to_file() emits tensor-info itself;
  calling write_ti_data_to_file() first double-writes and errors.
- DESIGN CALL: dead_rows downgraded error→warning. MiniLM-Q4_0's
  token_type_embeddings has 40 benign near-zero rows (token-type signal
  uses few dims) — a false positive under error severity. NaN/Inf stay
  the hard errors. Broken file still fails via NaN+Inf; clean models
  now all exit 0.
- Verified: broken file exit 1 (2 NaN + 1 Inf detected); all four test
  models exit 0.