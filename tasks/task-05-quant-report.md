# task-05: quant-report — quantization audit

**Status**: done (2026-12-17)
**Depends on**: —
**Effort**: S

## Goal

Audit how a GGUF file is quantized: per-layer quant map, bits-per-weight,
which tensors stayed float, outlier risk per quantized tensor.

## Scope

- `xray quant-report FILE`: table of quant type per tensor/layer,
  histogram of types, estimated bits-per-weight overall and per layer
  (from n_bytes vs element count), list of tensors kept in F32/F16.
- Flag quantized tensors whose dequantized weight distribution has
  extreme outliers (min/max vs std) — likely precision-loss hotspots.
- `--json`.

## Acceptance

- SmolLM2 Q4_K_M report shows the mixed Q4_K/Q5_0/Q6_K/Q8_0/F32 layout
  with plausible bpw (~4.5–5).
- MiniLM Q4_0 report shows uniform Q4_0.

## Log

- 2026-12-17: implemented src/xray_llm/quant.py + `xray quant-report`
  (--outliers N, --outlier-ratio, --outlier-kurtosis, --json). bpw from
  actual n_bytes/elements; type histogram; float-tensor list; outlier
  scan (max|w|/std, excess kurtosis on dequantized weights).
- DEVIATION: acceptance guessed ~4.5–5 bpw for SmolLM2 Q4_K_M; actual
  is 6.17 bpw — the file genuinely is Q5_0-heavy (166 tensors Q5_0,
  only 16 Q4_K). Small models get promoted quants in the M mix. Report
  is faithful to the file; guess was wrong.
- Threshold calibration: initial defaults (ratio 8, kurt 10) flagged
  169/169 tensors (useless). Measured distributions (p99 ratio ~31–38,
  p99 kurt ~10–13) → defaults ratio 30 / kurt 15 → flags ~1% (4/169,
  5/~300). Real signal: blk.27.ffn_gate outliers (ratio 51, kurt 23) —
  final-layer massive-activation pattern.