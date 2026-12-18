# task-07: footprint — memory/KV-cache estimator

**Status**: done (2026-12-17)
**Depends on**: —
**Effort**: S

## Goal

From metadata + tensor table alone: estimate runtime memory footprint
(weights + KV cache) at various context lengths and precisions.

## Scope

- `xray footprint FILE [--ctx 4096,8192,32768] [--batch N]`: weight
  bytes (exact, from file), KV cache bytes per token (from
  head_count_kv * head_dim * n_layers * 2 * dtype assumption), totals
  table; note quant types where relevant.
- Handle GQA and MHA; note tied-embedding savings.
- `--json`.

## Acceptance

- Numbers match known references for SmolLM2-135M and Qwen3-0.6B
  (e.g., KV/token cross-checked against head math by hand).

## Log

- 2026-12-17: implemented src/xray_llm/footprint.py + `xray footprint`
  (--ctx list, --batch, --kv-dtype, --json). head_dim from
  rope.dimension_count (fallback embedding_length/head_count); KV/token =
  2 * layers * kv_heads * head_dim * dtype_bytes; GQA + tied-emb notes.
- Verified against hand math: SmolLM2 22.5 KiB/token (2*30*3*64*2),
  Qwen3 56.0 KiB/token (2*28*8*64*2) — exact match.
- Note: dequant-weight estimate assumes runtime F16; on-disk quantized
  bytes reported separately and exactly.