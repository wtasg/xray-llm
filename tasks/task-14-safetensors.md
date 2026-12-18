# task-14: safetensors — second file format

**Status**: planned
**Depends on**: —
**Effort**: M

## Goal

Extend x-ray beyond GGUF: safetensors support (JSON header + flat
buffer), enabling GGUF ↔ safetensors comparison of the same model.

## Scope

- `xray info/ tensors / stats` work on .safetensors files
  (format sniff by extension + magic).
- Header: dtype/shape/offset per tensor; metadata JSON.
- Comparison mode: `xray compare base.safetensors quant.gguf` →
  quantization drift per tensor (cosine sim, max err) — needs
  dequant + alignment of naming conventions (hf vs gguf names).
- Dep: `safetensors` package (or manual header parse — stdlib-friendly).

## Acceptance

- info/tensors/stats work on a small safetensors file (download one).
- compare mode produces per-tensor drift table for SmolLM2
  (safetensors f16 vs our Q4_K_M gguf) modulo name mapping.

## Log

- (empty)