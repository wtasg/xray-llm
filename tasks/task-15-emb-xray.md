# task-15: emb-xray — embedding model analysis

**Status**: planned
**Depends on**: task-01 (vocab), optionally inference plumbing
**Effort**: M

## Goal

X-ray embedding models specifically (MiniLM now; Qwen3-Embedding-0.6B
later): pooling type, MRL behavior, embedding-space geometry.

## Scope

- Detect pooling type from metadata (`<arch>.pooling_type`); report
  normalization, sequence pooling expectations.
- Fetch Qwen3-Embedding-0.6B GGUF (add to registry) for MRL analysis:
  dimension-truncation vs similarity retention (static proxy: embedding
  norm distribution per dim block).
- Static geometry: token-embedding anisotropy (mean pairwise cosine of
  token_embd rows), per-dim norm profile plot.
- Inference-based sentence similarity only if task-13 plumbing lands.

## Acceptance

- MiniLM report: pooling=mean/cls detected, anisotropy computed.
- Qwen3-Embedding dim-block norm profile renders.

## Log

- (empty)