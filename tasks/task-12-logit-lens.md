# task-12: logit-lens — layer-by-layer predictions

**Status**: planned
**Depends on**: inference plumbing (task-10 machinery)
**Effort**: M

## Goal

Project the residual stream through the embedding/unembed matrix at
every layer: watch the prediction form layer by layer ("logit lens").

## Scope

- `xray logit-lens FILE --prompt "..." [--topk 5] [--out png]`:
  per-layer top-k tokens + their logprob progression; plot of
  probability of target token vs layer.
- Works for causal LMs only (skip embedding models with clear message).
- Tied-embedding models (Qwen3) use token_embd as unembed.

## Acceptance

- On Qwen3-0.6B with a cloze-style prompt ("The capital of France is"),
  early layers show noise, later layers converge toward "Paris".

## Log

- (empty)