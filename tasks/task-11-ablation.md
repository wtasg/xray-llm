# task-11: ablation — head ablation importance

**Status**: planned
**Depends on**: task-10 (inference plumbing), task-08 (surgery)
**Effort**: L

## Goal

Measure each head's importance: zero/patch a head, observe effect on
logits/perplexity → whole-model importance map.

## Scope

- Two modes:
  a) runtime ablation via inference hooks if llama-cpp-python allows
     (verify; else)
  b) offline: surgery-produced variants (head zeroed in weights) +
     perplexity comparison on a small fixed text set.
- `xray ablate FILE --layer N --heads 0,3 --metric ppl --text corpus.txt`
- Output: importance table + heatmap (reuse plot-heads styling).

## Acceptance

- Ablating a random head changes perplexity measurably; ablating all
  heads of a layer changes it more.
- Runtime mode preferred if feasible; offline mode acceptable fallback.

## Log

- (empty)