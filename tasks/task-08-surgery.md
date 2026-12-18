# task-08: surgery — replace/add tensors

**Status**: A (byte-patch replace) DONE + verified; B (--add / size-change) pending
**Depends on**: task-02 (diff used to verify), task-06 (health used to verify)
**Effort**: L

**Design doc**: `docs/surgery-design.md` — detailed tradeoffs of the two
approaches (byte-patch vs full-rebuild) with real numbers from SmolLM2.
User chose **A** first.

## Approach A — DONE (byte-patch replace)

`xray surgery FILE --replace TENSOR (--from f.npy | --perturb SIGMA) [--out] --execute`

- src/xray_llm/surgery.py: copies the file, overwrites the target's exact
  byte range at data_offset. Original never touched. `--execute` gated.
- Quantized targets re-quantized from float input (quantize() preserves
  byte size for same dtype+shape). F32/F16/BF16 handled.
- Built-in verification: output parses, target changed, ALL non-target
  tensors byte-identical.

## Approach B — pending

`--add` / dtype / shape changes via GGUFWriter (needs duplicate-key skiplist).

## Goal

First mutating capability: replace or add tensors in a GGUF file,
safely and verifiably. Foundation for custom heads.

## Scope

- `xray surgery FILE --replace TENSOR --from f.npy [--dtype F32|F16]`
  and `--add NAME --shape ... --from f.npy`.
- HARD RULE: never modify in place. Write a NEW file
  (`--out` or `<name>-surgery.gguf`); original untouched. Still require
  `--execute` to write.
- Use gguf.GGUFWriter to rebuild the file (copy metadata + untouched
  tensors, swap/add the target). Mixed dtypes allowed by format.
- Verification pass: reopen output with GGUFReader, re-run health scan,
  diff against original (should show exactly the intended change).
- Shape/dtype validation before writing; refuse on mismatch.

## Acceptance

- Replace SmolLM2 blk.0.attn_q.weight with a perturbed copy → output
  loads, diff shows only that tensor, health clean.
- Add a new F32 tensor to a Q4_K_M file → file still parses.
- llama.cpp load test if llama-cpp-python available (else document).

## Log

- 2026-12-17: design doc written (docs/surgery-design.md); user chose A.
- 2026-12-17: implemented Approach A. surgery.py + `xray surgery`
  (--replace, --from/--perturb, --out, --execute, built-in verify).
- CORRECTNESS ISSUE found via --from test on non-square attn_k:
  dequantize() returns transposed shape (192,576) vs tensor.shape
  (576,192). Investigated: quantize() depends ONLY on ravel order; reshape
  preserves ravel order, transpose does not. So byte layout is ravel-order
  canonical.
- Fixes: (1) `xray dump` now emits logical tensor.shape orientation;
  (2) `_target_bytes` uses element-count check (not exact shape) and
  normalizes via reshape. Perturb path was already byte-correct (elementwise).
- Verified: --perturb on square (attn_q) + non-square (attn_k); --from
  (dump→perturb→replace); F32 tensor; element-count mismatch → exit 1,
  no file. diff always shows exactly 1 changed tensor; verify reports 271
  non-target tensors byte-identical. Dry-run writes nothing.