# task-16: report — one-command full-body-scan artifact

**Status**: done (2026-12-18)
**Depends on**: tasks 01–07 (reuses info/tensors/stats/heads/rank/quant/health/footprint/diagram)
**Effort**: M

## Goal

`xray report model.gguf` produces a single self-contained artifact that
combines every analysis we have, so a model can be shared/reviewed as one
file instead of running 8 commands.

## Output format

**Self-contained HTML** (chosen over PDF: no new deps, viewable anywhere,
images embedded as base64 data URIs, inline CSS). One file, no assets.

## Sections (orchestrates existing modules)

1. **Header + summary cards** — name, arch, layers, q/kv heads, params,
   on-disk size, overall bpw, quant types, KV/token.
2. **Architecture diagram** — `diagram.draw_architecture` (overview), full width.
3. **Head grid** — `diagram.draw_heads` for `--layer` (default 0). Skipped
   with a note when head metadata is absent (bert/MiniLM).
4. **Rank / SVD** — `rank.rank_stats` over 2-D tensors; table of lowest
   stable rank (compression candidates) + highest; min/median/max summary.
5. **Quantization** — `quant.quant_rows`/`summarize`: type histogram, bpw,
   float-tensor list, hotspot count + top hotspots.
6. **Health** — `health.scan_file`: error/warning counts, top warnings,
   embedding-norm percentiles.
7. **Footprint** — `footprint.estimate` + table across a few ctx lengths.

## CLI

```
xray report model.gguf [--out report.html] [--layer N] [--dpi D] [--title T]
```

## Implementation notes

- New module `src/xray_llm/report.py`; renders PNGs via existing diagram
  functions into a temp dir, base64-embeds them, assembles HTML with inline CSS.
- Each section wrapped in try/except so one failure degrades gracefully
  (shows an error note) instead of killing the whole report.
- Graceful skip for head grid on models without head_count metadata.

## Acceptance

- Generates a valid, self-contained HTML for SmolLM2, Qwen3, and MiniLM.
- File opens standalone (no external assets); images render.
- Runs without crashing on an embedding model (head grid skipped cleanly).
- Reasonable runtime (< ~60s on Qwen3 0.6B).

## Log

- 2026-12-18: implemented (WIP 684dac3) + finished. First timed run:
  Qwen3 100s vs <60s bar. Profiling found three real costs:
  1. `quant_rows` called twice in report.py (~30s wasted) → compute once
     at the top of `build_report`, reuse for summary card + section.
  2. `diagram.draw_architecture`/`draw_heads` re-opened the GGUF by path
     (~8.6s metadata parse each, pure-Python gguf reader) → added optional
     `reader=` param; report passes its open reader (~17s saved).
  3. `quant._outlier_diag` did full-array passes with huge temporaries
     (abs(z), z**4 → 600 MiB allocs on token_embd) → rewritten as chunked
     (4M elems) float64-accumulator passes; exact same statistics
     (verified ≤6e-6 rel diff vs old on all 3 models' quant tensors),
     flat memory. quant-report standalone: 30s → 7s.
  Final timings: Qwen3 **32.8s** (bar <60s ✓), SmolLM2 13.7s, MiniLM 2.6s.
  Bug caught in verification: Quantization section referenced stale
  `qsum` name after refactor → NameError (degraded to error note); fixed.
  HTML sanity: all 7 sections, 2 embedded images (SmolLM2/Qwen3), MiniLM
  head-grid skipped with note, parses clean, hotspots + bpw match
  standalone quant-report (5 hotspots, 8.50 bpw on Qwen3).