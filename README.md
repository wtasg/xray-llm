# xray-llm

X-ray vision for LLM files.

The goal: understand what's actually *inside* a model file — its layer
structure, attention heads, tensor layouts, quantization scheme, weight
statistics — without needing the original training framework or a full
inference stack. GGUF (the format used by llama.cpp / Ollama) is the
first target because it's a single self-describing file: one header, one
tensor directory, one blob of weights. Everything is inspectable.

Longer term, the tool-set grows from *reading* models to *modifying*
them: extracting individual heads, replacing or adding tensors
("custom heads"), and eventually running inference to pull out attention
patterns and ablate heads.

The tool is **read-only by default**: analysis commands inspect a file
and write only new output (`.npy`, `.png`, JSON, HTML). The one mutating
capability — `xray surgery --replace` (byte-patching a single tensor into
a *copy*) — is gated behind an explicit `--execute` flag and verifies
that every non-target tensor stays byte-identical.

## Quickstart

Prerequisites: [uv](https://docs.astral.sh/uv/) (Python ≥ 3.11).

```bash
# 1. build / install (creates .venv, installs gguf + numpy + matplotlib)
uv sync

# 2. download the test models (~770 MiB total, sha256-verified)
uv run python scripts/download_models.py             # dry-run: show the plan
uv run python scripts/download_models.py --execute   # actually download

# 3. x-ray something
uv run xray info models/Qwen3-0.6B-Q8_0.gguf
uv run xray diagram models/Qwen3-0.6B-Q8_0.gguf --out /tmp/qwen3.png
uv run xray plot-heads models/Qwen3-0.6B-Q8_0.gguf --layer 14
```

If you prefer a bare `xray` on your shell: `source .venv/bin/activate`
first, or prefix every call with `uv run`.

## Test models

Small enough to iterate on instantly, chosen to cover different
architectures and quantizations. Downloaded into `models/` (gitignored);
each file's sha256 is pinned in `scripts/download_models.py` and
cross-checked against the Hugging Face API before and after download
(`.part` file → verify → move).

| name | model | size | why |
|---|---|---|---|
| `minilm-f16` | all-MiniLM-L6-v2 (BERT, 6 layers) | 44 MiB | embedding model, unquantized F16 |
| `minilm-q4_0` | all-MiniLM-L6-v2 | 13 MiB | quantized variant of the above |
| `smollm2-135m-q4_k_m` | SmolLM2-135M-Instruct (llama, 30 layers) | 101 MiB | mixed-quant file (Q4_K/Q5_0/Q6_K/Q8_0), GQA 9/3 |
| `qwen3-0.6b-q8_0` | Qwen3-0.6B (qwen3, 28 layers) | 610 MiB | GQA 16/8, QK-norm, tied embeddings |

## Commands

```bash
xray info    model.gguf                  # metadata, arch, layers, heads, quant types
xray tensors model.gguf [--pattern RE]   # tensor table: name/type/shape/size/offset
xray stats   model.gguf [--layer N | --pattern RE]   # weight stats (dequantizes quant tensors)
xray heads   model.gguf --layer N [--proj q k v o] [--heads N]  # per-head weight stats
xray dump    model.gguf --tensor RE --out file.npy    # dump dequantized tensor
xray vocab   model.gguf [--search RE | --tokenize TXT | --detokenize IDS]  # embedded tokenizer
xray diff    A.gguf B.gguf [--pattern RE] [--top N]  # tensor-level drift (finetune/quant/surgery)
xray rank    model.gguf [--pattern RE | --layer N] [--plot]  # SVD effective rank + spectra
xray head-sim model.gguf --layer N [--proj q] [--plot]       # pairwise head cosine similarity
xray surgery model.gguf --replace T (--from f.npy|--perturb S) --execute  # byte-patch a tensor
xray diagram model.gguf [--layer N] [--out f.png]    # architecture map (overview or single-block detail)
xray plot-heads model.gguf --layer N [--out f.png]   # per-head weight-L2 grid
xray report  model.gguf [--out f.html] [--layer N] [--dpi D] [--title T]  # full-body-scan HTML
```

`info`, `tensors`, `stats`, and `heads` support `--json` for
machine-readable output.

### Examples

```console
$ uv run xray info models/SmolLM2-135M-Instruct-Q4_K_M.gguf
architecture: llama
  llama.block_count: 30
  llama.attention.head_count: 9
  llama.attention.head_count_kv: 3
  ...
layers:       30
heads:        q=9 kv=3
tensors:      272  (98.9 MiB of weights)
quant types:  F32, Q4_K, Q5_0, Q6_K, Q8_0
```

### Diagrams

Rendered with matplotlib.

- `diagram` (overview): embedding → grid of layer chips → output norm /
  lm_head. Each chip has one color cell per component — blue = attention,
  orange = FFN, gray = norms, purple = embeddings — and **hatched cells
  mark quantized tensors**, so a mixed-quant file is visible at a glance.
- `diagram --layer N`: that block in detail — every tensor as its own box
  with dtype and shape, arrows through the stack.
- `plot-heads`: rows = q/k/v/o projections, cells = heads, colored and
  labeled by weight L2 norm; GQA models show the narrower k/v/o rows.

## ### Vocab / tokenizer

`xray vocab` reads the tokenizer embedded in the GGUF metadata:
- default: type (bpe/wordpiece), vocab size, merges, special ids,
  control tokens, chat-template presence
- `--search REGEX`: find tokens
- `--tokenize "text"`: encode (BPE is approximate — llama.cpp's custom
  pre-tokenizers aren't replicated; round-trips verified on Qwen3/SmolLM2)
- `--detokenize "1 2 3"`: decode ids back to text

### Diff

`xray diff A.gguf B.gguf` matches tensors by name and reports per-tensor
drift: max/mean |Δ|, cosine similarity, % of elements changed, plus
added/removed/shape-incompatible buckets and a per-layer drift rollup.
Use cases: finetune-vs-base comparison, quantization drift (e.g. MiniLM
Q4_0 vs F16 shows cosine ≈ 0.996), and verifying surgery output.

### Rank / SVD

`xray rank` computes per-tensor spectral stats via randomized SVD
(no scipy): sigma_max, stable rank, entropy effective rank, and 90%/99%
energy-capture counts. `--plot` renders a log-log spectrum. Low stable
rank flags compression/pruning candidates (e.g. SmolLM2 layer-0 attn_q
has stable rank ~4 — one dominant direction).

### Head similarity

`xray head-sim --layer N [--proj q|k|v|o] [--plot]` prints the pairwise
cosine matrix of head weight vectors and the most similar/dissimilar
pairs. Note: heads are near-orthogonal in weight space; real head
specialization shows up in activations (see roadmap task-10).

### Quantization report

`xray quant-report [--outliers N]` audits how a file is quantized:
type histogram, actual bits-per-weight (overall + per type), which
tensors stayed float, and an outlier scan (max|w|/std, kurtosis) that
flags precision-loss hotspots. Defaults flag ~top-1% outliers; tune with
`--outlier-ratio` / `--outlier-kurtosis`.

### Health

`xray health [--outlier-k K]` scans for NaN/Inf (errors), dead weight
rows and outlier hotspots (warnings), and prints embedding-norm
percentiles. Exit code is 1 when errors are found (CI-friendly).
`scripts/make_broken_gguf.py` builds a synthetic broken file to verify
detection.

### Footprint

`xray footprint [--ctx 4096,8192,...] [--batch N] [--kv-dtype F16]`
estimates runtime memory: on-disk (quantized) vs dequantized weight
bytes, KV cache per token (GQA-aware, from kv_heads × head_dim × layers),
and a total-footprint table across context lengths. Notes tied-embedding
savings.

### Surgery (byte-patch, approach A)

`xray surgery model.gguf --replace TENSOR (--from values.npy | --perturb
SIGMA) [--out OUT] --execute` replaces a tensor's raw bytes in a **copy**
(the original is never modified; `--execute` is required). Quantized targets
are re-quantized from float input; F32/F16/BF16 are handled directly.

Byte-patch requires an exact byte fit (same dtype + element count). After
writing it verifies the output parses, the target changed, and **every
non-target tensor is byte-identical**. `--from` values should come from
`xray dump` (which emits the tensor's logical shape). Design rationale and
the deferred `--add`/rebuild path: `docs/surgery-design.md`.

### Report (full body scan)

`xray report model.gguf [--out report.html] [--layer N] [--dpi D]
[--title T]` orchestrates every analysis above into **one self-contained
HTML file**: summary cards (arch/layers/heads/params/bpw/KV-per-token),
architecture diagram, head-norm grid, rank/SVD compression candidates,
quantization audit, health scan, and footprint table. Images are base64-
embedded and CSS inline — one portable artifact, no assets, no new deps.
Each section fails soft (error note instead of killing the report).
Runtime scales with file: MiniLM ~3s, SmolLM2-135M ~14s, Qwen3-0.6B ~33s.

## Notes & gotchas

- Quantized tensors (Q4_0/Q4_K/Q5_0/Q6_K/Q8_0/…) are dequantized to
  float32 on the fly via the official `gguf` package; F16/BF16 are
  view-cast manually (see `core.get_tensor_values`).
- BERT-family files don't store head counts in metadata; pass
  `--heads 12` (MiniLM) to `xray heads`.
- GQA is handled throughout: k/v split by `head_count_kv`, q by
  `head_count`.
- Both llama-style (`blk.N.attn_q`) and BERT-style
  (`encoder.layer.N.attention.self.query`) tensor naming conventions are
  mapped to common roles (q/k/v/o, ffn_*, norms) in `core.block_tensors`.

## Project layout

```
src/xray_llm/
  cli.py        # argparse CLI wiring (all commands below)
  core.py       # GGUF inspection primitives (metadata, roles, stats, heads)
  diagram.py    # matplotlib renderers (architecture, head grids)
  tokenizer.py  # vocab / BPE-tokenizer x-ray
  diff.py       # tensor-level drift between two files
  rank.py       # randomized SVD: effective rank + spectra
  headsims.py   # pairwise head cosine similarity
  quant.py      # quantization audit (bpw, histograms, outlier hotspots)
  health.py     # NaN/Inf/dead-row/outlier health checks
  footprint.py  # runtime memory + KV-cache estimator
  surgery.py    # byte-patch tensor replacement (--execute gated)
  report.py     # one-command full-body-scan HTML artifact
scripts/
  download_models.py      # pinned + API-verified model downloader (dry-run default)
  make_broken_gguf.py     # synthetic broken GGUF for health-check testing
docs/
  surgery-design.md       # surgery approach tradeoffs (byte-patch vs rebuild)
models/         # downloaded test models (gitignored)
```

Dependencies: `gguf` (official parser + dequantizers), `numpy`,
`matplotlib`.

## Roadmap

- [x] v0: info / tensors / stats / heads / dump
- [x] v0.5: matplotlib diagrams (architecture overview + detail, head grids)
- [x] v1a: tensor surgery — byte-patch replace (`xray surgery --replace`,
      `--execute` gated, round-trip verification)
- [ ] v1b: surgery `--add`/rebuild (GGUFWriter) + model merge (slerp/ties)
- [ ] v2: inference hooks — attention pattern extraction, head ablation
      (via llama-cpp-python)

## Conventions

- Read-only commands are safe by default; anything that mutates a model
  file requires `--execute`.
- Downloads: `.part` file + sha256 verification (pinned + upstream
  cross-check) before moving into place.

## License

MIT — see [LICENSE](LICENSE).