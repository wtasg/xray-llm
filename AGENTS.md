# AGENTS.md

Guidance for coding agents working in this repository.

## What this is

`xray-llm` — a Python CLI (`xray`) that inspects GGUF model files:
metadata, tensors, quantization, attention heads, rank/spectra, health,
memory footprint, and single-tensor replacement ("surgery"). Read-only
by default; the one mutating command is gated behind `--execute`.

## Commands

```bash
uv sync                                            # install (Python >= 3.11)
uv run xray <command> ...                         # run any CLI command
uv run python scripts/download_models.py          # test models: dry-run plan
uv run python scripts/download_models.py --execute  # actually download (sha256-verified)
```

Full command reference: README.md.

## Conventions

- Analysis commands never modify input files; anything that mutates a
  model writes to a copy and requires an explicit `--execute` flag.
- Download/mutation scripts default to dry-run.
- Keep dependencies minimal (`gguf`, `numpy`, `matplotlib`).
- New CLI commands: own module under `src/xray_llm/`, wired in `cli.py`,
  documented in README.md.
- Never commit model files (`models/` is gitignored) or generated
  artifacts.

## Task workflow

- Backlog lives in `tasks.md`; each task has a scope/acceptance page in
  `tasks/`. Update the task page before starting work, record results in
  its Log section, and keep one task per commit.
