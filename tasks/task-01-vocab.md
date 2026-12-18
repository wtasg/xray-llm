# task-01: vocab — tokenizer x-ray

**Status**: done (2026-12-17)
**Depends on**: —
**Effort**: S

## Goal

Inspect the tokenizer embedded in a GGUF file: type, vocab size, special
tokens, and search/tokenize operations.

## Scope

- `xray vocab FILE --stats`: tokenizer type (BPE / SentencePiece /
  WordPiece / unknown), vocab size, special tokens (BOS/EOS/PAD/...),
  metadata provenance (tokenizer.gguf.model etc.).
- `xray vocab FILE --search REGEX [--limit N]`: find matching tokens.
- `xray vocab FILE --tokenize "text"`: encode sample text, show token
  ids + decoded strings; `--detokenize` round-trip if feasible.
- `--json` support.

## Notes

- gguf 0.19 ships `gguf.vocab` (Vocab/BpeVocab/SentencePiece classes) —
  use it rather than reimplementing.
- MiniLM (bert) files may carry a sentencepiece model; Qwen3/SmolLM2 use
  BPE arrays. Verify per model.

## Acceptance

- Works on all four test models without crashing (graceful message if a
  file has no embedded tokenizer).
- Tokenize/search round-trips on Qwen3 + SmolLM2.

## Log

- 2026-12-17: implemented `src/xray_llm/tokenizer.py` + `xray vocab`
  (--stats default, --search, --tokenize, --detokenize, --json).
- DEVIATION from original note: `gguf.vocab` classes (BpeVocab etc.)
  target on-disk HF tokenizer files, NOT GGUF-embedded tokenizers —
  implemented readers over `tokenizer.ggml.*` fields instead.
- No `tokenizer.ggml.scores` in our BPE files; ordered `merges` list is
  sufficient for encoding (rank = list index).
- BPE encoding uses approximate gpt2 pre-tokenization; llama.cpp custom
  `pre` preprocessors (qwen2/smollm) not replicated — output labeled
  approximate. Round-trips verified exact on Qwen3 + SmolLM2.
- MiniLM detected as wordpiece (subword_prefix '##', no merges);
  whitespace not recoverable from wordpiece tokens (inherent).
- Fixed bug: tokenize→detokenize passed token strings where ids expected.