"""Tokenizer inspection for GGUF-embedded tokenizers.

Reads tokenizer metadata directly from GGUF fields (the gguf.vocab classes
target on-disk HF tokenizer files, not GGUF-embedded ones):

  - BPE (llama.cpp style): tokenizer.ggml.tokens + .merges (+ .scores when
    present). Encoding uses an approximation of gpt2 pre-tokenization;
    llama.cpp's custom `pre` preprocessors (smollm, qwen2, ...) are NOT
    replicated exactly — results are marked approximate.
  - WordPiece (bert style): tokenizer.ggml.tokens + .subword_prefix.

Detokenization reverses the gpt2 byte-level encoding (Ġ → space, etc.).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import core

TOKEN_TYPE_NAMES = {
    1: "normal",
    2: "unknown",
    3: "control",
    4: "user_defined",
    5: "bpe_drop",
    6: "byte",
}

# Approximation of the gpt2 pre-tokenization regex (\p{L}/\p{N} approximated
# with Python unicode classes).
_PRETOK_RE = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?[^\W\d_]+"      # optional space + letters
    r"| ?\d+"            # optional space + digits
    r"| ?[^\s\w]+"       # optional space + punctuation/symbols
    r"|\s+"              # whitespace runs
)


@dataclass
class TokenizerInfo:
    kind: str  # "bpe" | "wordpiece" | "unknown"
    model: str = ""          # tokenizer.ggml.model (e.g. "gpt2")
    pre: str = ""            # tokenizer.ggml.pre (e.g. "qwen2")
    tokens: list[str] = field(default_factory=list)
    token_types: list[int] = field(default_factory=list)
    merges: list[tuple[str, str]] = field(default_factory=list)
    has_scores: bool = False
    bos_id: int | None = None
    eos_id: int | None = None
    pad_id: int | None = None
    unk_id: int | None = None
    subword_prefix: str = ""
    has_chat_template: bool = False

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def type_name(self, idx: int) -> str:
        if 0 <= idx < len(self.token_types):
            return TOKEN_TYPE_NAMES.get(self.token_types[idx], str(self.token_types[idx]))
        return "?"


def load_tokenizer(reader) -> TokenizerInfo | None:
    """Build a TokenizerInfo from GGUF metadata; None if no tokenizer."""
    f = reader.fields
    if "tokenizer.ggml.tokens" not in f:
        return None
    info = TokenizerInfo(kind="unknown")
    info.tokens = list(f["tokenizer.ggml.tokens"].contents())
    if "tokenizer.ggml.token_type" in f:
        info.token_types = [int(x) for x in f["tokenizer.ggml.token_type"].contents()]
    info.model = str(core.field_value(reader, "tokenizer.ggml.model") or "")
    info.pre = str(core.field_value(reader, "tokenizer.ggml.pre") or "")
    info.subword_prefix = str(core.field_value(reader, "tokenizer.ggml.subword_prefix") or "")
    info.has_chat_template = core.field_value(reader, "tokenizer.chat_template") is not None

    for key, attr in (
        ("tokenizer.ggml.bos_token_id", "bos_id"),
        ("tokenizer.ggml.eos_token_id", "eos_id"),
        ("tokenizer.ggml.padding_token_id", "pad_id"),
        ("tokenizer.ggml.unknown_token_id", "unk_id"),
    ):
        v = core.field_value(reader, key)
        if v is not None:
            setattr(info, attr, int(v))

    if "tokenizer.ggml.merges" in f:
        raw = f["tokenizer.ggml.merges"].contents()
        info.merges = [tuple(m.split(" ", 1)) for m in raw if " " in m]
        info.has_scores = "tokenizer.ggml.scores" in f
        info.kind = "bpe"
    elif info.subword_prefix:
        info.kind = "wordpiece"
    return info


# ---------------------------------------------------------------- detokenize

_BYTE_ENCODER = None


def _byte_decoder():
    """Inverse of gpt2 bytes_to_unicode (symbol -> byte)."""
    global _BYTE_ENCODER
    if _BYTE_ENCODER is None:
        from gguf.vocab import bytes_to_unicode
        enc = bytes_to_unicode()  # int -> str
        _BYTE_ENCODER = {v: k for k, v in enc.items()}
    return _BYTE_ENCODER


def detokenize(info: TokenizerInfo, ids: list[int]) -> str:
    """Decode token ids to text (reverses gpt2 byte-level encoding)."""
    if info.kind == "wordpiece":
        pieces = []
        for i in ids:
            if 0 <= i < len(info.tokens):
                t = info.tokens[i]
                if t.startswith(info.subword_prefix) and pieces:
                    pieces[-1] += t[len(info.subword_prefix):]
                else:
                    pieces.append(t)
        return "".join(pieces)

    text = "".join(info.tokens[i] for i in ids if 0 <= i < len(info.tokens))
    # Ġ (space) -> actual space; then byte-symbol -> byte -> utf-8
    text = text.replace("\u0120", " ")
    dec = _byte_decoder()
    out = bytearray()
    for ch in text:
        if ch in dec:
            out.append(dec[ch])
        else:
            out.extend(ch.encode("utf-8", errors="replace"))
    return out.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- encode

def _gpt2_byte_encode(text: str) -> list[str]:
    """Encode utf-8 bytes to gpt2 byte-level symbols."""
    from gguf.vocab import bytes_to_unicode
    enc = bytes_to_unicode()
    return [enc[b] for b in text.encode("utf-8")]


class BpeEncoder:
    def __init__(self, info: TokenizerInfo):
        self.info = info
        self.token_set = set(info.tokens)
        self.rank: dict[tuple[str, str], int] = {}
        for i, (a, b) in enumerate(info.merges):
            self.rank.setdefault((a, b), i)
        self._index: dict[str, int] = {t: i for i, t in enumerate(info.tokens)}

    def _merge(self, symbols: list[str]) -> list[str]:
        while len(symbols) > 1:
            best, best_rank = None, float("inf")
            for i in range(len(symbols) - 1):
                r = self.rank.get((symbols[i], symbols[i + 1]))
                if r is not None and r < best_rank:
                    best, best_rank = (symbols[i], symbols[i + 1]), r
            if best is None:
                break
            out, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best:
                    out.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            symbols = out
        return symbols

    def encode(self, text: str) -> list[tuple[int, str]]:
        """Approximate BPE encode -> [(id, token_string)].

        Unknown symbols are greedily split into known tokens; unrecoverable
        characters get id -1.
        """
        results = []
        for piece in _PRETOK_RE.findall(text):
            symbols = self._merge(_gpt2_byte_encode(piece))
            for s in symbols:
                if s in self._index:
                    results.append((self._index[s], s))
                    continue
                rest, ok = s, True
                while rest:
                    for end in range(len(rest), 0, -1):
                        if rest[:end] in self._index:
                            results.append((self._index[rest[:end]], rest[:end]))
                            rest = rest[end:]
                            break
                    else:
                        results.append((-1, rest))
                        ok = False
                        break
                if not ok:
                    continue
        return results


class WordPieceEncoder:
    def __init__(self, info: TokenizerInfo):
        self.info = info
        self._index: dict[str, int] = {t: i for i, t in enumerate(info.tokens)}
        self.vocab = set(info.tokens)
        self.prefix = info.subword_prefix or "##"
        self.unk = info.unk_id

    def encode(self, text: str) -> list[tuple[int, str]]:
        out = []
        for word in re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE):
            start = 0
            while start < len(word):
                matched = None
                for end in range(len(word), start, -1):
                    sub = word[start:end]
                    candidate = sub if start == 0 else self.prefix + sub
                    if candidate in self.vocab:
                        matched = (end, candidate)
                        break
                if matched is None:
                    unk_tok = self.info.tokens[self.unk] if self.unk is not None else "<unk>"
                    out.append((self.unk if self.unk is not None else -1, unk_tok))
                    break
                start, cand = matched
                out.append((self._index.get(cand, -1), cand))
        return out


def encode(info: TokenizerInfo, text: str) -> list[tuple[int, str]]:
    if info.kind == "bpe":
        return BpeEncoder(info).encode(text)
    if info.kind == "wordpiece":
        return WordPieceEncoder(info).encode(text)
    raise ValueError(f"unsupported tokenizer kind: {info.kind}")