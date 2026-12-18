"""Core GGUF inspection primitives.

Everything here is read-only. Mutating operations (surgery) live elsewhere
and are gated behind explicit --execute in the CLI/scripts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, dequantize

# Tensor types that are stored as plain floats (no dequantization needed).
FLOAT_TYPES = {
    GGMLQuantizationType.F32,
    GGMLQuantizationType.F16,
    GGMLQuantizationType.BF16,
}

# Metadata keys we surface in `xray info`, in display order.
INFO_KEYS = [
    "general.name",
    "general.architecture",
    "general.file_type",
    "general.quantization_version",
    "general.alignment",
    "general.source.url",
    "general.license",
]

# Architecture-prefixed keys we try to surface (suffixes; prefix = <arch>.).
ARCH_KEYS = [
    "vocab_size",
    "context_length",
    "embedding_length",
    "block_count",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.layer_norm_rms_epsilon",
    "rope.freq_base",
    "rope.dimension_count",
    "expert_count",
    "expert_shared_count",
    "pooling_type",  # embedding models: 0=NONE 1=MEAN 2=CLS ...
]


def open_gguf(path: str | Path) -> GGUFReader:
    """Open a GGUF file. Raises ValueError if it is not a GGUF file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    reader = GGUFReader(str(p))
    return reader


def field_value(reader: GGUFReader, key: str) -> Any:
    """Return the decoded value of a metadata field, or None."""
    f = reader.get_field(key)
    if f is None:
        return None
    try:
        return f.contents()
    except Exception:
        return None


def architecture(reader: GGUFReader) -> str:
    return str(field_value(reader, "general.architecture") or "unknown")


def layer_count(reader: GGUFReader) -> int:
    arch = architecture(reader)
    for suffix in ("block_count", "layer_count"):
        v = field_value(reader, f"{arch}.{suffix}")
        if v is not None:
            return int(v)
    # Fallback: count blk.N tensors.
    idxs = {
        int(m.group(1))
        for t in reader.tensors
        if (m := re.match(r"(?:blk|blocks|layers|layer|encoder\.layer)\.(\d+)\.", t.name))
    }
    return (max(idxs) + 1) if idxs else 0


def head_count(reader: GGUFReader) -> int | None:
    v = field_value(reader, f"{architecture(reader)}.attention.head_count")
    return int(v) if v is not None else None


def kv_head_count(reader: GGUFReader) -> int | None:
    v = field_value(reader, f"{architecture(reader)}.attention.head_count_kv")
    return int(v) if v is not None else None


@dataclass
class TensorStat:
    name: str
    dtype: str
    shape: tuple[int, ...]
    n_elements: int
    n_bytes: int
    quantized: bool
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    l2: float | None = None


def get_tensor_values(reader: GGUFReader, tensor, dequant: bool = True) -> np.ndarray:
    """Return tensor data as a 1-D numpy array.

    Quantized tensors are dequantized to float32 when dequant=True.
    Plain float tensors are returned as float32 views/copies.
    """
    raw = np.asarray(tensor.data)
    if tensor.tensor_type in FLOAT_TYPES:
        if tensor.tensor_type == GGMLQuantizationType.F16:
            return raw.view(np.float16).astype(np.float32)
        if tensor.tensor_type == GGMLQuantizationType.BF16:
            # bf16 -> f32 via bit shift
            u = raw.view(np.uint16).astype(np.uint32) << 16
            return u.view(np.float32)
        return raw.view(np.float32).astype(np.float32, copy=True)
    if not dequant:
        raise ValueError(
            f"tensor {tensor.name!r} is quantized as {tensor.tensor_type.name}; "
            "dequantization required"
        )
    return dequantize(raw, tensor.tensor_type).astype(np.float32)


def tensor_stats(reader: GGUFReader, tensor, dequant: bool = True) -> TensorStat:
    st = TensorStat(
        name=tensor.name,
        dtype=str(tensor.tensor_type.name),
        shape=tuple(int(s) for s in tensor.shape),
        n_elements=int(tensor.n_elements),
        n_bytes=int(tensor.n_bytes),
        quantized=tensor.tensor_type not in FLOAT_TYPES,
    )
    try:
        vals = get_tensor_values(reader, tensor, dequant=dequant)
    except Exception:
        return st
    st.mean = float(vals.mean())
    st.std = float(vals.std())
    st.min = float(vals.min())
    st.max = float(vals.max())
    st.l2 = float(np.linalg.norm(vals))
    return st


def find_tensor(reader: GGUFReader, pattern: str):
    """Find tensors whose names match a regex; returns list of ReaderTensor."""
    rx = re.compile(pattern)
    return [t for t in reader.tensors if rx.search(t.name)]


def block_tensors(reader: GGUFReader, layer: int):
    """Return {role: ReaderTensor} for transformer block `layer`.

    Roles: q, k, v, o, ffn_up, ffn_gate, ffn_down, attn_norm, ffn_norm,
    plus any other tensors found in the block.
    """
    roles: dict[str, Any] = {}
    prefix_re = re.compile(
        rf"^(?:blk|blocks|layers|layer|encoder\.layer)\.{layer}\.(?P<role>.+?)(?:\.weight)?$"
    )
    role_map = {
        # llama / gpt-oss style
        "attn_q": "q", "attn_k": "k", "attn_v": "v", "attn_output": "o",
        "ffn_up": "ffn_up", "ffn_gate": "ffn_gate", "ffn_down": "ffn_down",
        "attn_norm": "attn_norm", "ffn_norm": "ffn_norm",
        "post_attention_layernorm": "ffn_norm",
        "input_layernorm": "attn_norm",
        # qwen3-style per-head QK norms
        "attn_q_norm": "q_norm", "attn_k_norm": "k_norm",
        # bert style
        "attention.self.query": "q", "attention.self.key": "k",
        "attention.self.value": "v", "attention.output.dense": "o",
        "intermediate.dense": "ffn_up", "output.dense": "ffn_down",
        "attention.output.LayerNorm": "attn_norm",
        "output.LayerNorm": "ffn_norm",
    }
    for t in reader.tensors:
        m = prefix_re.match(t.name)
        if not m:
            continue
        raw_role = m.group("role")
        role = role_map.get(raw_role, raw_role)
        roles[role] = t
    return roles


@dataclass
class HeadStat:
    index: int
    shape: tuple[int, ...]
    mean: float
    std: float
    l2: float


def infer_head_dim(reader: GGUFReader, roles: dict) -> int:
    """Infer head_dim from the k tensor shape, falling back to metadata."""
    k_t = roles.get("k")
    n_kv = kv_head_count(reader)
    if k_t is not None and n_kv:
        return int(k_t.shape[-1]) // n_kv
    n_head = head_count(reader)
    emb = field_value(reader, f"{architecture(reader)}.embedding_length")
    if emb and n_head:
        return int(emb) // n_head
    raise ValueError("cannot infer head_dim")


def head_stats(reader: GGUFReader, layer: int, proj: str = "q",
               n_heads: int | None = None) -> list[HeadStat]:
    """Per-head weight statistics for a projection of one block.

    proj is one of q/k/v/o. For q/k/v the output dim is split into
    (n_kv_heads * head_dim) or (n_heads * head_dim); for o the input dim
    is split by head. n_heads overrides metadata (useful for archs like
    bert that don't store head counts).
    """
    roles = block_tensors(reader, layer)
    if proj not in roles:
        raise KeyError(f"no {proj} tensor in block {layer}")
    t = roles[proj]
    vals = get_tensor_values(reader, t)

    n_head = n_heads or head_count(reader)
    n_kv = n_heads or kv_head_count(reader) or n_head
    if proj == "o":
        # o: [n_kv_heads*head_dim, n_embd]; split rows by kv head.
        if n_kv is None:
            raise ValueError("head_count_kv metadata missing")
        head_dim = infer_head_dim(reader, roles)
        n_embd = int(t.shape[-1])
        mat = vals.reshape(n_kv, head_dim, n_embd)
    else:
        # q/k/v: [n_embd, n_heads*head_dim] (llama convention, row-major).
        out_dim = int(t.shape[-1])
        n_heads = n_kv if proj in ("k", "v") else n_head
        if n_heads is None:
            raise ValueError("head_count metadata missing")
        head_dim = out_dim // n_heads
        # [n_embd, n_heads*head_dim] -> [n_heads, n_embd*head_dim]
        mat = vals.reshape(-1, n_heads, head_dim).transpose(1, 0, 2).reshape(n_heads, -1)

    out = []
    for i in range(mat.shape[0]):
        row = mat[i]
        out.append(HeadStat(i, tuple(row.shape), float(row.mean()), float(row.std()), float(np.linalg.norm(row))))
    return out


def human_bytes(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n} B"  # pragma: no cover