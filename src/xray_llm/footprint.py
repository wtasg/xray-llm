"""Runtime memory footprint estimator from GGUF metadata + tensor table.

Reports:
  - weight bytes (exact, on-disk/quantized) and an estimated dequantized
    (runtime) size
  - KV cache bytes per token (from head_count_kv * head_dim * layers * 2)
  - total footprint table across context lengths / batch sizes

Handles GQA (kv heads != q heads) and notes tied-embedding savings.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import core

# bytes per element for common KV cache dtypes
KV_DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "Q8_0": 1.0625}


@dataclass
class Footprint:
    weight_bytes_disk: int
    weight_bytes_dequant_est: int
    n_layers: int
    n_kv_heads: int | None
    head_dim: int | None
    kv_bytes_per_token: float
    tied_embedding: bool
    notes: list[str]


def _head_dim(reader) -> int | None:
    arch = core.architecture(reader)
    v = core.field_value(reader, f"{arch}.rope.dimension_count")
    if v is not None:
        return int(v)
    emb = core.field_value(reader, f"{arch}.embedding_length")
    hc = core.head_count(reader)
    if emb and hc:
        return int(emb) // int(hc)
    return None


def estimate(reader, kv_dtype="F16") -> Footprint:
    n_layers = core.layer_count(reader)
    n_kv = core.kv_head_count(reader)
    head_dim = _head_dim(reader)

    weight_disk = sum(int(t.n_bytes) for t in reader.tensors)

    # dequantized estimate: treat quantized tensors as their nominal type,
    # float tensors as-is. Use 2 bytes (F16) for quantized, actual for float.
    dequant_est = 0
    for t in reader.tensors:
        dtype = str(t.tensor_type.name)
        if dtype in ("F32",):
            dequant_est += t.n_elements * 4
        elif dtype in ("F16", "BF16"):
            dequant_est += t.n_elements * 2
        else:
            dequant_est += t.n_elements * 2  # assume runtime F16
    # token_embd counted once even if tied (no output.weight => tied)
    has_output = any(t.name == "output.weight" for t in reader.tensors)
    tied = not has_output

    notes = []
    if tied:
        notes.append("tied embeddings: lm_head shares token_embd (no extra weight)")
    if n_kv is not None and core.head_count(reader) and n_kv != core.head_count(reader):
        notes.append(f"GQA: {n_kv} kv heads vs {core.head_count(reader)} q heads "
                     "(KV cache sized by kv heads)")

    kv_per_token = 0.0
    if n_layers and n_kv and head_dim:
        bpe = KV_DTYPE_BYTES.get(kv_dtype, 2)
        kv_per_token = 2.0 * n_layers * n_kv * head_dim * bpe  # K and V

    return Footprint(weight_disk, dequant_est, n_layers, n_kv, head_dim,
                     kv_per_token, tied, notes)


def footprint_table(fp: Footprint, contexts, batch=1):
    """Return rows of (ctx, kv_bytes, total_bytes) for total = weight + batch*ctx*kv."""
    rows = []
    for ctx in contexts:
        kv = batch * ctx * fp.kv_bytes_per_token
        rows.append((ctx, kv, fp.weight_bytes_dequant_est + kv))
    return rows