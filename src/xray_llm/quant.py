"""Quantization audit for GGUF files.

Reports per-tensor quant type, bits-per-weight (from actual n_bytes vs
element count), type histograms, and flags quantized tensors whose
dequantized weight distribution has extreme outliers (precision-loss
hotspots).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import core

FLOAT_TYPES = {"F32", "F16", "BF16"}


@dataclass
class QuantRow:
    name: str
    dtype: str
    n_elements: int
    n_bytes: int
    bpw: float          # bits per weight (actual)
    quantized: bool
    # outlier diagnostics (dequantized), None for float tensors
    std: float | None = None
    max_abs_over_std: float | None = None  # max|w| / std
    kurtosis: float | None = None


def bits_per_weight(tensor) -> float:
    if tensor.n_elements == 0:
        return 0.0
    return tensor.n_bytes * 8.0 / tensor.n_elements


# chunk size for the chunked outlier diagnostics: 4M float32 elements
# (~16 MiB) per temporary — keeps memory flat on big tensors.
_DIAG_CHUNK = 1 << 22


def _outlier_diag(reader, tensor):
    """Dequantize and compute std, max|w|/std, excess kurtosis.

    Computed in chunks with float64 accumulators. Values match the naive
    full-array formulation (same statistics), but avoids the multi-hundred
    MiB temporaries (abs(z), z**4, ...) that dominate runtime on large
    tensors like token_embd (155M elements).
    """
    try:
        vals = core.get_tensor_values(reader, tensor)
    except Exception:
        return None, None, None
    if vals.size == 0:
        return None, None, None
    v = vals.ravel()
    n = v.size

    # pass 1: sum, sum of squares, max|x|
    s = s2 = mx = 0.0
    for i in range(0, n, _DIAG_CHUNK):
        c = v[i:i + _DIAG_CHUNK]
        s += float(c.sum(dtype=np.float64))
        s2 += float((c * c).sum(dtype=np.float64))
        a = float(np.abs(c).max())
        if a > mx:
            mx = a
    mean = s / n
    var = s2 / n - mean * mean
    if var < 0.0:
        var = 0.0
    std = math.sqrt(var)
    if std == 0.0:
        return 0.0, float("inf"), 0.0
    max_over_std = mx / std

    # pass 2: excess kurtosis  E[((x - mean) / std)^4] - 3
    acc = 0.0
    inv_std = 1.0 / std
    for i in range(0, n, _DIAG_CHUNK):
        c = v[i:i + _DIAG_CHUNK]
        z = (c - mean) * inv_std
        t = z * z
        acc += float((t * t).sum(dtype=np.float64))
    kurt = acc / n - 3.0
    return std, max_over_std, kurt


def quant_rows(reader, outlier_kurtosis_threshold=15.0, outlier_std_ratio=30.0):
    """Return (rows, flags). flags lists hotspot tensor names."""
    rows: list[QuantRow] = []
    flags: list[str] = []
    for t in reader.tensors:
        dtype = str(t.tensor_type.name)
        quantized = dtype not in FLOAT_TYPES
        row = QuantRow(
            name=t.name, dtype=dtype, n_elements=int(t.n_elements),
            n_bytes=int(t.n_bytes), bpw=bits_per_weight(t), quantized=quantized,
        )
        if quantized:
            std, ratio, kurt = _outlier_diag(reader, t)
            row.std, row.max_abs_over_std, row.kurtosis = std, ratio, kurt
            hot = (ratio is not None and ratio >= outlier_std_ratio) or \
                  (kurt is not None and kurt >= outlier_kurtosis_threshold)
            if hot:
                flags.append(t.name)
        rows.append(row)
    return rows, flags


def summarize(reader, rows):
    """Overall + per-type histogram + per-layer bpw rollup."""
    total_bytes = sum(r.n_bytes for r in rows)
    total_elements = sum(r.n_elements for r in rows)
    overall_bpw = total_bytes * 8.0 / total_elements if total_elements else 0.0

    hist: dict[str, dict] = {}
    for r in rows:
        h = hist.setdefault(r.dtype, {"count": 0, "bytes": 0, "elements": 0})
        h["count"] += 1
        h["bytes"] += r.n_bytes
        h["elements"] += r.n_elements

    float_tensors = [r.name for r in rows if not r.quantized]
    return {
        "total_bytes": total_bytes,
        "total_elements": total_elements,
        "overall_bpw": overall_bpw,
        "histogram": hist,
        "float_tensors": float_tensors,
    }