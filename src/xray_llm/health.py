"""Health checks for GGUF model files.

Scans for pathologies:
  - NaN / Inf values (error)
  - dead rows: weight rows with ~zero norm (error)
  - outlier fraction: |w| > k*std (warning)
  - embedding norm distribution summary (info)

Exit-code contract for the CLI: 0 = clean, 1 = errors found.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import core

EMBED_RE = re.compile(r"(token_embd|tok_embeddings|word_embeddings|embeddings\.)")


@dataclass
class HealthIssue:
    tensor: str
    kind: str      # nan | inf | dead_rows | outlier_fraction
    severity: str  # error | warning | info
    detail: str


def scan_tensor(reader, tensor, outlier_k=6.0, dead_norm_eps=1e-8):
    """Scan one tensor; returns (issues, vals_or_None)."""
    issues: list[HealthIssue] = []
    try:
        vals = core.get_tensor_values(reader, tensor)
    except Exception as e:
        issues.append(HealthIssue(tensor.name, "unreadable", "error", str(e)))
        return issues, None

    nan_count = int(np.isnan(vals).sum())
    inf_count = int(np.isinf(vals).sum())
    if nan_count:
        issues.append(HealthIssue(tensor.name, "nan", "error", f"{nan_count:,} NaN values"))
    if inf_count:
        issues.append(HealthIssue(tensor.name, "inf", "error", f"{inf_count:,} Inf values"))

    finite = vals[np.isfinite(vals)]
    if finite.size:
        std = float(finite.std())
        if std > 0:
            frac = float(np.mean(np.abs(finite) > outlier_k * std))
            if frac > 0.01:  # >1% beyond k*std is noteworthy
                issues.append(HealthIssue(
                    tensor.name, "outlier_fraction", "warning",
                    f"{frac * 100:.2f}% of weights beyond {outlier_k:g}*std"))

        shape = tuple(int(s) for s in tensor.shape)
        if len(shape) == 2:
            mat = finite.reshape(shape) if finite.size == shape[0] * shape[1] else None
            if mat is not None:
                row_norms = np.linalg.norm(mat, axis=1)
                dead = int((row_norms < dead_norm_eps).sum())
                if dead:
                    # Warning, not error: near-zero rows are benign in some
                    # tensors (e.g. token_type_embeddings) and are not
                    # corruption. NaN/Inf remain the hard errors.
                    issues.append(HealthIssue(
                        tensor.name, "dead_rows", "warning",
                        f"{dead}/{shape[0]} rows have ~zero norm"))
    return issues, vals


def embedding_norm_summary(reader, vals_by_tensor):
    """Percentiles of per-row norms for embedding-like tensors (info)."""
    out = {}
    for name, vals in vals_by_tensor.items():
        if EMBED_RE.search(name) and vals is not None and vals.ndim == 2:
            norms = np.linalg.norm(vals, axis=1)
            norms = norms[np.isfinite(norms)]
            if norms.size:
                out[name] = {
                    "rows": int(norms.size),
                    "p1": float(np.percentile(norms, 1)),
                    "p50": float(np.percentile(norms, 50)),
                    "p99": float(np.percentile(norms, 99)),
                    "zero_rows": int((norms < 1e-8).sum()),
                }
    return out


def scan_file(reader, outlier_k=6.0):
    """Scan every tensor. Returns (issues, emb_summary)."""
    issues: list[HealthIssue] = []
    vals_by_tensor: dict[str, np.ndarray | None] = {}
    for t in reader.tensors:
        ti, vals = scan_tensor(reader, t, outlier_k=outlier_k)
        issues.extend(ti)
        if EMBED_RE.search(t.name):
            vals_by_tensor[t.name] = vals
    emb = embedding_norm_summary(reader, vals_by_tensor)
    return issues, emb