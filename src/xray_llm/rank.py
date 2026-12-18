"""SVD-based rank analysis for GGUF tensors.

Uses randomized (Halko) SVD so big tensors stay cheap. Reports:
  - stable rank: ||W||_F^2 / sigma_max^2   (exact numerator)
  - effective rank: entropy of the normalized sigma^2 spectrum
  - energy capture: #components for 90%/99% of (captured) energy

Truncated spectra mean effective-rank / energy numbers are approximations
for tensors with rank > k; sigma_max and Frobenius norm are near-exact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import core


@dataclass
class RankStat:
    name: str
    dtype: str
    shape: tuple
    sigma_max: float
    stable_rank: float
    eff_rank: float
    n90: int
    n99: int
    k_used: int


def randomized_singular_values(A: np.ndarray, k: int, oversampling: int = 10,
                               seed: int = 0) -> np.ndarray:
    """Approximate top-k singular values of 2-D A (descending)."""
    m, n = A.shape
    l = min(k + oversampling, min(m, n))
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n, l))
    y = A @ omega
    q, _ = np.linalg.qr(y)
    b = q.T @ A
    _, s, _ = np.linalg.svd(b, full_matrices=False)
    return s[:k]


def rank_stats(reader, tensor, k: int = 128) -> RankStat | None:
    """Rank statistics for one 2-D tensor; None if not 2-D."""
    if len(tensor.shape) != 2:
        return None
    A = core.get_tensor_values(reader, tensor)
    shape = tuple(int(s) for s in tensor.shape)
    A = A.reshape(shape)
    k = min(k, min(shape))

    s = randomized_singular_values(A, k)
    s2 = s ** 2
    fro2 = float((A ** 2).sum())  # exact: sum of ALL singular values^2
    sigma_max = float(s[0])

    stable_rank = fro2 / (sigma_max ** 2) if sigma_max > 0 else float("nan")

    p = s2 / s2.sum()
    p = p[p > 0]
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))

    cum = np.cumsum(s2) / s2.sum()
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    n99 = int(np.searchsorted(cum, 0.99) + 1)

    return RankStat(tensor.name, str(tensor.tensor_type.name), shape,
                    sigma_max, stable_rank, eff_rank, n90, n99, k)


def select_tensors(reader, pattern=None, layer=None):
    if layer is not None:
        return [t for t in core.block_tensors(reader, layer).values()
                if len(t.shape) == 2]
    if pattern:
        rx = re.compile(pattern)
        return [t for t in reader.tensors
                if rx.search(t.name) and len(t.shape) == 2]
    return [t for t in reader.tensors if len(t.shape) == 2]


def plot_spectrum(reader, tensor, out, dpi=150):
    """Log-log singular value spectrum plot for one tensor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A = core.get_tensor_values(reader, tensor).reshape(tuple(int(s) for s in tensor.shape))
    k = min(256, min(A.shape))
    s = randomized_singular_values(A, k)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(np.arange(1, len(s) + 1), s, marker=".", lw=1)
    ax.set_xlabel("singular value index")
    ax.set_ylabel("sigma (log scale)")
    ax.set_title(f"{tensor.name}  {tuple(int(x) for x in tensor.shape)}  "
                 f"({tensor.tensor_type.name})")
    ax.grid(True, alpha=0.3)
    from pathlib import Path
    out = Path(out)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out