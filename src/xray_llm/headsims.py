"""Head similarity analysis (weights-only view).

Pairwise cosine similarity between attention head weight vectors within
a layer — reveals redundancy and specialization structure without
running inference.
"""

from __future__ import annotations

import numpy as np

from . import core


def head_matrices(reader, layer: int, proj: str = "q") -> np.ndarray:
    """Return (n_heads, head_weight_dim) matrix of per-head weight vectors.

    q: [n_embd, n_heads*head_dim]      -> n_heads rows
    k/v: [n_embd, n_kv*head_dim]       -> n_kv rows
    o: [n_kv*head_dim, n_embd]         -> n_kv rows
    """
    roles = core.block_tensors(reader, layer)
    if proj not in roles:
        raise KeyError(f"no {proj} tensor in block {layer}")
    t = roles[proj]
    vals = core.get_tensor_values(reader, t)

    n_head = core.head_count(reader)
    n_kv = core.kv_head_count(reader) or n_head

    if proj == "o":
        if n_kv is None:
            raise ValueError("head_count_kv metadata missing")
        head_dim = core.infer_head_dim(reader, roles)
        n_embd = int(t.shape[-1])
        return vals.reshape(n_kv, head_dim, n_embd).reshape(n_kv, -1)

    out_dim = int(t.shape[-1])
    n_heads = n_kv if proj in ("k", "v") else n_head
    if n_heads is None:
        raise ValueError("head_count metadata missing")
    head_dim = out_dim // n_heads
    n_embd = vals.size // out_dim
    # [n_embd, n_heads, head_dim] -> per head: [n_embd, head_dim] flattened
    return vals.reshape(n_embd, n_heads, head_dim).transpose(1, 0, 2).reshape(n_heads, -1)


def cosine_matrix(mats: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mats, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = mats / norms
    return unit @ unit.T


def extreme_pairs(sim: np.ndarray, top: int = 5):
    """(most_similar, most_dissimilar) pairs excluding the diagonal."""
    n = sim.shape[0]
    iu = np.triu_indices(n, k=1)
    vals = sim[iu]
    order = np.argsort(vals)
    most_sim = [(int(iu[0][j]), int(iu[1][j]), float(vals[j])) for j in order[-top:][::-1]]
    most_diff = [(int(iu[0][j]), int(iu[1][j]), float(vals[j])) for j in order[:top]]
    return most_sim, most_diff


def plot_similarity(sim: np.ndarray, title: str, out, dpi=150):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    n = sim.shape[0]
    fig, ax = plt.subplots(figsize=(max(5, 0.5 * n + 2), max(4.5, 0.45 * n + 1.5)))
    im = ax.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    if n <= 20:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center",
                        fontsize=6, color="black" if abs(sim[i, j]) < 0.6 else "white")
    ax.set_xlabel("head")
    ax.set_ylabel("head")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="cosine similarity")
    out = Path(out)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out