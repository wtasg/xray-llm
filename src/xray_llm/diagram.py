"""Matplotlib-based visualizations for GGUF models.

Two views:
  - draw_architecture(): full model map — embedding, stacked layer blocks
    (with q/k/v/o, norms, ffn sub-boxes), output head.
  - draw_heads(): per-head weight-norm grid for one layer.

All functions save to a file; they never mutate the model.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from . import core

# Fill colors by tensor role.
ROLE_COLORS = {
    "q": "#7fb3d5", "k": "#7fb3d5", "v": "#7fb3d5", "o": "#5499c7",
    "ffn_up": "#f5b041", "ffn_gate": "#f5b041", "ffn_down": "#e59866",
    "attn_norm": "#d5d8dc", "ffn_norm": "#d5d8dc",
    "q_norm": "#aab7b8", "k_norm": "#aab7b8",
    "embed": "#c39bd3", "out": "#c39bd3", "norm": "#d5d8dc",
}

# Hatch pattern by dtype: solid = plain float, hatched = quantized.
QUANT_HATCH = {"F32": None, "F16": None, "BF16": None}


def _shape_str(shape) -> str:
    return "x".join(str(s) for s in shape)


def _box(ax, x, y, w, h, color, label, sublabel="", hatch=None, fs=7):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.02",
        facecolor=color, edgecolor="#2c3e50", linewidth=0.8,
        hatch=hatch, alpha=0.95,
    )
    ax.add_patch(patch)
    if label:
        ax.text(x + w / 2, y + h / 2 + (0.012 if sublabel else 0), label,
                ha="center", va="center", fontsize=fs, fontweight="bold",
                color="#1b2631", zorder=5)
    if sublabel:
        ax.text(x + w / 2, y + h / 2 - 0.028, sublabel,
                ha="center", va="center", fontsize=fs - 2.2,
                color="#2c3e50", zorder=5)


def _draw_block(ax, x, y, w, h, roles, title):
    """Draw one transformer block glyph at (x, y) with size (w, h)."""
    _box(ax, x, y, w, h, "#fdfefe", "", fs=8)
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="center",
            fontsize=8, fontweight="bold", color="#2c3e50")

    # Layout rows (fractions of block height, top to bottom):
    #   attn_norm | q k v (o) | q_norm/k_norm | ffn_norm | gate up down
    inner_x, inner_w = x + 0.03, w - 0.06
    row_h = 0.085
    gap = 0.018
    top = y + h - 0.09

    def row(ytop, items, fs=6.5):
        n = len(items)
        if n == 0:
            return ytop
        bw = (inner_w - gap * (n - 1)) / n
        for i, (role, tensor) in enumerate(items):
            bx = inner_x + i * (bw + gap)
            color = ROLE_COLORS.get(role, "#eaecee")
            hatch = None
            dtype = ""
            shape = ""
            if tensor is not None:
                dtype = str(tensor.tensor_type.name)
                shape = _shape_str(tensor.shape)
                hatch = None if dtype in ("F32", "F16", "BF16") else "///"
            sub = f"{dtype} {shape}" if shape else ""
            _box(ax, bx, ytop - row_h, bw, row_h, color, role, sub, hatch=hatch, fs=fs)
        return ytop - row_h - gap

    def get(role):
        return roles.get(role)

    ycur = top
    ycur = row(ycur, [("attn_norm", get("attn_norm"))])
    attn_items = [(r, get(r)) for r in ("q", "k", "v") if r in roles]
    if "o" in roles:
        attn_items.append(("o", get("o")))
    ycur = row(ycur, attn_items)
    norm_items = [(r, get(r)) for r in ("q_norm", "k_norm") if r in roles]
    if norm_items:
        ycur = row(ycur, norm_items, fs=5.5)
    ycur = row(ycur, [("ffn_norm", get("ffn_norm"))])
    ffn_items = [(r, get(r)) for r in ("ffn_gate", "ffn_up", "ffn_down") if r in roles]
    row(ycur, ffn_items)


CHIP_ROLES = ["attn_norm", "q", "k", "v", "o", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"]


def _find_tensor(reader, *names):
    return next((t for t in reader.tensors if t.name in names), None)


def _header(ax, reader, name, arch, n_layers, title_extra=""):
    ax.text(0.5, 0.985, f"{name}  ({arch})", ha="center", fontsize=13,
            fontweight="bold")
    heads_q, heads_kv = core.head_count(reader), core.kv_head_count(reader)
    sub = f"{n_layers} layers"
    if heads_q:
        sub += f", {heads_q} heads" + (
            f" (GQA {heads_kv} kv)" if heads_kv and heads_kv != heads_q else "")
    if title_extra:
        sub += f" — {title_extra}"
    ax.text(0.5, 0.962, sub, ha="center", fontsize=9, color="#566573")


def _legend(ax, y=0.02):
    legend_items = [
        ("attention (q/k/v/o)", ROLE_COLORS["q"]),
        ("ffn (gate/up/down)", ROLE_COLORS["ffn_up"]),
        ("norms", ROLE_COLORS["attn_norm"]),
        ("embeddings / head", ROLE_COLORS["embed"]),
    ]
    lx = 0.02
    for i, (label, color) in enumerate(legend_items):
        _box(ax, lx, y - i * 0.03, 0.025, 0.022, color, "", fs=6)
        ax.text(lx + 0.035, y - i * 0.03 + 0.011, label, fontsize=7.5, va="center")
    ax.text(lx, y - len(legend_items) * 0.03 - 0.008,
            "hatched = quantized", fontsize=7, style="italic", color="#566573")


def _draw_chip(ax, x, y, w, h, roles, title):
    """Compact layer chip: title + one color cell per role."""
    _box(ax, x, y, w, h, "#fdfefe", "", fs=8)
    ax.text(x + 0.012, y + h - 0.016, title, ha="left", va="center",
            fontsize=7.5, fontweight="bold", color="#2c3e50")
    present = [r for r in CHIP_ROLES if r in roles]
    if not present:
        return
    n = len(present)
    pad = 0.012
    cw = (w - 2 * pad) / n
    ch = h - 0.045
    for i, role in enumerate(present):
        t = roles[role]
        dtype = str(t.tensor_type.name)
        hatch = None if dtype in ("F32", "F16", "BF16") else "///"
        _box(ax, x + pad + i * cw, y + pad * 0.6, cw - 0.004, ch,
             ROLE_COLORS.get(role, "#eaecee"), "", hatch=hatch, fs=5)


def draw_architecture(path, out, title_extra="", dpi=150, layer=None, reader=None):
    """Render an architecture diagram to `out` (png/svg).

    layer=None: overview — embedding, grid of compact layer chips, output.
    layer=N:    detail — one full block glyph with every tensor box.

    reader: optional already-opened GGUFReader (avoids re-parsing the
    file; callers that hold one, e.g. report, should pass it).
    """
    if reader is None:
        reader = core.open_gguf(path)
    arch = core.architecture(reader)
    n_layers = core.layer_count(reader)
    name = core.field_value(reader, "general.name") or Path(path).name

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _header(ax, reader, name, arch, n_layers, title_extra)

    emb = _find_tensor(reader, "token_embd.weight", "tok_embeddings.weight",
                       "embeddings.word_embeddings.weight")
    onorm = _find_tensor(reader, "output_norm.weight", "norm.weight")
    ohead = _find_tensor(reader, "output.weight")

    if layer is not None:
        # --- detail view: one big block + context ---
        roles = core.block_tensors(reader, layer)
        if not roles:
            raise ValueError(f"no tensors found in layer {layer}")
        _box(ax, 0.3, 0.83, 0.4, 0.06, ROLE_COLORS["embed"],
             f"embeddings {_shape_str(emb.shape)}" if emb else "embeddings",
             str(emb.tensor_type.name) if emb else "", fs=8)
        ax.annotate("", xy=(0.5, 0.79), xytext=(0.5, 0.83),
                    arrowprops=dict(arrowstyle="->", color="#2c3e50"))
        _draw_block(ax, 0.2, 0.16, 0.6, 0.63, roles, f"layer {layer} (detail)")
        ax.annotate("", xy=(0.5, 0.13), xytext=(0.5, 0.16),
                    arrowprops=dict(arrowstyle="->", color="#2c3e50"))
        if onorm is not None:
            _box(ax, 0.35, 0.075, 0.3, 0.05, ROLE_COLORS["norm"],
                 f"output_norm {_shape_str(onorm.shape)}",
                 str(onorm.tensor_type.name), fs=7.5)
        ax.annotate("", xy=(0.5, 0.045), xytext=(0.5, 0.075),
                    arrowprops=dict(arrowstyle="->", color="#2c3e50"))
        if ohead is not None:
            _box(ax, 0.3, 0.0, 0.4, 0.04, ROLE_COLORS["out"],
                 f"lm_head {_shape_str(ohead.shape)}",
                 str(ohead.tensor_type.name), fs=8)
        elif emb is not None:
            ax.text(0.5, 0.02, "lm_head: tied to embeddings", ha="center",
                    fontsize=8, style="italic", color="#566573")
        _legend(ax, y=0.9)
    else:
        # --- overview: grid of compact chips ---
        n_cols = min(6, n_layers) if n_layers else 1
        n_rows = math.ceil(n_layers / n_cols) if n_layers else 0
        chip_w, chip_h = 0.155, 0.075
        gap_x, gap_y = 0.012, 0.022
        grid_w = n_cols * chip_w + (n_cols - 1) * gap_x
        x0 = (1 - grid_w) / 2
        grid_top = 0.86
        fig_w = max(8, grid_w * 16)
        fig_h = max(4.5, n_rows * (chip_h + gap_y) * 9 + 2.6)
        fig.set_size_inches(fig_w, fig_h)

        if emb is not None:
            _box(ax, 0.32, grid_top - 0.01, 0.36, 0.055, ROLE_COLORS["embed"],
                 f"embeddings {_shape_str(emb.shape)}",
                 str(emb.tensor_type.name), fs=8)
            grid_top -= 0.075

        for i in range(n_layers):
            roles = core.block_tensors(reader, i)
            cx = x0 + (i % n_cols) * (chip_w + gap_x)
            cy = grid_top - (i // n_cols + 1) * (chip_h + gap_y) + gap_y
            _draw_chip(ax, cx, cy, chip_w, chip_h, roles, f"layer {i}")

        grid_bottom = grid_top - n_rows * (chip_h + gap_y)
        out_y = grid_bottom - 0.02
        if onorm is not None:
            _box(ax, 0.37, out_y - 0.05, 0.26, 0.05, ROLE_COLORS["norm"],
                 f"output_norm {_shape_str(onorm.shape)}",
                 str(onorm.tensor_type.name), fs=7.5)
            out_y -= 0.068
        if ohead is not None:
            _box(ax, 0.32, out_y - 0.055, 0.36, 0.055, ROLE_COLORS["out"],
                 f"lm_head {_shape_str(ohead.shape)}",
                 str(ohead.tensor_type.name), fs=8)
        elif emb is not None:
            ax.text(0.5, out_y - 0.03, "lm_head: tied to embeddings",
                    ha="center", fontsize=8, style="italic", color="#566573")
        _legend(ax, y=0.09)

    out = Path(out)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def draw_heads(path, layer, out, dpi=150, reader=None):
    """Per-head weight-L2 heatmap for one layer: rows = q/k/v/o.

    reader: optional already-opened GGUFReader (see draw_architecture).
    """
    if reader is None:
        reader = core.open_gguf(path)
    arch = core.architecture(reader)
    name = core.field_value(reader, "general.name") or Path(path).name

    projs = ["q", "k", "v", "o"]
    rows = []  # (proj, [HeadStat])
    for p in projs:
        try:
            rows.append((p, core.head_stats(reader, layer, p)))
        except (KeyError, ValueError):
            continue
    if not rows:
        raise ValueError(f"no attention projections found in layer {layer}")

    n_cols = max(len(hs) for _, hs in rows)
    fig_h = 0.9 * len(rows) + 1.2
    fig_w = 0.75 * n_cols + 2.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    all_l2 = [h.l2 for _, hs in rows for h in hs]
    vmin, vmax = min(all_l2), max(all_l2)

    for r, (proj, hs) in enumerate(rows):
        y = len(rows) - 1 - r
        ax.text(-0.6, y + 0.5, proj, ha="right", va="center",
                fontsize=12, fontweight="bold")
        for h in hs:
            norm = (h.l2 - vmin) / (vmax - vmin) if vmax > vmin else 0.5
            color = plt.cm.YlOrRd(0.15 + 0.8 * norm)
            ax.add_patch(plt.Rectangle((h.index, y), 0.92, 0.92,
                                       facecolor=color, edgecolor="#2c3e50",
                                       linewidth=0.6))
            ax.text(h.index + 0.46, y + 0.5, f"{h.l2:.1f}",
                    ha="center", va="center", fontsize=7,
                    color="black" if norm < 0.6 else "white")
        # pad missing cells (e.g. o has fewer heads under GQA)
        for i in range(len(hs), n_cols):
            ax.add_patch(plt.Rectangle((i, y), 0.92, 0.92,
                                       facecolor="#f2f3f4", edgecolor="#d5d8dc",
                                       linewidth=0.6, hatch="///"))

    ax.set_xlim(-1.2, n_cols)
    ax.set_ylim(-0.2, len(rows))
    ax.set_xticks([i + 0.46 for i in range(n_cols)])
    ax.set_xticklabels([str(i) for i in range(n_cols)], fontsize=8)
    ax.set_yticks([])
    ax.set_xlabel("head index", fontsize=9)
    ax.set_title(f"{name} ({arch}) — layer {layer} head weight L2 norms "
                 f"(min {vmin:.1f}, max {vmax:.1f})", fontsize=11)
    ax.axis("off")

    out = Path(out)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out