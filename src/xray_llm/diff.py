"""Tensor-level diff between two GGUF files.

Answers "what changed between these two files?" — finetune drift,
quantization drift, surgery verification. Read-only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import core


@dataclass
class TensorDiff:
    name: str
    status: str  # same | changed | added | removed | incompatible
    shape_a: tuple = ()
    shape_b: tuple = ()
    type_a: str = ""
    type_b: str = ""
    max_abs_delta: float | None = None
    mean_abs_delta: float | None = None
    cosine: float | None = None
    frac_changed: float | None = None


def _values(reader, tensor):
    return core.get_tensor_values(reader, tensor)


def diff_files(path_a, path_b, pattern=None, eps=1e-6):
    """Compare two GGUF files tensor-by-tensor.

    Returns (diffs, meta) where meta has counts and arch info.
    """
    ra = core.open_gguf(path_a)
    rb = core.open_gguf(path_b)
    ta = {t.name: t for t in ra.tensors}
    tb = {t.name: t for t in rb.tensors}

    rx = re.compile(pattern) if pattern else None
    names_a, names_b = set(ta), set(tb)
    shared = sorted((names_a & names_b))
    if rx:
        shared = [n for n in shared if rx.search(n)]

    diffs: list[TensorDiff] = []
    for name in shared:
        a, b = ta[name], tb[name]
        shape_a = tuple(int(s) for s in a.shape)
        shape_b = tuple(int(s) for s in b.shape)
        d = TensorDiff(name=name, status="changed", shape_a=shape_a, shape_b=shape_b,
                       type_a=str(a.tensor_type.name), type_b=str(b.tensor_type.name))
        if shape_a != shape_b:
            d.status = "incompatible"
            diffs.append(d)
            continue
        va = np.asarray(_values(ra, a)).ravel()
        vb = np.asarray(_values(rb, b)).ravel()
        delta = va - vb
        d.max_abs_delta = float(np.abs(delta).max())
        d.mean_abs_delta = float(np.abs(delta).mean())
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        d.cosine = float(np.dot(va, vb) / (na * nb)) if na and nb else None
        d.frac_changed = float(np.mean(np.abs(delta) > eps))
        if d.max_abs_delta == 0.0:
            d.status = "same"
        diffs.append(d)

    for name in sorted(names_b - names_a):
        if rx and not rx.search(name):
            continue
        t = tb[name]
        diffs.append(TensorDiff(name=name, status="added",
                                shape_b=tuple(int(s) for s in t.shape),
                                type_b=str(t.tensor_type.name)))
    for name in sorted(names_a - names_b):
        if rx and not rx.search(name):
            continue
        t = ta[name]
        diffs.append(TensorDiff(name=name, status="removed",
                                shape_a=tuple(int(s) for s in t.shape),
                                type_a=str(t.tensor_type.name)))

    meta = {
        "file_a": str(path_a), "file_b": str(path_b),
        "arch_a": core.architecture(ra), "arch_b": core.architecture(rb),
        "count_a": len(ra.tensors), "count_b": len(rb.tensors),
        "n_shared": len([d for d in diffs if d.status in ("same", "changed", "incompatible")]),
        "n_same": sum(1 for d in diffs if d.status == "same"),
        "n_changed": sum(1 for d in diffs if d.status == "changed"),
        "n_incompatible": sum(1 for d in diffs if d.status == "incompatible"),
        "n_added": sum(1 for d in diffs if d.status == "added"),
        "n_removed": sum(1 for d in diffs if d.status == "removed"),
    }
    return diffs, meta


def layer_rollup(diffs):
    """Sum mean-abs-delta energy per transformer block (name-prefix parse)."""
    rx = re.compile(r"^(?:blk|blocks|layers|layer|encoder\.layer)\.(\d+)\.")
    per_layer: dict[int, float] = {}
    for d in diffs:
        m = rx.match(d.name)
        if m and d.mean_abs_delta is not None:
            per_layer[int(m.group(1))] = per_layer.get(int(m.group(1)), 0.0) + d.mean_abs_delta
    return per_layer