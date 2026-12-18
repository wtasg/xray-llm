"""Byte-patch surgery for GGUF files (Approach A).

Replaces a tensor's raw bytes in a COPY of the file. Requires the
replacement to have the same shape and dtype as the target (so the byte
size is identical); quantized targets are re-quantized from float input.

Hard rules:
  - the original file is NEVER modified; output is a new file
  - writing only happens under --execute (the CLI enforces this)
  - after writing, the result is verified: output parses, the target
    tensor changed, and every non-target tensor is byte-identical
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from gguf import quantize

from . import core


@dataclass
class SurgeryResult:
    src: str
    out: str
    tensor: str
    dtype: str
    shape: tuple
    n_bytes: int
    data_offset: int
    dry_run: bool = False
    wrote: bool = False
    checks: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def load_values(path: str | Path) -> np.ndarray:
    """Load replacement values from a .npy file as a contiguous float array."""
    arr = np.load(path)
    if arr.dtype not in (np.float32, np.float16, np.float64):
        raise ValueError(f"unsupported .npy dtype {arr.dtype}; expected float")
    return np.ascontiguousarray(arr.astype(np.float32))


def perturb_values(reader, tensor, sigma: float, seed: int = 0) -> np.ndarray:
    """Dequantize `tensor`, add Gaussian noise (std=sigma), return float32."""
    vals = core.get_tensor_values(reader, tensor)
    shape = tuple(int(s) for s in tensor.shape)
    vals = vals.reshape(shape)
    noise = np.random.default_rng(seed).normal(0.0, sigma, vals.shape).astype(np.float32)
    return np.ascontiguousarray(vals + noise)


def _find_tensor(reader, name: str):
    matches = [t for t in reader.tensors if t.name == name]
    if not matches:
        raise KeyError(f"tensor {name!r} not found in file")
    if len(matches) > 1:
        raise ValueError(f"tensor name {name!r} is ambiguous ({len(matches)} matches)")
    return matches[0]


def _target_bytes(tensor, values: np.ndarray) -> bytes:
    """Produce raw bytes for `values` at the tensor's original dtype.

    Raises ValueError if the shape doesn't match or the produced byte size
    differs from the tensor's n_bytes (byte-patch requires an exact fit).
    """
    shape = tuple(int(s) for s in tensor.shape)
    n_elem = int(tensor.n_elements)
    if values.size != n_elem:
        raise ValueError(
            f"element count mismatch: tensor has {n_elem} elements, "
            f"provided {values.size}")
    # quantize() depends only on the ravel order of its input, so normalize
    # to the tensor's logical shape (reshape preserves ravel order).
    vals = np.ascontiguousarray(values, dtype=np.float32).reshape(shape)
    q = quantize(vals, tensor.tensor_type)
    raw = np.ascontiguousarray(q).tobytes()
    if len(raw) != int(tensor.n_bytes):
        raise ValueError(
            f"byte size mismatch: produced {len(raw)} bytes but tensor has "
            f"{int(tensor.n_bytes)}; byte-patch requires the same dtype+shape")
    return raw


def _verify_patch(out_path, target_name: str, orig_reader) -> tuple[list[str], list[str]]:
    """Confirm the patched file parses, target changed, others byte-identical."""
    checks: list[str] = []
    errors: list[str] = []
    r2 = core.open_gguf(out_path)  # raises if unparseable
    checks.append(f"output parses with GGUFReader ({len(r2.tensors)} tensors)")
    if len(r2.tensors) != len(orig_reader.tensors):
        errors.append(f"tensor count changed: {len(orig_reader.tensors)} -> {len(r2.tensors)}")
        return checks, errors

    n_diff = 0
    n_same = 0
    target_changed = False
    for a, b in zip(orig_reader.tensors, r2.tensors):
        if a.name != b.name:
            errors.append(f"tensor order/name changed at {a.name!r} vs {b.name!r}")
            continue
        da, db = np.asarray(a.data), np.asarray(b.data)
        equal = da.shape == db.shape and np.array_equal(da, db)
        if a.name == target_name:
            target_changed = not equal
            if equal:
                errors.append(f"target tensor {target_name!r} is UNCHANGED (patch failed?)")
        elif not equal:
            errors.append(f"NON-TARGET tensor changed: {a.name!r}")
        else:
            n_same += 1
        if not equal:
            n_diff += 1
    checks.append(f"target tensor changed: {target_changed}")
    checks.append(f"{n_same} non-target tensor(s) byte-identical; {n_diff} tensor(s) differ total")
    return checks, errors


def replace_tensor(src, out, tensor_name: str, new_values: np.ndarray,
                   execute: bool = False, verify: bool = True) -> SurgeryResult:
    """Byte-patch `tensor_name` in a copy of `src`. Returns a SurgeryResult."""
    src, out = Path(src), Path(out)
    reader = core.open_gguf(src)
    if reader.byte_order == "S":
        raise ValueError("big-endian GGUF is not supported by byte-patch surgery (v1)")

    tensor = _find_tensor(reader, tensor_name)
    raw = _target_bytes(tensor, new_values)

    result = SurgeryResult(
        src=str(src), out=str(out), tensor=tensor.name,
        dtype=str(tensor.tensor_type.name),
        shape=tuple(int(s) for s in tensor.shape),
        n_bytes=int(tensor.n_bytes), data_offset=int(tensor.data_offset),
        dry_run=not execute,
    )
    if not execute:
        return result

    # copy then patch the exact byte range; original untouched
    shutil.copyfile(src, out)
    with open(out, "r+b") as f:
        f.seek(int(tensor.data_offset))
        f.write(raw)
    result.wrote = True

    if verify:
        checks, errors = _verify_patch(out, tensor.name, reader)
        result.checks = checks
        result.errors = errors
    return result