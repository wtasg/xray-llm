#!/usr/bin/env python3
"""Generate a small synthetic BROKEN F32 GGUF for health-check testing.

Contains: a NaN tensor, an Inf tensor, a weight matrix with dead rows,
and one clean tensor. Used to verify `xray health` detection.

Writes models/broken-f32.gguf (gitignored). Dry-run by default;
--execute to write.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from gguf import GGUFWriter

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "models" / "broken-f32.gguf"


def build(path: Path) -> None:
    rng = np.random.default_rng(42)
    w = GGUFWriter(str(path), arch="llama")
    w.add_name("broken-test")

    clean = rng.standard_normal((64, 64)).astype(np.float32)
    with_nan = clean.copy(); with_nan[3, 7] = np.nan; with_nan[10, 10] = np.nan
    with_inf = clean.copy(); with_inf[5, 5] = np.inf
    dead = clean.copy(); dead[17, :] = 0.0; dead[42, :] = 0.0

    w.add_tensor("blk.0.attn_q.weight", clean)
    w.add_tensor("blk.0.ffn_down.weight", with_nan)
    w.add_tensor("blk.0.ffn_up.weight", with_inf)
    w.add_tensor("blk.0.attn_v.weight", dead)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()  # writes tensor-info + tensor data
    w.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()

    print(f"would write {OUT} (F32, 4 tensors: clean/nan/inf/dead-rows)")
    if not args.execute:
        print("(dry-run; re-run with --execute)")
        return 0
    OUT.parent.mkdir(exist_ok=True)
    build(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())