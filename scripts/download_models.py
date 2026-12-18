#!/usr/bin/env python3
"""Download small test models for xray-llm development.

Conventions:
  - dry-run by default; mutations only under --execute
  - downloads go to <file>.part, sha256-verified against the HF API
    (cross-checked with a pinned registry) before being moved into place

Usage:
  python scripts/download_models.py                 # dry-run: show plan
  python scripts/download_models.py --execute       # actually download
  python scripts/download_models.py --only minilm-f16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

HF_API_TREE = "https://huggingface.co/api/models/{repo}/tree/main?recursive=true"

# Pinned registry: name -> (repo, filename, sha256).
# sha256 values captured from the HF API (LFS oids) on 2026-12-17.
MODELS = {
    "minilm-f16": (
        "prithivida/all-MiniLM-L6-v2-gguf",
        "all-MiniLM-L6-v2-f16.gguf",
        "fce0fa2bf56ec009fd9b4e775f3119e2c568f257e02972f6e1c3afa7db7ded75",
    ),
    "minilm-q4_0": (
        "prithivida/all-MiniLM-L6-v2-gguf",
        "all-MiniLM-L6-v2-q4_0.gguf",
        "11482d852bcc1e80319db38ff9cc06f8cfd55a195c3b82d14c30e88cba302fbe",
    ),
    "qwen3-0.6b-q8_0": (
        "Qwen/Qwen3-0.6B-GGUF",
        "Qwen3-0.6B-Q8_0.gguf",
        "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
    ),
    "smollm2-135m-q4_k_m": (
        "bartowski/SmolLM2-135M-Instruct-GGUF",
        "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
    ),
}


def fetch_remote_oid(repo: str, filename: str) -> tuple[str | None, int | None]:
    """Query the HF API for the file's LFS sha256 and size."""
    url = HF_API_TREE.format(repo=repo)
    with urllib.request.urlopen(url, timeout=30) as resp:
        entries = json.load(resp)
    for e in entries:
        if e.get("path") == filename:
            lfs = e.get("lfs") or {}
            return lfs.get("oid"), e.get("size")
    raise FileNotFoundError(f"{filename} not found in {repo}")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "xray-llm-dev/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", help="actually download (default: dry-run)")
    ap.add_argument("--only", nargs="*", help="subset of model names to process")
    args = ap.parse_args()

    names = args.only or list(MODELS)
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        print(f"unknown model(s): {unknown}; known: {list(MODELS)}", file=sys.stderr)
        return 1

    MODELS_DIR.mkdir(exist_ok=True)
    rc = 0
    for name in names:
        repo, filename, pinned_sha = MODELS[name]
        dest = MODELS_DIR / filename
        part = dest.with_suffix(dest.suffix + ".part")

        print(f"\n=== {name} ===")
        print(f"  repo:     {repo}")
        print(f"  file:     {filename}")
        print(f"  dest:     {dest}")
        print(f"  pinned:   sha256:{pinned_sha[:16]}...")

        # Cross-check pinned sha against the live HF API.
        try:
            remote_oid, remote_size = fetch_remote_oid(repo, filename)
        except Exception as e:
            print(f"  WARN: could not reach HF API ({e}); using pinned sha only", file=sys.stderr)
            remote_oid, remote_size = pinned_sha, None
        if remote_oid and remote_oid != pinned_sha:
            print(f"  ERROR: upstream sha256 {remote_oid} != pinned {pinned_sha}; "
                  "model file changed upstream. Refusing.", file=sys.stderr)
            rc = 1
            continue
        if remote_size:
            print(f"  upstream: {remote_size:,} bytes, sha256 verified against API")

        if dest.exists():
            existing = sha256_of(dest)
            if existing == pinned_sha:
                print("  already present and verified; skipping")
                continue
            print(f"  ERROR: existing file has wrong sha256 ({existing[:16]}...); "
                  "delete it and re-run with --execute", file=sys.stderr)
            rc = 1
            continue

        url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
        if not args.execute:
            print(f"  DRY-RUN: would download {url} -> {part} -> verify -> {dest}")
            continue

        print(f"  downloading {url} ...")
        download(url, part)
        actual = sha256_of(part)
        if actual != pinned_sha:
            part.unlink(missing_ok=True)
            print(f"  ERROR: sha256 mismatch ({actual}); removed .part", file=sys.stderr)
            rc = 1
            continue
        part.rename(dest)
        print(f"  OK: verified and moved to {dest}")

    if not args.execute:
        print("\n(dry-run: nothing downloaded; re-run with --execute)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())