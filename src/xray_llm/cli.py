"""xray CLI — inspect GGUF model files.

Read-only commands. Anything that mutates a model file requires --execute
and lives under `xray surgery` (not yet implemented).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from . import core, diff, diagram, footprint, health, headsims, quant, rank, report, surgery, tokenizer


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def cmd_info(args) -> int:
    reader = core.open_gguf(args.file)
    arch = core.architecture(reader)
    size = Path(args.file).stat().st_size

    out: dict = {"file": str(args.file), "size_bytes": size, "architecture": arch}
    out["metadata"] = {}
    for key in core.INFO_KEYS:
        v = core.field_value(reader, key)
        if v is not None:
            out["metadata"][key] = _fmt(v)
    for suffix in core.ARCH_KEYS:
        v = core.field_value(reader, f"{arch}.{suffix}")
        if v is not None:
            out["metadata"][f"{arch}.{suffix}"] = _fmt(v)

    n_tensors = len(reader.tensors)
    total_params = sum(int(t.n_elements) for t in reader.tensors)
    quant_types = sorted({str(t.tensor_type.name) for t in reader.tensors})
    out["tensors"] = {"count": n_tensors, "total_params": total_params, "types": quant_types}
    out["layers"] = core.layer_count(reader)
    out["heads"] = {
        "q": core.head_count(reader),
        "kv": core.kv_head_count(reader),
    }

    if args.json:
        print(json.dumps(out, indent=2, default=str))
        return 0

    print(f"file:         {out['file']}  ({core.human_bytes(size)})")
    print(f"architecture: {arch}")
    for k, v in out["metadata"].items():
        print(f"  {k}: {v}")
    print(f"layers:       {out['layers']}")
    print(f"heads:        q={out['heads']['q']} kv={out['heads']['kv']}")
    print(f"tensors:      {n_tensors}  ({core.human_bytes(sum(t.n_bytes for t in reader.tensors))} of weights)")
    print(f"params:       {total_params:,}")
    print(f"quant types:  {', '.join(quant_types)}")
    return 0


def cmd_tensors(args) -> int:
    reader = core.open_gguf(args.file)
    tensors = reader.tensors
    if args.pattern:
        tensors = core.find_tensor(reader, args.pattern)

    rows = []
    for t in tensors:
        rows.append({
            "name": t.name,
            "type": str(t.tensor_type.name),
            "shape": [int(s) for s in t.shape],
            "elements": int(t.n_elements),
            "bytes": int(t.n_bytes),
            "offset": int(t.data_offset),
        })

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    name_w = max((len(r["name"]) for r in rows), default=4)
    shape_w = max((len(str(r["shape"])) for r in rows), default=5)
    print(f"{'NAME'.ljust(name_w)}  {'TYPE':6}  {'SHAPE'.ljust(shape_w)}  {'ELEMENTS':>12}  {'BYTES':>12}")
    for r in rows:
        print(f"{r['name'].ljust(name_w)}  {r['type']:6}  {str(r['shape']).ljust(shape_w)}  {r['elements']:>12,}  {core.human_bytes(r['bytes']):>12}")
    print(f"\n{len(rows)} tensors")
    return 0


def cmd_stats(args) -> int:
    reader = core.open_gguf(args.file)
    tensors = core.find_tensor(reader, args.pattern) if args.pattern else reader.tensors
    if args.layer is not None:
        tensors = list(core.block_tensors(reader, args.layer).values())
        if not tensors:
            print(f"no tensors found in block {args.layer}", file=sys.stderr)
            return 1

    results = []
    for t in tensors:
        st = core.tensor_stats(reader, t)
        results.append(st)

    if args.json:
        from dataclasses import asdict
        print(json.dumps([asdict(s) for s in results], indent=2, default=list))
        return 0

    name_w = max((len(s.name) for s in results), default=4)
    print(f"{'TENSOR'.ljust(name_w)}  {'TYPE':6}  {'MEAN':>10}  {'STD':>10}  {'MIN':>10}  {'MAX':>10}  {'L2':>12}")
    for s in results:
        if s.mean is None:
            print(f"{s.name.ljust(name_w)}  {s.dtype:6}  (unreadable)")
            continue
        print(
            f"{s.name.ljust(name_w)}  {s.dtype:6}  {s.mean:>10.5f}  {s.std:>10.5f}  "
            f"{s.min:>10.5f}  {s.max:>10.5f}  {s.l2:>12.2f}"
        )
    return 0


def cmd_heads(args) -> int:
    reader = core.open_gguf(args.file)
    results = []
    for proj in args.proj:
        try:
            hs = core.head_stats(reader, args.layer, proj, n_heads=args.heads)
        except (KeyError, ValueError) as e:
            print(f"{proj}: {e}", file=sys.stderr)
            continue
        for h in hs:
            results.append((proj, h))

    if args.json:
        from dataclasses import asdict
        print(json.dumps([{"proj": p, **asdict(h)} for p, h in results], indent=2, default=list))
        return 0

    print(f"layer {args.layer} head statistics (weights):")
    cur = None
    for proj, h in results:
        if proj != cur:
            print(f"\n  [{proj}]")
            cur = proj
        print(
            f"    head {h.index:>3}  mean={h.mean:>9.5f}  std={h.std:>9.5f}  l2={h.l2:>10.2f}"
        )
    return 0


def cmd_report(args) -> int:
    stem = Path(args.file).stem
    out = args.out or f"{stem}-report.html"
    try:
        path = report.build_report(args.file, out, layer=args.layer, dpi=args.dpi,
                                   title=args.title)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    size = Path(path).stat().st_size
    print(f"wrote {path} ({core.human_bytes(size)})")
    return 0


def cmd_surgery(args) -> int:
    if bool(args.from_npy) == bool(args.perturb is not None):
        print("error: provide exactly one of --from FILE.npy or --perturb SIGMA",
              file=sys.stderr)
        return 1

    reader = core.open_gguf(args.file)
    try:
        tensor = surgery._find_tensor(reader, args.replace)
    except (KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    stem = Path(args.file).stem
    out = args.out or f"{stem}-surgery.gguf"

    if args.perturb is not None:
        new_values = surgery.perturb_values(reader, tensor, args.perturb, seed=args.seed)
        source_desc = f"perturbed dequantized weights (sigma={args.perturb}, seed={args.seed})"
    else:
        new_values = surgery.load_values(args.from_npy)
        source_desc = args.from_npy

    print(f"surgery plan (byte-patch, approach A):")
    print(f"  source file: {args.file}")
    print(f"  output file: {out}  (original is never modified)")
    print(f"  tensor:      {tensor.name}  [{tensor.tensor_type.name}] "
          f"{tuple(int(s) for s in tensor.shape)}")
    print(f"  byte range:  offset {int(tensor.data_offset)}, {int(tensor.n_bytes):,} bytes")
    print(f"  new values:  {source_desc}")

    if not args.execute:
        print("\nDRY-RUN: nothing written. Re-run with --execute to apply.")
        return 0

    try:
        result = surgery.replace_tensor(
            args.file, out, args.replace, new_values,
            execute=True, verify=not args.no_verify)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(f"\nwrote {result.out} ({result.n_bytes:,} bytes patched at offset {result.data_offset})")
    for c in result.checks:
        print(f"  [ok] {c}")
    if result.errors:
        for e in result.errors:
            print(f"  [ERROR] {e}")
        print("\nFAILED verification", file=sys.stderr)
        return 1
    print("\nOK: only the target tensor changed. Verify with: "
          f"xray diff {args.file} {result.out}")
    return 0


def cmd_footprint(args) -> int:
    reader = core.open_gguf(args.file)
    fp = footprint.estimate(reader, kv_dtype=args.kv_dtype)
    contexts = [int(x) for x in args.ctx.split(",")]
    rows = footprint.footprint_table(fp, contexts, batch=args.batch)

    if args.json:
        from dataclasses import asdict
        print(json.dumps({"footprint": asdict(fp),
                          "table": [{"ctx": c, "kv_bytes": kv, "total_bytes": tot}
                                    for c, kv, tot in rows]}, indent=2))
        return 0

    print(f"file: {args.file}")
    print(f"layers: {fp.n_layers}  kv_heads: {fp.n_kv_heads}  head_dim: {fp.head_dim}")
    print(f"weights (on-disk, quantized): {core.human_bytes(fp.weight_bytes_disk)}")
    print(f"weights (dequant F16 est):    {core.human_bytes(fp.weight_bytes_dequant_est)}")
    print(f"KV cache dtype: {args.kv_dtype} ({footprint.KV_DTYPE_BYTES.get(args.kv_dtype, 2)} B/elem)")
    print(f"KV per token:   {core.human_bytes(int(fp.kv_bytes_per_token))}")
    for note in fp.notes:
        print(f"  note: {note}")
    print(f"\n{'CTX':>8}  {'KV CACHE':>12}  {'TOTAL (w+kv)':>14}")
    for ctx, kv, tot in rows:
        print(f"{ctx:>8}  {core.human_bytes(int(kv)):>12}  {core.human_bytes(int(tot)):>14}")
    return 0


def cmd_health(args) -> int:
    reader = core.open_gguf(args.file)
    issues, emb = health.scan_file(reader, outlier_k=args.outlier_k)

    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]

    if args.json:
        from dataclasses import asdict
        print(json.dumps({"file": str(args.file), "errors": [asdict(i) for i in errors],
                          "warnings": [asdict(i) for i in warnings],
                          "embedding_norms": emb}, indent=2))
        return 1 if errors else 0

    print(f"file: {args.file}")
    if errors:
        print(f"\nERRORS ({len(errors)}):")
        for i in errors:
            print(f"  [{i.kind}] {i.tensor}: {i.detail}")
    if warnings:
        print(f"\nwarnings ({len(warnings)}):")
        for i in warnings[:20]:
            print(f"  [{i.kind}] {i.tensor}: {i.detail}")
        if len(warnings) > 20:
            print(f"  ... {len(warnings) - 20} more")
    if emb:
        print("\nembedding norm summary:")
        for name, s in emb.items():
            print(f"  {name}: rows={s['rows']:,} p1={s['p1']:.3f} p50={s['p50']:.3f} "
                  f"p99={s['p99']:.3f} zero_rows={s['zero_rows']}")
    if not errors and not warnings:
        print("clean: no NaN/Inf, no dead rows, no outlier hotspots")
    elif errors:
        print(f"\nFAIL: {len(errors)} error(s) found")
    else:
        print("\nOK (warnings only)")
    return 1 if errors else 0


def cmd_quant_report(args) -> int:
    reader = core.open_gguf(args.file)
    rows, flags = quant.quant_rows(reader, outlier_kurtosis_threshold=args.outlier_kurtosis,
                                   outlier_std_ratio=args.outlier_ratio)
    summary = quant.summarize(reader, rows)

    if args.json:
        from dataclasses import asdict
        print(json.dumps({"summary": summary, "hotspots": flags,
                          "rows": [asdict(r) for r in rows]}, indent=2, default=list))
        return 0

    print(f"file: {args.file}")
    print(f"total: {core.human_bytes(summary['total_bytes'])} weights, "
          f"{summary['total_elements']:,} elements, "
          f"overall {summary['overall_bpw']:.2f} bits/weight")
    print("\nquant type histogram:")
    for dtype, h in sorted(summary["histogram"].items(), key=lambda kv: -kv[1]["bytes"]):
        bpw = h["bytes"] * 8.0 / h["elements"] if h["elements"] else 0
        print(f"  {dtype:6} {h['count']:>4} tensors  {core.human_bytes(h['bytes']):>10}  "
              f"{bpw:>5.2f} bpw")
    if summary["float_tensors"]:
        print(f"\nkept in float ({len(summary['float_tensors'])}): "
              + ", ".join(summary["float_tensors"][:10])
              + (" ..." if len(summary["float_tensors"]) > 10 else ""))

    if args.outliers:
        shown = [r for r in rows if r.quantized and r.max_abs_over_std is not None]
        shown.sort(key=lambda r: -(r.max_abs_over_std or 0))
        print(f"\nquantized-tensor outlier scan (top {min(args.outliers, len(shown))} "
              "by max|w|/std):")
        print(f"  {'TENSOR':52}  {'TYPE':6}  {'STD':>9}  {'MAX|w|/STD':>10}  {'KURT':>8}")
        for r in shown[: args.outliers]:
            print(f"  {r.name[:52]:52}  {r.dtype:6}  {r.std:>9.4f}  "
                  f"{r.max_abs_over_std:>10.1f}  {r.kurtosis:>8.1f}")
    if flags:
        print(f"\n{len(flags)} hotspot tensor(s) flagged (extreme outliers): "
              + ", ".join(flags[:8]) + (" ..." if len(flags) > 8 else ""))
    return 0


def cmd_head_sim(args) -> int:
    reader = core.open_gguf(args.file)
    mats = headsims.head_matrices(reader, args.layer, args.proj)
    sim = headsims.cosine_matrix(mats)
    n = sim.shape[0]

    if args.json:
        print(json.dumps({"layer": args.layer, "proj": args.proj, "n_heads": n,
                          "sim": sim.tolist()}, indent=2))
        return 0

    if args.plot:
        out = args.out or (Path(args.file).stem + f"-l{args.layer}-{args.proj}-headsim.png")
        name = core.field_value(reader, "general.name") or Path(args.file).name
        path = headsims.plot_similarity(
            sim, f"{name} — layer {args.layer} {args.proj} head cosine similarity", out,
            dpi=args.dpi)
        print(f"wrote {path}")
        return 0

    print(f"layer {args.layer} [{args.proj}] — {n} heads, pairwise cosine similarity:")
    for i in range(n):
        print("  " + "  ".join(f"{sim[i, j]:+.2f}" for j in range(n)))
    most_sim, most_diff = headsims.extreme_pairs(sim, top=args.top)
    print(f"\nmost similar pairs:")
    for i, j, v in most_sim:
        print(f"  heads {i:>3} ~ {j:>3}: {v:+.3f}")
    print("most dissimilar pairs:")
    for i, j, v in most_diff:
        print(f"  heads {i:>3} vs {j:>3}: {v:+.3f}")
    return 0


def cmd_rank(args) -> int:
    reader = core.open_gguf(args.file)
    tensors = rank.select_tensors(reader, pattern=args.pattern, layer=args.layer)
    if not tensors:
        print("no 2-D tensors matched", file=sys.stderr)
        return 1

    if args.plot:
        if len(tensors) > 1:
            names = ", ".join(t.name for t in tensors[:5])
            print(f"--plot needs exactly one tensor; {len(tensors)} matched "
                  f"(e.g. {names}); use --pattern/--layer to narrow", file=sys.stderr)
            return 1
        out = args.out or (Path(args.file).stem + "-spectrum.png")
        path = rank.plot_spectrum(reader, tensors[0], out, dpi=args.dpi)
        print(f"wrote {path}")
        return 0

    stats = []
    for t in tensors:
        st = rank.rank_stats(reader, t, k=args.k)
        if st:
            stats.append(st)

    if args.json:
        from dataclasses import asdict
        print(json.dumps([asdict(s) for s in stats], indent=2, default=list))
        return 0

    print(f"{'TENSOR':52}  {'SHAPE':>13}  {'TYPE':5}  {'SIGMA_MAX':>9}  "
          f"{'STABLE_RK':>9}  {'EFF_RK':>7}  {'N90':>4}  {'N99':>4}")
    for s in stats:
        print(f"{s.name[:52]:52}  {str(s.shape):>13}  {s.dtype:5}  "
              f"{s.sigma_max:>9.2f}  {s.stable_rank:>9.1f}  {s.eff_rank:>7.1f}  "
              f"{s.n90:>4}  {s.n99:>4}")
    print(f"\n{k_note(args.k)}")
    return 0


def k_note(k):
    return (f"truncated SVD (k={k}): eff_rank/N90/N99 are approximations "
            "for tensors with rank > k; sigma_max/stable_rank near-exact")


def cmd_diff(args) -> int:
    diffs, meta = diff.diff_files(args.file_a, args.file_b,
                                  pattern=args.pattern, eps=args.eps)
    if args.json:
        from dataclasses import asdict
        print(json.dumps({"meta": meta,
                          "diffs": [asdict(d) for d in diffs]},
                         indent=2, default=list))
        return 0

    print(f"A: {meta['file_a']}  ({meta['arch_a']}, {meta['count_a']} tensors)")
    print(f"B: {meta['file_b']}  ({meta['arch_b']}, {meta['count_b']} tensors)")
    print(f"shared: {meta['n_shared']}  same: {meta['n_same']}  "
          f"changed: {meta['n_changed']}  incompatible: {meta['n_incompatible']}  "
          f"added(in B): {meta['n_added']}  removed(from A): {meta['n_removed']}")

    incompat = [d for d in diffs if d.status == "incompatible"]
    if incompat:
        print(f"\n{len(incompat)} shape-incompatible tensors (not compared), e.g.:")
        for d in incompat[:5]:
            print(f"  {d.name}: A {d.type_a} {d.shape_a} vs B {d.type_b} {d.shape_b}")

    changed = [d for d in diffs if d.status == "changed" and d.mean_abs_delta is not None]
    changed.sort(key=lambda d: -d.mean_abs_delta)
    shown = changed[: args.top]
    if shown:
        print(f"\ntop {len(shown)} most-changed tensors (by mean |delta|):")
        name_w = max(len(d.name) for d in shown)
        print(f"  {'TENSOR'.ljust(name_w)}  {'STATUS':12}  {'TYPE A':6} {'TYPE B':6}  "
              f"{'MAX|Δ|':>10}  {'MEAN|Δ|':>10}  {'COSINE':>8}  {'%CHANGED':>8}")
        for d in shown:
            print(f"  {d.name.ljust(name_w)}  {d.status:12}  {d.type_a:6} {d.type_b:6}  "
                  f"{d.max_abs_delta:>10.5f}  {d.mean_abs_delta:>10.6f}  "
                  f"{d.cosine:>8.5f}  {100 * d.frac_changed:>7.2f}%")

    rollup = diff.layer_rollup(diffs)
    if rollup:
        top_layers = sorted(rollup.items(), key=lambda kv: -kv[1])[:5]
        print("\nmost-changed layers (summed mean |delta|):")
        for layer, energy in top_layers:
            print(f"  layer {layer:>3}: {energy:.4f}")
    return 0


def cmd_vocab(args) -> int:
    reader = core.open_gguf(args.file)
    info = tokenizer.load_tokenizer(reader)
    if info is None:
        print("no embedded tokenizer found in this file", file=sys.stderr)
        return 1

    if args.json:
        out = {
            "kind": info.kind, "model": info.model, "pre": info.pre,
            "vocab_size": info.vocab_size,
            "bos_id": info.bos_id, "eos_id": info.eos_id,
            "pad_id": info.pad_id, "unk_id": info.unk_id,
            "merges": len(info.merges), "has_scores": info.has_scores,
            "chat_template": info.has_chat_template,
            "subword_prefix": info.subword_prefix,
        }
        if args.search:
            out["search"] = _vocab_search(info, args.search, args.limit)
        if args.tokenize:
            out["tokenize"] = [[i, t] for i, t in tokenizer.encode(info, args.tokenize)]
        if args.detokenize:
            ids = [int(x) for x in args.detokenize.replace(",", " ").split()]
            out["detokenize"] = tokenizer.detokenize(info, ids)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.search:
        for tid, tok, ttype in _vocab_search(info, args.search, args.limit):
            print(f"{tid:>7}  [{ttype:>12}]  {tok!r}")
        return 0

    if args.tokenize:
        toks = tokenizer.encode(info, args.tokenize)
        print(f"{len(toks)} tokens (approximate — see task-01 notes):")
        for tid, tok in toks:
            print(f"  {tid:>7}  {tok!r}")
        print("detokenized:", repr(tokenizer.detokenize(info, [i for i, _ in toks])))
        return 0

    if args.detokenize:
        ids = [int(x) for x in args.detokenize.replace(",", " ").split()]
        print(repr(tokenizer.detokenize(info, ids)))
        return 0

    # default: stats
    special = [(i, t) for i, t in enumerate(info.tokens)
               if i < len(info.token_types) and info.token_types[i] == 3]
    print(f"file:         {args.file}")
    print(f"tokenizer:    {info.kind or 'unknown'}" +
          (f" (model={info.model}" + (f", pre={info.pre}" if info.pre else "") + ")"))
    print(f"vocab size:   {info.vocab_size:,}")
    if info.kind == "bpe":
        print(f"merges:       {len(info.merges):,}" +
              (" (+scores)" if info.has_scores else " (no scores field)"))
    if info.subword_prefix:
        print(f"subword prefix: {info.subword_prefix!r}")
    print(f"special ids:  bos={info.bos_id} eos={info.eos_id} "
          f"pad={info.pad_id} unk={info.unk_id}")
    print(f"chat template: {'yes' if info.has_chat_template else 'no'}")
    print(f"control tokens ({len(special)}):")
    for i, t in special[:25]:
        print(f"  {i:>7}  {t!r}")
    if len(special) > 25:
        print(f"  ... {len(special) - 25} more")
    return 0


def _vocab_search(info, pattern, limit):
    rx = re.compile(pattern)
    out = []
    for i, tok in enumerate(info.tokens):
        if rx.search(tok):
            out.append((i, tok, info.type_name(i)))
            if len(out) >= limit:
                break
    return out


def cmd_diagram(args) -> int:
    stem = Path(args.file).stem
    default = stem + (f"-layer{args.layer}-detail" if args.layer is not None else "-arch") + ".png"
    out = args.out or default
    path = diagram.draw_architecture(args.file, out, dpi=args.dpi, layer=args.layer)
    print(f"wrote {path}")
    return 0


def cmd_plot_heads(args) -> int:
    out = args.out or (Path(args.file).stem + f"-layer{args.layer}-heads.png")
    path = diagram.draw_heads(args.file, args.layer, out, dpi=args.dpi)
    print(f"wrote {path}")
    return 0


def cmd_dump(args) -> int:
    reader = core.open_gguf(args.file)
    matches = core.find_tensor(reader, args.tensor)
    if not matches:
        print(f"no tensor matching {args.tensor!r}", file=sys.stderr)
        return 1
    if len(matches) > 1:
        names = ", ".join(t.name for t in matches)
        print(f"ambiguous: {len(matches)} tensors match: {names}", file=sys.stderr)
        return 1
    t = matches[0]
    vals = core.get_tensor_values(reader, t)
    # normalize to the tensor's logical shape so dump output is consistent
    # and can be fed back to `xray surgery --from` (reshape preserves ravel
    # order, which is what the byte layout depends on).
    vals = vals.reshape(tuple(int(s) for s in t.shape))
    out_path = Path(args.out) if args.out else Path(t.name.replace(".", "_") + ".npy")
    np.save(out_path, vals)
    print(f"dumped {t.name} {vals.shape} ({vals.size:,} floats) -> {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="xray", description="X-ray vision for LLM files (GGUF)")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_text, extra=None):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("file", help="path to .gguf file")
        sp.add_argument("--json", action="store_true", help="machine-readable output")
        if extra:
            extra(sp)
        sp.set_defaults(func=fn)

    add("info", cmd_info, "show metadata, architecture, layer/head summary")

    def tensors_extra(sp):
        sp.add_argument("--pattern", help="regex filter on tensor names")

    add("tensors", cmd_tensors, "list tensors (name, type, shape, size)", tensors_extra)

    def stats_extra(sp):
        sp.add_argument("--pattern", help="regex filter on tensor names")
        sp.add_argument("--layer", type=int, help="restrict to transformer block N")

    add("stats", cmd_stats, "weight statistics per tensor", stats_extra)

    def heads_extra(sp):
        sp.add_argument("--layer", type=int, required=True, help="transformer block index")
        sp.add_argument("--proj", nargs="+", default=["q", "k", "v", "o"],
                        choices=["q", "k", "v", "o"], help="projections to analyze")
        sp.add_argument("--heads", type=int,
                        help="override head count (for archs without head metadata, e.g. bert)")

    add("heads", cmd_heads, "per-head weight statistics for a layer", heads_extra)

    def dump_extra(sp):
        sp.add_argument("--tensor", required=True, help="regex matching exactly one tensor")
        sp.add_argument("--out", help="output .npy path")

    add("dump", cmd_dump, "dump a dequantized tensor to .npy", dump_extra)

    sp = sub.add_parser("report", help="one-command full-body-scan HTML report")
    sp.add_argument("file", help="path to .gguf file")
    sp.add_argument("--out", help="output HTML path (default: <stem>-report.html)")
    sp.add_argument("--layer", type=int, default=0, help="layer for head grid (default 0)")
    sp.add_argument("--dpi", type=int, default=120)
    sp.add_argument("--title", help="report title (default: model name + arch)")
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("surgery", help="byte-patch a tensor into a NEW file (approach A)")
    sp.add_argument("file", help="path to .gguf file (never modified)")
    sp.add_argument("--replace", required=True, metavar="TENSOR",
                    help="exact name of the tensor to replace")
    sp.add_argument("--from", dest="from_npy", metavar="FILE.npy",
                    help="replacement values (float .npy, same shape as tensor)")
    sp.add_argument("--perturb", type=float, metavar="SIGMA", dest="perturb",
                    help="instead of --from: perturb dequantized weights by N(0, sigma)")
    sp.add_argument("--seed", type=int, default=0, help="RNG seed for --perturb")
    sp.add_argument("--out", help="output path (default: <stem>-surgery.gguf)")
    sp.add_argument("--no-verify", action="store_true", help="skip post-write verification")
    sp.add_argument("--execute", action="store_true",
                    help="actually write the output (default: dry-run)")
    sp.set_defaults(func=cmd_surgery)

    sp = sub.add_parser("footprint", help="runtime memory footprint estimator")
    sp.add_argument("file", help="path to .gguf file")
    sp.add_argument("--ctx", default="4096,8192,32768",
                    help="comma-separated context lengths (default 4096,8192,32768)")
    sp.add_argument("--batch", type=int, default=1)
    sp.add_argument("--kv-dtype", default="F16", choices=list(footprint.KV_DTYPE_BYTES),
                    help="KV cache element dtype (default F16)")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_footprint)

    sp = sub.add_parser("health", help="NaN/Inf/dead-row/outlier health scan")
    sp.add_argument("file", help="path to .gguf file")
    sp.add_argument("--outlier-k", type=float, default=6.0,
                    help="flag tensors with >1%% weights beyond k*std (default 6)")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_health)

    sp = sub.add_parser("quant-report", help="quantization audit: types, bpw, outliers")
    sp.add_argument("file", help="path to .gguf file")
    sp.add_argument("--outliers", type=int, default=0, metavar="N",
                    help="show N quantized tensors with highest outlier ratio")
    sp.add_argument("--outlier-ratio", type=float, default=30.0,
                    help="flag quantized tensors with max|w|/std above this (default 30 ~ p99)")
    sp.add_argument("--outlier-kurtosis", type=float, default=15.0,
                    help="flag quantized tensors with excess kurtosis above this (default 15)")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_quant_report)

    sp = sub.add_parser("head-sim", help="pairwise head cosine similarity for a layer")
    sp.add_argument("file", help="path to .gguf file")
    sp.add_argument("--layer", type=int, required=True)
    sp.add_argument("--proj", choices=["q", "k", "v", "o"], default="q")
    sp.add_argument("--top", type=int, default=5, help="pairs to report")
    sp.add_argument("--plot", action="store_true")
    sp.add_argument("--out", help="output png path for --plot")
    sp.add_argument("--dpi", type=int, default=150)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_head_sim)

    sp = sub.add_parser("rank", help="SVD effective rank + spectra")
    sp.add_argument("file", help="path to .gguf file")
    sp.add_argument("--pattern", help="regex filter on tensor names")
    sp.add_argument("--layer", type=int, help="restrict to transformer block N")
    sp.add_argument("--k", type=int, default=128, help="truncated SVD rank (default 128)")
    sp.add_argument("--plot", action="store_true", help="plot spectrum of one tensor")
    sp.add_argument("--out", help="output png path for --plot")
    sp.add_argument("--dpi", type=int, default=150)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_rank)

    sp = sub.add_parser("diff", help="tensor-level diff between two GGUF files")
    sp.add_argument("file_a", help="first .gguf file")
    sp.add_argument("file_b", help="second .gguf file")
    sp.add_argument("--pattern", help="regex filter on tensor names")
    sp.add_argument("--top", type=int, default=15, help="show N most-changed tensors")
    sp.add_argument("--eps", type=float, default=1e-6, help="threshold for 'changed' elements")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_diff)

    sp = sub.add_parser("vocab", help="inspect the embedded tokenizer")
    sp.add_argument("file", help="path to .gguf file")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--search", metavar="REGEX", help="find tokens matching regex")
    sp.add_argument("--limit", type=int, default=20, help="max search results (default 20)")
    sp.add_argument("--tokenize", metavar="TEXT", help="encode text (approximate for BPE)")
    sp.add_argument("--detokenize", metavar="IDS", help="decode space/comma-separated token ids")
    sp.set_defaults(func=cmd_vocab)

    sp = sub.add_parser("diagram", help="render architecture diagram (png/svg)")
    sp.add_argument("file", help="path to .gguf file")
    sp.add_argument("--out", help="output image path (default: <stem>-arch.png)")
    sp.add_argument("--layer", type=int,
                    help="detail view of a single block instead of overview")
    sp.add_argument("--dpi", type=int, default=150)
    sp.set_defaults(func=cmd_diagram)

    sp = sub.add_parser("plot-heads", help="per-head weight-norm grid for a layer")
    sp.add_argument("file", help="path to .gguf file")
    sp.add_argument("--layer", type=int, required=True)
    sp.add_argument("--out", help="output image path")
    sp.add_argument("--dpi", type=int, default=150)
    sp.set_defaults(func=cmd_plot_heads)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())