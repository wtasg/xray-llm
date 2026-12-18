"""One-command 'full body scan' report for a GGUF model.

Orchestrates the existing analysis modules (info, diagram, heads, rank,
quant, health, footprint) into a single self-contained HTML file. Images
are rendered via matplotlib and embedded as base64 data URIs, so the
output is one portable file with no external assets and no new deps.

Each section is computed defensively: a failure in one degrades to an
error note in that section rather than killing the whole report.
"""

from __future__ import annotations

import base64
import html
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import core, diagram, footprint, health, quant, rank


# ------------------------------------------------------------------ helpers

def _esc(s) -> str:
    return html.escape(str(s))


def _img_b64(path) -> str:
    data = Path(path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _card(label: str, value: str) -> str:
    return (f'<div class="card"><div class="card-val">{_esc(value)}</div>'
            f'<div class="card-label">{_esc(label)}</div></div>')


def _table(headers: list[str], rows: list[list]) -> str:
    thead = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = ""
    for row in rows:
        cells = "".join(f"<td>{_esc(c)}</td>" for c in row)
        body += f"<tr>{cells}</tr>"
    return f'<table><thead><tr>{thead}</tr></thead><tbody>{body}</tbody></table>'


def _section(title: str, body: str, note: str = "") -> str:
    n = f'<p class="note">{_esc(note)}</p>' if note else ""
    return f'<section><h2>{_esc(title)}</h2>{n}{body}</section>'


def _error_section(title: str, exc: Exception) -> str:
    return _section(title, "", note=f"(section unavailable: {exc})")


# ------------------------------------------------------------------ report

CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
     margin:0;background:#f5f6f8;color:#1b2631;line-height:1.5}
.wrap{max-width:1000px;margin:0 auto;padding:24px}
header{background:#1b2631;color:#fff;border-radius:12px;padding:24px 28px;margin-bottom:20px}
header h1{margin:0 0 4px;font-size:24px}
header .sub{color:#aab7b8;font-size:14px}
.cards{display:flex;flex-wrap:wrap;gap:12px;margin:18px 0}
.card{background:#fff;border:1px solid #e5e8e8;border-radius:10px;padding:12px 16px;
      min-width:120px;flex:1}
.card-val{font-size:20px;font-weight:700;color:#1b2631}
.card-label{font-size:12px;color:#566573;margin-top:2px}
section{background:#fff;border:1px solid #e5e8e8;border-radius:12px;
        padding:20px 24px;margin-bottom:20px}
h2{margin:0 0 12px;font-size:18px;border-bottom:2px solid #eef0f0;padding-bottom:8px}
.note{color:#85929e;font-size:13px;font-style:italic}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #eef0f0}
th{background:#f8f9f9;color:#566573;font-weight:600}
tr:hover td{background:#fbfcfc}
img{max-width:100%;height:auto;border:1px solid #e5e8e8;border-radius:8px}
code{background:#eef0f0;padding:1px 5px;border-radius:4px;font-size:12px}
footer{color:#85929e;font-size:12px;text-align:center;margin:24px 0}
.badge{display:inline-block;background:#eaf2f8;color:#21618c;border-radius:6px;
       padding:2px 8px;font-size:12px;margin-right:6px}
"""


def build_report(path, out, layer: int = 0, dpi: int = 120,
                 title: str | None = None, ctx_list=(4096, 8192, 32768)) -> Path:
    path = Path(path)
    out = Path(out)
    reader = core.open_gguf(path)

    arch = core.architecture(reader)
    name = core.field_value(reader, "general.name") or path.name
    n_layers = core.layer_count(reader)
    heads_q = core.head_count(reader)
    heads_kv = core.kv_head_count(reader)
    n_params = sum(int(t.n_elements) for t in reader.tensors)
    disk_bytes = sum(int(t.n_bytes) for t in reader.tensors)
    quant_types = sorted({str(t.tensor_type.name) for t in reader.tensors})

    # Quant rows are the single most expensive computation in the report
    # (dequantizes every quantized tensor for outlier diagnostics), so
    # compute ONCE here and reuse in both the summary card and the
    # Quantization section.
    try:
        qrows, flags = quant.quant_rows(reader)
        qs = quant.summarize(reader, qrows)
        bpw = f"{qs['overall_bpw']:.2f}"
    except Exception:
        qrows = flags = None
        bpw = "n/a"

    sections: list[str] = []

    # --- summary cards ---
    try:
        fp = footprint.estimate(reader)
        kv_tok = core.human_bytes(int(fp.kv_bytes_per_token))
    except Exception:
        kv_tok = "n/a"
    cards = "".join([
        _card("architecture", arch),
        _card("layers", str(n_layers)),
        _card("heads (q/kv)", f"{heads_q or '?'}/{heads_kv or '?'}"),
        _card("params", f"{n_params/1e6:.1f}M"),
        _card("weights on disk", core.human_bytes(disk_bytes)),
        _card("bits/weight", bpw),
        _card("KV / token", kv_tok),
    ])
    sections.append(f'<section><h2>Summary</h2><div class="cards">{cards}</div></section>')

    # --- architecture diagram ---
    try:
        with tempfile.TemporaryDirectory() as td:
            p = diagram.draw_architecture(path, Path(td) / "arch.png", dpi=dpi,
                                          reader=reader)
            sections.append(_section("Architecture", f'<img src="{_img_b64(p)}" alt="architecture">'))
    except Exception as e:
        sections.append(_error_section("Architecture", e))

    # --- head grid ---
    if heads_q:
        try:
            with tempfile.TemporaryDirectory() as td:
                p = diagram.draw_heads(path, layer, Path(td) / "heads.png",
                                       dpi=dpi, reader=reader)
                sections.append(_section(
                    f"Head weight norms — layer {layer}",
                    f'<img src="{_img_b64(p)}" alt="head grid">'))
        except Exception as e:
            sections.append(_error_section(f"Head grid (layer {layer})", e))
    else:
        sections.append(_section(
            "Head weight norms", "",
            note="skipped: no head_count metadata for this architecture "
                 "(e.g. bert); use `xray heads --heads N` directly"))

    # --- rank / SVD ---
    try:
        tensors2d = [t for t in reader.tensors if len(t.shape) == 2]
        stats = [s for s in (rank.rank_stats(reader, t) for t in tensors2d) if s]
        if stats:
            srank = sorted(stats, key=lambda s: s.stable_rank)
            import statistics
            med = statistics.median(s.stable_rank for s in stats)
            lo = srank[:10]
            hi = srank[-5:][::-1]
            rows = [[s.name, str(s.shape), s.dtype, f"{s.sigma_max:.2f}",
                     f"{s.stable_rank:.1f}", f"{s.eff_rank:.1f}", s.n90]
                    for s in lo + hi]
            body = (_table(
                ["tensor", "shape", "type", "sigma_max", "stable_rank", "eff_rank", "n90"],
                rows) +
                f'<p class="note">{len(stats)} 2-D tensors; stable rank '
                f'min/median/max = {srank[0].stable_rank:.1f} / {med:.1f} / '
                f'{srank[-1].stable_rank:.1f}. Lowest = most compressible.</p>')
            sections.append(_section("Rank / SVD (compression candidates)", body))
        else:
            sections.append(_section("Rank / SVD", "", note="no 2-D tensors found"))
    except Exception as e:
        sections.append(_error_section("Rank / SVD", e))

    # --- quantization (reuses qrows/flags computed at the top) ---
    if qrows is not None:
        try:
            hist_rows = [[dt, h["count"], core.human_bytes(h["bytes"]),
                          f"{h['bytes']*8.0/h['elements']:.2f}" if h["elements"] else "-"]
                         for dt, h in sorted(qs["histogram"].items(),
                                             key=lambda kv: -kv[1]["bytes"])]
            body = _table(["quant type", "tensors", "bytes", "bpw"], hist_rows)
            if flags:
                body += (f'<p class="note">{len(flags)} outlier hotspot(s): '
                         + _esc(", ".join(flags[:8]))
                         + (" …" if len(flags) > 8 else "") + "</p>")
            sections.append(_section("Quantization", body))
        except Exception as e:
            sections.append(_error_section("Quantization", e))
    else:
        sections.append(_error_section("Quantization", RuntimeError("quant_rows failed")))

    # --- health ---
    try:
        issues, emb = health.scan_file(reader)
        errors = [i for i in issues if i.severity == "error"]
        warnings = [i for i in issues if i.severity == "warning"]
        rows = [[i.kind, i.severity, i.tensor, i.detail]
                for i in (errors + warnings)[:15]]
        body = ""
        if rows:
            body += _table(["kind", "severity", "tensor", "detail"], rows)
        else:
            body += '<p class="note">clean: no NaN/Inf, no dead rows, no outliers</p>'
        if emb:
            ename, s = next(iter(emb.items()))
            body += (f'<p class="note">embedding norms ({_esc(ename)}): '
                     f'p1={s["p1"]:.3f} p50={s["p50"]:.3f} p99={s["p99"]:.3f}, '
                     f'zero_rows={s["zero_rows"]}</p>')
        sections.append(_section(
            f"Health ({len(errors)} errors, {len(warnings)} warnings)", body))
    except Exception as e:
        sections.append(_error_section("Health", e))

    # --- footprint ---
    try:
        fp = footprint.estimate(reader)
        rows = [[c, core.human_bytes(int(kv)), core.human_bytes(int(tot))]
                for c, kv, tot in footprint.footprint_table(fp, list(ctx_list))]
        body = _table(["context", "KV cache", "total (weights+KV)"], rows)
        body += (f'<p class="note">weights on disk {core.human_bytes(fp.weight_bytes_disk)}'
                 f' (dequant est {core.human_bytes(fp.weight_bytes_dequant_est)}); '
                 f'KV/token {core.human_bytes(int(fp.kv_bytes_per_token))}.</p>')
        for note in fp.notes:
            body += f'<p class="note">{_esc(note)}</p>'
        sections.append(_section("Footprint", body))
    except Exception as e:
        sections.append(_error_section("Footprint", e))

    # --- assemble ---
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    head = title or f"{name} ({arch})"
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(head)} — xray report</title>
<style>{CSS}</style></head><body><div class="wrap">
<header><h1>{_esc(head)}</h1>
<div class="sub">xray-llm full-body-scan report · {_esc(path.name)} · generated {gen}</div>
<div class="sub">{" ".join(f'<span class="badge">{_esc(qt)}</span>' for qt in quant_types)}</div>
</header>
{''.join(sections)}
<footer>generated by <code>xray report</code> · xray-llm</footer>
</div></body></html>"""

    out.write_text(doc, encoding="utf-8")
    return out