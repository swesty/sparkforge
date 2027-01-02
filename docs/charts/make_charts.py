#!/usr/bin/env python3
"""Regenerate docs/*.svg from the numbers below (standard library only).

Every number is copied from docs/performance.md, which cites its source run:
    python3 -I docs/charts/make_charts.py
"""
import pathlib
from decimal import Decimal, ROUND_HALF_UP

OUT = pathlib.Path(__file__).resolve().parent.parent
FONT = "ui-sans-serif, system-ui, -apple-system, sans-serif"
BG, FG, MUTED, GRID = "#ffffff", "#1f2328", "#59636e", "#d1d9e0"


def one_dp(v):
    """Round half up on the decimal text, so 28.15 shows as 28.2 as in the README tables."""
    return str(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def svg(w, h, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'font-family="{FONT}">\n<rect width="{w}" height="{h}" rx="10" fill="{BG}" stroke="{GRID}"/>\n'
        + body + "</svg>\n"
    )


def text(x, y, s, size=13, fill=FG, anchor="start", weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>\n')


def decode_chart():
    # tok/s, greedy, batch 1, spark-5. Source: docs/performance.md section 1, the final series (28d236a, SHA-914).
    series = [
        ("vLLM + b12x", "#8b949e", [28.33, 28.15, 27.42, 60.82, 60.91]),
        ("sparkforge (28d236a)", "#c026d3", [31.57, 31.32, 30.53, 68.94, 70.02]),
    ]
    groups = [("4K *", "no drafts"), ("32K *", "no drafts"), ("128K", "no drafts"),
              ("6 real tasks", "DFlash2, 4K and 16K"), ("8 short prompts", "DFlash2")]
    w, h = 760, 430
    x0, y0, plot_w, plot_h, ymax = 70, 70, 660, 250, 80.0
    b = text(24, 32, "Flash Next decode speed, batch 1, greedy (tok/s, higher is better)", 16, weight="600")
    b += text(24, 52, "spark-5 (GB10), same prompts and drafter for both engines. vLLM is timed over HTTP, sparkforge in process.", 12, MUTED)
    for t in range(0, 81, 20):
        y = y0 + plot_h - plot_h * t / ymax
        b += f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+plot_w}" y2="{y:.1f}" stroke="{GRID}"/>\n'
        b += text(x0 - 8, y + 4, str(t), 12, MUTED, "end")
    gw = plot_w / len(groups)
    bw = 38
    for gi, (name, method) in enumerate(groups):
        gx = x0 + gi * gw + (gw - (bw + 8) * len(series) + 8) / 2
        for si, (_, col, vals) in enumerate(series):
            bh = plot_h * vals[gi] / ymax
            x = gx + si * (bw + 8)
            y = y0 + plot_h - bh
            b += f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}"/>\n'
            b += text(x + bw / 2, y - 5, one_dp(vals[gi]), 12, FG, "middle", "600")
        b += text(x0 + gi * gw + gw / 2, y0 + plot_h + 20, name, 13, FG, "middle")
        b += text(x0 + gi * gw + gw / 2, y0 + plot_h + 36, method, 11, MUTED, "middle")
    for i, (name, col, _) in enumerate(series):
        lx = 70 + i * 200
        ly = y0 + plot_h + 64
        b += f'<rect x="{lx}" y="{ly-10}" width="12" height="12" rx="2" fill="{col}"/>\n'
        b += text(lx + 18, ly, name, 12, FG)
    b += text(70, y0 + plot_h + 88, "* Other programs used the CPU for 5 s while these runs loaded the checkpoint, not while they were timed.", 11, MUTED)
    (OUT / "decode-vs-vllm.svg").write_text(svg(w, h, b))


def budget_chart():
    # ms per step over the 273 GB/s floor, decode region 4096-4351, b5efc54.
    # Source: docs/performance.md section 3 (runs/2026-12-01-SHA-915-nsys-node-4096).
    rows = [
        ("moe_mixed_gate_up", 1.146, "SHA-804"), ("gemv_gdn_in_proj", 1.123, ""),
        ("gemv_hc_down_inject", 0.894, "SHA-941"), ("gemv_lm_head", 0.686, "SHA-805"),
        ("gemv_gdn_out_proj", 0.666, "SHA-943"), ("moe_mixed_down", 0.628, "SHA-804"),
        ("gemv_hc_up", 0.507, "SHA-941"), ("moe_router", 0.357, "SHA-942"),
        ("gemv_qsa_in_proj", 0.301, "SHA-943"), ("gemv_qsa_o_proj", 0.210, "SHA-943"),
    ]
    w = 760
    row_h = 26
    h = 96 + row_h * len(rows) + 70
    x0, plot_w, vmax = 190, 470, 1.3
    b = text(24, 32, "Where the Flash Next decode step is still above the bandwidth floor", 16, weight="600")
    b += text(24, 52, "ms per token over the 273 GB/s floor, per kernel (total 6.52 ms of a 34.32 ms step), spark-5, 4K context.", 12, MUTED)
    for i, (name, v, tk) in enumerate(rows):
        y = 78 + i * row_h
        b += text(x0 - 8, y + 14, name, 12, FG, "end")
        bw = plot_w * v / vmax
        b += f'<rect x="{x0}" y="{y}" width="{bw:.1f}" height="18" rx="3" fill="#c026d3"/>\n'
        b += text(x0 + bw + 6, y + 14, f"{v:.2f} ms" + (f"  ({tk})" if tk else ""), 12, MUTED)
    yb = 78 + len(rows) * row_h + 22
    b += text(24, yb, "These ten kernels account for the whole 6.52 ms; the other bandwidth kernels net to 0.00.", 12, MUTED)
    b += text(24, yb + 18, "Latency-bound kernels add 0.87 ms and gaps between kernels 0.06 ms.", 12, MUTED)
    b += text(24, yb + 36, "Measured streaming-read peak is 262.6 GB/s, so the practical floor is 27.9 ms (SHA-916).", 12, MUTED)
    (OUT / "step-budget.svg").write_text(svg(w, h, b))


if __name__ == "__main__":
    decode_chart()
    budget_chart()
