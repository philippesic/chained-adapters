from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

PALETTE: dict[str, str] = {
    "base": "#64748b",
    "prompted": "#d97706",
    "prose": "#2563eb",
    "answer": "#7c3aed",
    "always": "#0d9488",
    "plain": "#ea580c",
    "static_prose": "#dc2626",
    "think": "#059669",
    "always_think": "#e11d48",
    "compose": "#4f46e5",
}


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _scatter_panel(
    x0: float,
    y0: float,
    w: float,
    h: float,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    xticks: list[float],
    yticks: list[float],
    series: list[dict[str, Any]],
    refs: list[dict[str, Any]],
) -> str:
    ml, mr, mt, mb = 48.0, 18.0, 32.0, 42.0
    pw, ph = w - ml - mr, h - mt - mb

    def sx(v: float) -> float:
        return x0 + ml + ((v - xmin) / (xmax - xmin)) * pw

    def sy(v: float) -> float:
        return y0 + mt + ph - ((v - ymin) / (ymax - ymin)) * ph

    parts: list[str] = [
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" '
        'rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'<text x="{x0 + 16:.1f}" y="{y0 + 20:.1f}" font-size="13" font-weight="600" '
        f'fill="#0f172a">{_esc(title)}</text>',
    ]
    for t in yticks:
        yy = sy(t)
        parts.append(
            f'<line x1="{x0 + ml:.1f}" y1="{yy:.1f}" x2="{x0 + w - mr:.1f}" y2="{yy:.1f}" '
            'stroke="#e2e8f0" stroke-dasharray="3 3"/>'
        )
        parts.append(
            f'<text x="{x0 + ml - 6:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'font-size="10" fill="#475569">{t:.0f}%</text>'
        )
    for t in xticks:
        xx = sx(t)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{y0 + mt:.1f}" x2="{xx:.1f}" y2="{y0 + h - mb:.1f}" '
            'stroke="#e2e8f0" stroke-dasharray="3 3"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{y0 + h - mb + 14:.1f}" text-anchor="middle" '
            f'font-size="10" fill="#475569">{t:.1f}</text>'
        )
    parts.append(
        f'<line x1="{x0 + ml:.1f}" y1="{y0 + h - mb:.1f}" '
        f'x2="{x0 + w - mr:.1f}" y2="{y0 + h - mb:.1f}" stroke="#94a3b8"/>'
    )
    parts.append(
        f'<line x1="{x0 + ml:.1f}" y1="{y0 + mt:.1f}" '
        f'x2="{x0 + ml:.1f}" y2="{y0 + h - mb:.1f}" stroke="#94a3b8"/>'
    )
    parts.append(
        f'<text x="{x0 + ml + pw / 2:.1f}" y="{y0 + h - 8:.1f}" text-anchor="middle" '
        f'font-size="11" fill="#334155">{_esc(xlabel)}</text>'
    )
    parts.append(
        f'<text x="{x0 + 13:.1f}" y="{y0 + mt + ph / 2:.1f}" text-anchor="middle" '
        f'font-size="11" fill="#334155" '
        f'transform="rotate(-90 {x0 + 13:.1f} {y0 + mt + ph / 2:.1f})">{_esc(ylabel)}</text>'
    )

    for s in series:
        pts = s["pts"]
        if not pts:
            continue
        color = str(s["color"])
        dash = str(s.get("dash") or "")
        sw = float(s.get("width", 2.0))
        d = " ".join(
            f"{'M' if i == 0 else 'L'}{sx(p['x']):.1f},{sy(p['y']):.1f}" for i, p in enumerate(pts)
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw:.1f}"{dash_attr}/>'
        )
        for idx, p in enumerate(pts):
            cx, cy = sx(p["x"]), sy(p["y"])
            r = 4.6 if idx == len(pts) - 1 else 3.4
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" '
                'stroke="#ffffff" stroke-width="1.2"/>'
            )
            if p.get("tag"):
                dx = float(p.get("dx", 6))
                dy = float(p.get("dy", -6))
                anchor = str(p.get("anchor", "start"))
                parts.append(
                    f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" '
                    f'font-size="9.5" font-weight="500" fill="#0f172a">{_esc(str(p["tag"]))}</text>'
                )

    for ref in refs:
        cx, cy = sx(ref["x"]), sy(ref["y"])
        color = str(ref["color"])
        if ref.get("shape") == "diamond":
            pts_str = (
                f"{cx:.1f},{cy - 5.5:.1f} {cx + 5.5:.1f},{cy:.1f} "
                f"{cx:.1f},{cy + 5.5:.1f} {cx - 5.5:.1f},{cy:.1f}"
            )
            parts.append(
                f'<polygon points="{pts_str}" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>'
            )
        else:
            parts.append(
                f'<rect x="{cx - 4.2:.1f}" y="{cy - 4.2:.1f}" width="8.4" height="8.4" '
                f'fill="{color}" stroke="#ffffff" stroke-width="1.2"/>'
            )
        dx = float(ref.get("dx", 7))
        dy = float(ref.get("dy", 4))
        anchor = str(ref.get("anchor", "start"))
        parts.append(
            f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" '
            f'font-size="9.5" font-weight="600" fill="#0f172a">{_esc(str(ref["label"]))}</text>'
        )
    return "\n".join(parts)


def build_phase1_screen_svg(screen_summary: dict[str, Any], out_path: Path) -> None:
    def pt(
        name: str,
        x_fn: Any,
        y_fn: Any,
        *,
        tag: str = "",
        dx: float = 6,
        dy: float = -6,
        anchor: str = "start",
    ) -> dict[str, Any]:
        rec = screen_summary[name]
        return {
            "x": float(x_fn(rec)),
            "y": float(y_fn(rec)),
            "tag": tag,
            "dx": dx,
            "dy": dy,
            "anchor": anchor,
        }

    def mc_x(r: dict[str, Any]) -> float:
        return float(r["mixed_code_32"]["prose_adherence"])

    def mc_y(r: dict[str, Any]) -> float:
        return float(r["mixed_code_32"]["joint_pass"]) * 100.0

    def m_x(r: dict[str, Any]) -> float:
        return float(r["persona_32"]["prose_adherence"])

    def m_y(r: dict[str, Any]) -> float:
        return float(r["math500_32"]["pass"]) * 100.0

    mc_series = [
        {
            "color": PALETTE["prose"],
            "width": 2.6,
            "pts": [
                pt("prose_1e4", mc_x, mc_y),
                pt("prose_3e4", mc_x, mc_y),
                pt("prose_8e4", mc_x, mc_y, tag="prose 8e-4", dx=-8, dy=-9, anchor="end"),
                pt("prose_15e4", mc_x, mc_y),
            ],
        },
        {
            "color": PALETTE["answer"],
            "width": 1.8,
            "dash": "4 3",
            "pts": [
                pt("answer_1e4", mc_x, mc_y),
                pt("answer_3e4", mc_x, mc_y),
                pt("answer_8e4", mc_x, mc_y),
            ],
        },
        {
            "color": PALETTE["always"],
            "width": 2.0,
            "pts": [
                pt("always_1e4", mc_x, mc_y, tag="always 1e-4", dx=-8, dy=-6, anchor="end"),
                pt("always_3e4", mc_x, mc_y),
                pt("always_8e4", mc_x, mc_y),
            ],
        },
        {
            "color": PALETTE["plain"],
            "width": 2.0,
            "dash": "2 2",
            "pts": [
                pt("plain_1e4", mc_x, mc_y),
                pt("plain_3e4", mc_x, mc_y, tag="plain 3e-4", dx=-8, dy=3, anchor="end"),
                pt("plain_8e4", mc_x, mc_y, tag="plain 8e-4", dx=-8, dy=-7, anchor="end"),
            ],
        },
        {
            "color": PALETTE["static_prose"],
            "width": 2.0,
            "dash": "6 3",
            "pts": [
                pt("prose_1e4__as_always", mc_x, mc_y),
                pt("prose_3e4__as_always", mc_x, mc_y),
                pt(
                    "prose_8e4__as_always",
                    mc_x,
                    mc_y,
                    tag="no-switch 8e-4/15e-4",
                    dx=8,
                    dy=-7,
                ),
                pt("prose_15e4__as_always", mc_x, mc_y),
            ],
        },
    ]
    mc_refs = [
        {
            "label": "Base",
            "shape": "sq",
            "color": PALETTE["base"],
            "x": mc_x(screen_summary["base"]),
            "y": mc_y(screen_summary["base"]),
            "dx": 8,
            "dy": 4,
        },
        {
            "label": "Prompted",
            "shape": "diamond",
            "color": PALETTE["prompted"],
            "x": mc_x(screen_summary["prompted"]),
            "y": mc_y(screen_summary["prompted"]),
            "dx": 8,
            "dy": 4,
        },
    ]

    math_series = [
        {
            "color": PALETTE["prose"],
            "width": 2.6,
            "pts": [
                pt("prose_1e4", m_x, m_y),
                pt("prose_3e4", m_x, m_y),
                pt("prose_8e4", m_x, m_y, tag="prose 8e-4", dx=-8, dy=-8, anchor="end"),
                pt("prose_15e4", m_x, m_y),
            ],
        },
        {
            "color": PALETTE["answer"],
            "width": 1.8,
            "dash": "4 3",
            "pts": [
                pt("answer_1e4", m_x, m_y),
                pt("answer_3e4", m_x, m_y),
                pt("answer_8e4", m_x, m_y),
            ],
        },
        {
            "color": PALETTE["always"],
            "width": 2.0,
            "pts": [
                pt("always_1e4", m_x, m_y),
                pt("always_3e4", m_x, m_y),
                pt("always_8e4", m_x, m_y, tag="always 8e-4", dx=7, dy=10),
            ],
        },
        {
            "color": PALETTE["plain"],
            "width": 2.0,
            "dash": "2 2",
            "pts": [
                pt("plain_1e4", m_x, m_y),
                pt("plain_3e4", m_x, m_y),
                pt("plain_8e4", m_x, m_y, tag="plain 8e-4", dx=7, dy=4),
            ],
        },
        {
            "color": PALETTE["static_prose"],
            "width": 2.0,
            "dash": "6 3",
            "pts": [
                pt("prose_1e4__as_always", m_x, m_y),
                pt("prose_3e4__as_always", m_x, m_y),
                pt("prose_8e4__as_always", m_x, m_y),
                pt("prose_15e4__as_always", m_x, m_y, tag="no-switch 15e-4", dx=7, dy=-3),
            ],
        },
    ]
    math_refs = [
        {
            "label": "Base",
            "shape": "sq",
            "color": PALETTE["base"],
            "x": m_x(screen_summary["base"]),
            "y": m_y(screen_summary["base"]),
            "dx": 8,
            "dy": 4,
        },
        {
            "label": "Prompted",
            "shape": "diamond",
            "color": PALETTE["prompted"],
            "x": m_x(screen_summary["prompted"]),
            "y": m_y(screen_summary["prompted"]),
            "dx": -8,
            "dy": -8,
            "anchor": "end",
        },
    ]

    legend_items = [
        ("Multi-switch (prose)", PALETTE["prose"], ""),
        ("Single-switch (answer)", PALETTE["answer"], "4 3"),
        ("Static + replay/KL", PALETTE["always"], ""),
        ("Static no replay (plain)", PALETTE["plain"], "2 2"),
        ("Same weights, no switch", PALETTE["static_prose"], "6 3"),
    ]
    leg_parts: list[str] = []
    lx = 16.0
    for label, color, dash in legend_items:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        leg_parts.append(
            f'<line x1="{lx:.1f}" y1="36" x2="{lx + 16:.1f}" y2="36" '
            f'stroke="{color}" stroke-width="2.5"{da}/>'
        )
        leg_parts.append(
            f'<text x="{lx + 21:.1f}" y="40" font-size="10.5" fill="#334155">{_esc(label)}</text>'
        )
        lx += 34 + len(label) * 5.8

    p1 = _scatter_panel(
        16,
        52,
        420,
        290,
        title="Mixed Prose + Code (n=32, LR 1e-4 to 1.5e-3)",
        xlabel="Gen Z prose adherence (mixed code)",
        ylabel="Joint pass %",
        xmin=0.0,
        xmax=1.04,
        ymin=0.0,
        ymax=100.0,
        xticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        yticks=[0, 25, 50, 75, 100],
        series=mc_series,
        refs=mc_refs,
    )
    p2 = _scatter_panel(
        452,
        52,
        420,
        290,
        title="MATH500 Accuracy vs Open-Persona Voice (n=32)",
        xlabel="Gen Z prose adherence (open persona)",
        ylabel="MATH500 pass %",
        xmin=0.0,
        xmax=0.72,
        ymin=0.0,
        ymax=90.0,
        xticks=[0.0, 0.2, 0.4, 0.6],
        yticks=[0, 25, 50, 75],
        series=math_series,
        refs=math_refs,
    )

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 888 360" '
        'font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">\n'
        '<rect width="888" height="360" rx="12" fill="#f8fafc"/>\n'
        '<text x="16" y="21" font-size="14" font-weight="700" fill="#0f172a">'
        "Phase 1 Pareto Screen (Qwen3-4B, Gen Z Writer)</text>\n"
        + "\n".join(leg_parts)
        + "\n"
        + p1
        + "\n"
        + p2
        + "\n</svg>\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def _bar_group_svg(
    title: str,
    subtitle: str,
    groups: list[tuple[str, list[tuple[str, float, str]]]],
    *,
    ymax: float = 100.0,
    unit: str = "%",
) -> str:
    w, h = 960.0, 344.0
    ml, mr, mt, mb = 50.0, 22.0, 62.0, 62.0
    pw, ph = w - ml - mr, h - mt - mb
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" '
        'font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">',
        f'<rect width="{w:.0f}" height="{h:.0f}" rx="12" fill="#f8fafc"/>',
        f'<text x="18" y="24" font-size="14" font-weight="700" fill="#0f172a">{_esc(title)}</text>',
        f'<text x="18" y="42" font-size="11.5" fill="#475569">{_esc(subtitle)}</text>',
    ]
    n_ticks = 4
    for i in range(n_ticks + 1):
        val = ymax * i / n_ticks
        yy = mt + ph - (val / ymax) * ph
        parts.append(
            f'<line x1="{ml:.1f}" y1="{yy:.1f}" x2="{w - mr:.1f}" y2="{yy:.1f}" '
            'stroke="#e2e8f0" stroke-dasharray="3 3"/>'
        )
        parts.append(
            f'<text x="{ml - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'font-size="10" fill="#475569">{val:.0f}{_esc(unit)}</text>'
        )
    parts.append(
        f'<line x1="{ml:.1f}" y1="{mt + ph:.1f}" x2="{w - mr:.1f}" y2="{mt + ph:.1f}" '
        'stroke="#94a3b8"/>'
    )

    gw = pw / max(1, len(groups))
    seen_legend: list[tuple[str, str]] = []
    for gi, (glabel, bars) in enumerate(groups):
        gx = ml + gi * gw
        pad = gw * 0.08
        bw = (gw - 2 * pad) / max(1, len(bars))
        for bi, (blabel, val, color) in enumerate(bars):
            if (blabel, color) not in seen_legend:
                seen_legend.append((blabel, color))
            bx = gx + pad + bi * bw + 1.5
            bh = max(0.0, min(ymax, val) / ymax * ph)
            by = mt + ph - bh
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(4.0, bw - 3.0):.1f}" '
                f'height="{bh:.1f}" rx="3" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{bx + max(4.0, bw - 3.0) / 2:.1f}" y="{by - 4:.1f}" '
                f'text-anchor="middle" font-size="8.5" font-weight="600" fill="#0f172a">'
                f"{val:.0f}</text>"
            )
        parts.append(
            f'<text x="{gx + gw / 2:.1f}" y="{mt + ph + 18:.1f}" text-anchor="middle" '
            f'font-size="11" font-weight="600" fill="#1e293b">{_esc(glabel)}</text>'
        )

    lx = ml
    ly = h - 22.0
    for label, color in seen_legend:
        item_w = 28 + len(label) * 6.4
        if lx + item_w > w - mr:
            lx = ml
            ly += 16.0
        parts.append(
            f'<rect x="{lx:.1f}" y="{ly - 9:.1f}" width="10" height="10" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{lx + 14:.1f}" y="{ly:.1f}" font-size="10.5" fill="#334155">'
            f"{_esc(label)}</text>"
        )
        lx += item_w

    parts.append("</svg>\n")
    return "\n".join(parts)


def build_full_comparison_svg(
    p1_full: dict[str, Any], p2_full: dict[str, Any], out_path: Path
) -> None:
    combined = {**p1_full, **p2_full}
    order = [
        ("base", "Base", PALETTE["base"]),
        ("prompted", "Prompted", PALETTE["prompted"]),
        ("prose_8e4", "Writer (prose)", PALETTE["prose"]),
        ("always_8e4", "Static+KL", PALETTE["always"]),
    ]
    for key in sorted(p2_full):
        if key.startswith("think_"):
            order.append((key, "Thinker (think)", PALETTE["think"]))
    for key in sorted(p2_full):
        if key.startswith("always_think"):
            order.append((key, "Always-Think", PALETTE["always_think"]))
    for key in sorted(p2_full):
        if key.startswith("compose__"):
            order.append((key, "Compose (T+W)", PALETTE["compose"]))
    present = [(k, lbl, col) for k, lbl, col in order if k in combined]
    if not present:
        return

    groups = [
        (
            "Mixed-Code (n=160)",
            [
                (lbl, float(combined[k]["mixed_code_160"]["joint_pass"]) * 100.0, col)
                for k, lbl, col in present
            ],
        ),
        (
            "HumanEval+ (n=164)",
            [
                (lbl, float(combined[k]["humanevalplus"]["pass"]) * 100.0, col)
                for k, lbl, col in present
            ],
        ),
        (
            "MATH500 (n=125)",
            [
                (lbl, float(combined[k]["math500_125"]["pass"]) * 100.0, col)
                for k, lbl, col in present
            ],
        ),
        (
            "IFEval (n=32)",
            [
                (lbl, float(combined[k]["ifeval_32"]["pass"]) * 100.0, col)
                for k, lbl, col in present
            ],
        ),
        (
            "Gen Z Voice (MC %)",
            [
                (lbl, float(combined[k]["mixed_code_160"]["prose_adherence"]) * 100.0, col)
                for k, lbl, col in present
            ],
        ),
    ]
    svg = _bar_group_svg(
        "Full Dev Evaluation: Writer, Thinker, and Zero-Joint-Training Composition",
        "Qwen3-4B frozen base vs specialist routing and controls (higher is better)",
        groups,
        ymax=100.0,
        unit="%",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate standalone SVG plots for alpha release")
    parser.add_argument(
        "--p1-screen",
        type=Path,
        default=Path("artifacts/pareto-p1/phase1/genz/screen/summary.json"),
    )
    parser.add_argument(
        "--p1-full",
        type=Path,
        default=Path("artifacts/pareto-p1/phase1/genz/full/summary.json"),
    )
    parser.add_argument(
        "--p2-full",
        type=Path,
        default=Path("artifacts/pareto-p2/full/summary.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()

    if args.p1_screen.exists():
        build_phase1_screen_svg(
            json.loads(args.p1_screen.read_text(encoding="utf-8")),
            args.out_dir / "phase1-pareto-screen.svg",
        )
    p1_full = json.loads(args.p1_full.read_text(encoding="utf-8")) if args.p1_full.exists() else {}
    p2_full = json.loads(args.p2_full.read_text(encoding="utf-8")) if args.p2_full.exists() else {}
    if p1_full or p2_full:
        build_full_comparison_svg(p1_full, p2_full, args.out_dir / "alpha-full-eval.svg")


if __name__ == "__main__":
    main()
