"""Pure-Python SVG chart engine for self-contained, zero-dependency publication figures."""
import html
import math


PALETTE = [
    "#1d4ed8",  # deep blue (Subquadratic primary)
    "#dc2626",  # crimson
    "#059669",  # emerald
    "#d97706",  # amber
    "#7c3aed",  # violet
    "#0891b2",  # cyan
    "#db2777",  # pink/rose
    "#4f46e5",  # indigo
    "#65a30d",  # lime
    "#0f766e",  # teal
    "#b45309",  # burnt orange
    "#475569",  # slate
]


def _layout_legend(labels: list[str], ml: int, width: int, min_w: int = 125, char_w: float = 7.0, pad: int = 38) -> tuple[list[tuple[int, int]], int]:
    """Compute wrapped (x, row_idx) positions for legend entries so multi-row legends never clip."""
    positions: list[tuple[int, int]] = []
    lx, row = ml, 0
    for lbl in labels:
        w = int(max(min_w, len(lbl) * char_w + pad))
        if lx > ml and lx + w > width - 20:
            lx = ml
            row += 1
        positions.append((lx, row))
        lx += w
    return positions, (row + 1 if labels else 0)


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if vmax <= vmin:
        return [vmin, vmin + 1.0]
    span = vmax - vmin
    raw_step = span / max(1, count)
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    step = (1 if norm <= 1.5 else 2 if norm <= 3 else 5 if norm <= 7 else 10) * mag
    lo = math.floor(vmin / step) * step
    hi = math.ceil(vmax / step) * step
    ticks = []
    cur = lo
    while cur <= hi + step * 1e-6 and len(ticks) < 20:
        ticks.append(round(cur, 8))
        cur += step
    return ticks


def _fmt_num(v: float, unit: str = "") -> str:
    if abs(v) >= 1000:
        s = f"{v:,.0f}"
    elif abs(v) >= 10:
        s = f"{v:.1f}".rstrip("0").rstrip(".")
    elif abs(v) >= 1:
        s = f"{v:.2f}".rstrip("0").rstrip(".")
    elif v == 0:
        s = "0"
    else:
        s = f"{v:.3f}".rstrip("0").rstrip(".")
    return f"{s}{unit}"


def svg_line_chart(
    *,
    title: str,
    subtitle: str = "",
    x_labels: list[str],
    series: list[dict],
    x_values: list[float] | None = None,
    x_label: str = "",
    y_label: str = "",
    y_unit: str = "",
    y_min: float | None = 0.0,
    y_max: float | None = None,
    width: int = 860,
    height: int = 450,
    log_y: bool = False,
) -> str:
    """Render a multi-series line chart with optional numeric x_values, scatter observations, and error bars."""
    leg_pos, leg_rows = _layout_legend([s["label"] for s in series], 78, width, min_w=125, char_w=7.0, pad=38)
    extra_h = max(0, leg_rows - 1) * 18
    height = height + extra_h
    ml, mr, mt, mb = 78, 30, 74, 98 + extra_h
    pw = width - ml - mr
    ph = height - mt - mb

    all_y = []
    for s in series:
        for v in s["values"]:
            if v is not None and (not log_y or v > 0):
                all_y.append(v)
        for key in ("ci_lo", "ci_hi"):
            for v in s.get(key) or []:
                if v is not None and (not log_y or v > 0):
                    all_y.append(v)
        for _, ov in s.get("obs_points") or []:
            if ov is not None and (not log_y or ov > 0):
                all_y.append(ov)
    if not all_y:
        all_y = [0.0, 1.0]

    if log_y:
        lo = math.floor(math.log10(min(all_y)))
        hi = math.ceil(math.log10(max(all_y)))
        if hi == lo:
            hi = lo + 1
        ticks = [10 ** p for p in range(lo, hi + 1)]
        def y_px(v):
            lv = math.log10(max(v, 10 ** lo))
            return mt + ph - ((lv - lo) / (hi - lo)) * ph
    else:
        vmin = min(all_y) if y_min is None else min(y_min, min(all_y))
        vmax = max(all_y) if y_max is None else max(y_max, max(all_y))
        if vmax == vmin:
            vmax = vmin + 1.0
        ticks = _nice_ticks(vmin, vmax * 1.08, 5)
        t_lo, t_hi = ticks[0], ticks[-1]
        def y_px(v):
            return mt + ph - ((v - t_lo) / max(1e-9, t_hi - t_lo)) * ph

    n_x = max(1, len(x_labels))
    if x_values is not None and len(x_values) == len(x_labels):
        xv_lo = min(0.0, min(x_values))
        xv_hi = max(x_values) * 1.04 if max(x_values) > xv_lo else xv_lo + 1.0
        def x_px_val(v: float) -> float:
            return ml + ((v - xv_lo) / max(1e-9, xv_hi - xv_lo)) * pw
        def x_px(i: int) -> float:
            return x_px_val(x_values[i])
    else:
        def x_px_val(v: float) -> float:
            return ml + (v / max(1, n_x - 1)) * pw
        def x_px(i: int) -> float:
            if n_x == 1:
                return ml + pw / 2
            return ml + (i / (n_x - 1)) * pw

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;fill:#0f172a;} '
        '.sub{fill:#475569;font-size:12px;} .tick{fill:#475569;font-size:11px;} .axis{stroke:#cbd5e1;stroke-width:1;} '
        '.grid{stroke:#e2e8f0;stroke-width:1;stroke-dasharray:3,3;} .legend{font-size:11.5px;}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{ml}" y="28" font-size="16" font-weight="700">{_esc(title)}</text>',
    ]
    if subtitle:
        parts.append(f'<text x="{ml}" y="48" class="sub">{_esc(subtitle)}</text>')

    for tv in ticks:
        yp = y_px(tv)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" class="grid"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" class="tick">{_esc(_fmt_num(tv, y_unit))}</text>')

    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" class="axis"/>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" class="axis"/>')

    if x_values is not None and len(x_values) == len(x_labels):
        # Clean numeric grid & tick marks
        x_ticks = _nice_ticks(xv_lo, xv_hi, 6)
        for xtv in x_ticks:
            if xtv < xv_lo - 1e-9 or xtv > xv_hi + 1e-9:
                continue
            xp = x_px_val(xtv)
            parts.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" class="grid"/>')
            parts.append(f'<line x1="{xp:.1f}" y1="{mt+ph}" x2="{xp:.1f}" y2="{mt+ph+5}" class="axis"/>')
            parts.append(f'<text x="{xp:.1f}" y="{mt+ph+19}" text-anchor="middle" class="tick">{_esc(_fmt_num(xtv))}</text>')
    else:
        for i, xl in enumerate(x_labels):
            xp = x_px(i)
            parts.append(f'<line x1="{xp:.1f}" y1="{mt+ph}" x2="{xp:.1f}" y2="{mt+ph+5}" class="axis"/>')
            parts.append(f'<text x="{xp:.1f}" y="{mt+ph+20}" text-anchor="middle" class="tick">{_esc(xl)}</text>')

    if x_label:
        parts.append(f'<text x="{ml+pw/2:.1f}" y="{mt+ph+38}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">{_esc(x_label)}</text>')
    if y_label:
        parts.append(f'<text x="18" y="{mt+ph/2:.1f}" transform="rotate(-90 18 {mt+ph/2:.1f})" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{_esc(y_label)}</text>')

    for idx, s in enumerate(series):
        color = s.get("color") or PALETTE[idx % len(PALETTE)]
        dash = ' stroke-dasharray="6,4"' if s.get("dashed") else ""
        # Optional raw observation scatter dots behind line
        for ox, ov in s.get("obs_points") or []:
            if ov is None or (log_y and ov <= 0):
                continue
            xp = x_px_val(ox) if x_values is not None else x_px(int(ox))
            yp = y_px(ov)
            parts.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="3.0" fill="{color}" opacity="0.35"/>')
        pts = []
        ci_lo = s.get("ci_lo") or []
        ci_hi = s.get("ci_hi") or []
        for i, v in enumerate(s["values"]):
            if v is None or (log_y and v <= 0):
                continue
            xp, yp = x_px(i), y_px(v)
            pts.append((xp, yp, v))
            if i < len(ci_lo) and i < len(ci_hi) and ci_lo[i] is not None and ci_hi[i] is not None:
                ylo, yhi = y_px(ci_lo[i]), y_px(ci_hi[i])
                parts.append(f'<line x1="{xp:.1f}" y1="{ylo:.1f}" x2="{xp:.1f}" y2="{yhi:.1f}" stroke="{color}" stroke-width="1.5" opacity="0.55"/>')
                parts.append(f'<line x1="{xp-4:.1f}" y1="{ylo:.1f}" x2="{xp+4:.1f}" y2="{ylo:.1f}" stroke="{color}" stroke-width="1.5" opacity="0.55"/>')
                parts.append(f'<line x1="{xp-4:.1f}" y1="{yhi:.1f}" x2="{xp+4:.1f}" y2="{yhi:.1f}" stroke="{color}" stroke-width="1.5" opacity="0.55"/>')
        if len(pts) >= 2:
            d = " ".join(f"{'M' if j == 0 else 'L'}{x:.1f},{y:.1f}" for j, (x, y, _) in enumerate(pts))
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.4"{dash}/>')
        for x, y, v in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{color}" stroke="#ffffff" stroke-width="1.4"/>')

    # Legend row at bottom
    base_ly = mt + ph + 56
    for idx, s in enumerate(series):
        color = s.get("color") or PALETTE[idx % len(PALETTE)]
        label = s["label"]
        lx, r_idx = leg_pos[idx]
        ly = base_ly + r_idx * 18
        dash = ' stroke-dasharray="5,3"' if s.get("dashed") else ""
        parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{color}" stroke-width="2.8"{dash}/>')
        parts.append(f'<circle cx="{lx+9}" cy="{ly-4}" r="3.5" fill="{color}"/>')
        parts.append(f'<text x="{lx+24}" y="{ly}" class="legend">{_esc(label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def svg_grouped_bars(
    *,
    title: str,
    subtitle: str = "",
    groups: list[str],
    series: list[dict],
    y_label: str = "",
    y_unit: str = "",
    y_max: float | None = None,
    width: int = 860,
    height: int = 430,
) -> str:
    leg_pos, leg_rows = _layout_legend([s["label"] for s in series], 74, width, min_w=125, char_w=7.0, pad=34)
    extra_h = max(0, leg_rows - 1) * 18
    height = height + extra_h
    ml, mr, mt, mb = 74, 28, 72, 92 + extra_h
    pw, ph = width - ml - mr, height - mt - mb
    vals = [v for s in series for v in s["values"] if v is not None]
    vmax = max(vals) if vals else 1.0
    if y_max is not None:
        vmax = max(vmax, y_max)
    ticks = _nice_ticks(0.0, vmax * 1.12, 5)
    t_hi = ticks[-1] or 1.0

    def y_px(v):
        return mt + ph - (v / t_hi) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;fill:#0f172a;} '
        '.sub{fill:#475569;font-size:12px;} .tick{fill:#475569;font-size:11px;} .val{fill:#1e293b;font-size:10px;font-weight:600;} '
        '.axis{stroke:#cbd5e1;stroke-width:1;} .grid{stroke:#e2e8f0;stroke-width:1;stroke-dasharray:3,3;} .legend{font-size:11.5px;}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{ml}" y="28" font-size="16" font-weight="700">{_esc(title)}</text>',
    ]
    if subtitle:
        parts.append(f'<text x="{ml}" y="48" class="sub">{_esc(subtitle)}</text>')

    for tv in ticks:
        yp = y_px(tv)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" class="grid"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" class="tick">{_esc(_fmt_num(tv, y_unit))}</text>')

    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" class="axis"/>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" class="axis"/>')

    if y_label:
        parts.append(f'<text x="18" y="{mt+ph/2:.1f}" transform="rotate(-90 18 {mt+ph/2:.1f})" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{_esc(y_label)}</text>')

    ng = max(1, len(groups))
    ns = max(1, len(series))
    gw = pw / ng
    bar_pad = gw * 0.14
    bw = (gw - 2 * bar_pad) / ns

    for gi, gname in enumerate(groups):
        gx0 = ml + gi * gw + bar_pad
        parts.append(f'<text x="{ml + (gi + 0.5) * gw:.1f}" y="{mt+ph+22}" text-anchor="middle" class="tick">{_esc(gname)}</text>')
        for si, s in enumerate(series):
            v = s["values"][gi] if gi < len(s["values"]) else None
            if v is None:
                continue
            color = s.get("color") or PALETTE[si % len(PALETTE)]
            bx = gx0 + si * bw
            by = y_px(v)
            bh = max(0.0, (mt + ph) - by)
            parts.append(f'<rect x="{bx+1:.1f}" y="{by:.1f}" width="{max(2.0, bw-2):.1f}" height="{bh:.1f}" rx="2" fill="{color}"/>')
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{_esc(_fmt_num(v, y_unit))}</text>')

    base_ly = mt + ph + 52
    for idx, s in enumerate(series):
        color = s.get("color") or PALETTE[idx % len(PALETTE)]
        label = s["label"]
        lx, r_idx = leg_pos[idx]
        ly = base_ly + r_idx * 18
        parts.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{lx+18}" y="{ly}" class="legend">{_esc(label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def svg_reliability_diagram(
    *,
    title: str,
    subtitle: str = "",
    series: list[dict],
    width: int = 760,
    height: int = 480,
) -> str:
    """Calibration reliability diagram: predicted confidence (x: 0..1) vs empirical accuracy (y: 0..1)."""
    leg_pos, leg_rows = _layout_legend([s["label"] for s in series], 74, width, min_w=150, char_w=6.8, pad=34)
    extra_h = max(0, leg_rows - 1) * 18
    height = height + extra_h
    ml, mr, mt, mb = 74, 34, 72, 92 + extra_h
    pw, ph = width - ml - mr, height - mt - mb
    side = min(pw, ph)
    ox = ml + (pw - side) / 2
    oy = mt

    def x_px(v):
        return ox + max(0.0, min(1.0, v)) * side

    def y_px(v):
        return oy + side - max(0.0, min(1.0, v)) * side

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;fill:#0f172a;} '
        '.sub{fill:#475569;font-size:12px;} .tick{fill:#475569;font-size:11px;} .axis{stroke:#cbd5e1;stroke-width:1;} '
        '.grid{stroke:#e2e8f0;stroke-width:1;stroke-dasharray:3,3;} .legend{font-size:11.5px;}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{ml}" y="28" font-size="16" font-weight="700">{_esc(title)}</text>',
    ]
    if subtitle:
        parts.append(f'<text x="{ml}" y="48" class="sub">{_esc(subtitle)}</text>')

    for t in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xp, yp = x_px(t), y_px(t)
        parts.append(f'<line x1="{ox:.1f}" y1="{yp:.1f}" x2="{ox+side:.1f}" y2="{yp:.1f}" class="grid"/>')
        parts.append(f'<line x1="{xp:.1f}" y1="{oy:.1f}" x2="{xp:.1f}" y2="{oy+side:.1f}" class="grid"/>')
        parts.append(f'<text x="{ox-10:.1f}" y="{yp+4:.1f}" text-anchor="end" class="tick">{t:.1f}</text>')
        parts.append(f'<text x="{xp:.1f}" y="{oy+side+18:.1f}" text-anchor="middle" class="tick">{t:.1f}</text>')

    # Perfect calibration diagonal
    parts.append(f'<line x1="{x_px(0):.1f}" y1="{y_px(0):.1f}" x2="{x_px(1):.1f}" y2="{y_px(1):.1f}" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="5,5"/>')
    parts.append(f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{side:.1f}" height="{side:.1f}" fill="none" class="axis"/>')
    parts.append(f'<text x="{ox+side/2:.1f}" y="{oy+side+38:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Mean Predicted Confidence</text>')
    parts.append(f'<text x="{ox-48:.1f}" y="{oy+side/2:.1f}" transform="rotate(-90 {ox-48:.1f} {oy+side/2:.1f})" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Empirical Accuracy</text>')

    for idx, s in enumerate(series):
        color = s.get("color") or PALETTE[idx % len(PALETTE)]
        pts = [(x_px(b["conf"]), y_px(b["acc"]), b.get("n", 1)) for b in s["bins"] if b.get("n", 0) > 0]
        if len(pts) >= 2:
            d = " ".join(f"{'M' if j == 0 else 'L'}{x:.1f},{y:.1f}" for j, (x, y, _) in enumerate(pts))
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.3"/>')
        for x, y, n in pts:
            r = min(8.0, 3.0 + math.sqrt(n) * 0.45)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{color}" fill-opacity="0.82" stroke="#ffffff" stroke-width="1.2"/>')

    base_ly = oy + side + 60
    for idx, s in enumerate(series):
        color = s.get("color") or PALETTE[idx % len(PALETTE)]
        label = s["label"]
        lx, r_idx = leg_pos[idx]
        ly = base_ly + r_idx * 18
        parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{color}" stroke-width="2.6"/>')
        parts.append(f'<text x="{lx+24}" y="{ly}" class="legend">{_esc(label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def svg_pareto_scatter(
    *,
    title: str,
    subtitle: str = "",
    points: list[dict],
    x_label: str,
    y_label: str = "Accuracy (%)",
    x_unit: str = "",
    y_unit: str = "%",
    log_x: bool = True,
    width: int = 860,
    height: int = 460,
) -> str:
    """2D Pareto scatter plot (lower X better, higher Y better) with non-dominated frontier."""
    ml, mr, mt, mb = 78, 40, 74, 84
    pw, ph = width - ml - mr, height - mt - mb
    xs = [p["x"] for p in points if p.get("x") is not None and (not log_x or p["x"] > 0)]
    ys = [p["y"] for p in points if p.get("y") is not None]
    if not xs or not ys:
        xs, ys = [1.0, 10.0], [0.0, 100.0]

    if log_x:
        xlo = math.floor(math.log10(min(xs)))
        xhi = math.ceil(math.log10(max(xs)))
        if xhi == xlo:
            xhi = xlo + 1
        xticks = [10 ** p for p in range(xlo, xhi + 1)]
        def x_px(v):
            return ml + ((math.log10(max(v, 10 ** xlo)) - xlo) / (xhi - xlo)) * pw
    else:
        xticks = _nice_ticks(0.0, max(xs) * 1.1, 5)
        xlo, xhi = xticks[0], xticks[-1]
        def x_px(v):
            return ml + ((v - xlo) / max(1e-9, xhi - xlo)) * pw

    yticks = _nice_ticks(0.0, max(100.0, max(ys) * 1.05), 5)
    ylo, yhi = yticks[0], yticks[-1]
    def y_px(v):
        return mt + ph - ((v - ylo) / max(1e-9, yhi - ylo)) * ph

    # Compute Pareto frontier (minimize x, maximize y)
    valid = sorted([p for p in points if p.get("x") is not None and p.get("y") is not None and (not log_x or p["x"] > 0)], key=lambda p: p["x"])
    frontier = []
    best_y = -1e18
    for p in valid:
        if p["y"] > best_y:
            frontier.append(p)
            best_y = p["y"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;fill:#0f172a;} '
        '.sub{fill:#475569;font-size:12px;} .tick{fill:#475569;font-size:11px;} .pt{font-size:11px;font-weight:600;} '
        '.axis{stroke:#cbd5e1;stroke-width:1;} .grid{stroke:#e2e8f0;stroke-width:1;stroke-dasharray:3,3;}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{ml}" y="28" font-size="16" font-weight="700">{_esc(title)}</text>',
    ]
    if subtitle:
        parts.append(f'<text x="{ml}" y="48" class="sub">{_esc(subtitle)}</text>')

    for tv in yticks:
        yp = y_px(tv)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" class="grid"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" class="tick">{_esc(_fmt_num(tv, y_unit))}</text>')
    for tv in xticks:
        xp = x_px(tv)
        parts.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" class="grid"/>')
        parts.append(f'<text x="{xp:.1f}" y="{mt+ph+20}" text-anchor="middle" class="tick">{_esc(_fmt_num(tv, x_unit))}</text>')

    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" class="axis"/>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" class="axis"/>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{mt+ph+46}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{_esc(x_label)}</text>')
    parts.append(f'<text x="18" y="{mt+ph/2:.1f}" transform="rotate(-90 18 {mt+ph/2:.1f})" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{_esc(y_label)}</text>')

    if len(frontier) >= 2:
        d = " ".join(f"{'M' if i == 0 else 'L'}{x_px(p['x']):.1f},{y_px(p['y']):.1f}" for i, p in enumerate(frontier))
        parts.append(f'<path d="{d}" fill="none" stroke="#1d4ed8" stroke-width="2" stroke-dasharray="6,4" opacity="0.7"/>')

    for idx, p in enumerate(valid):
        color = p.get("color") or PALETTE[idx % len(PALETTE)]
        xp, yp = x_px(p["x"]), y_px(p["y"])
        parts.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="6.5" fill="{color}" stroke="#ffffff" stroke-width="1.8"/>')
        anchor = "end" if xp > ml + pw * 0.72 else "start"
        dx = -10 if anchor == "end" else 10
        dy = -8 if idx % 2 == 0 else 15
        parts.append(f'<text x="{xp+dx:.1f}" y="{yp+dy:.1f}" text-anchor="{anchor}" class="pt" fill="{color}">{_esc(p["label"])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)
