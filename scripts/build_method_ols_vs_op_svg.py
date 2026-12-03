from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def map_pt(pt: np.ndarray, M: np.ndarray, cx: float, cy: float, scale: float) -> tuple[float, float]:
    v = M @ pt
    # SVG y-axis is downward
    return cx + v[0] * scale, cy - v[1] * scale


def make_transformed_grid(
    M: np.ndarray,
    cx: float,
    cy: float,
    scale: float,
    clip_id: str,
    stroke: str = "#E5E2DA",
) -> str:
    lines = [f'<g clip-path="url(#{clip_id})">']
    coords = np.linspace(-1.5, 1.5, 7)
    t = np.linspace(-1.6, 1.6, 25)
    # Vertical grid lines x = const
    for c in coords:
        pts = [map_pt(np.array([c, y]), M, cx, cy, scale) for y in t]
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        lw = "1.2" if abs(c) < 1e-6 else "0.85"
        col = "#CFCBC2" if abs(c) < 1e-6 else stroke
        lines.append(f'  <path d="{d}" fill="none" stroke="{col}" stroke-width="{lw}"/>')
    # Horizontal grid lines y = const
    for c in coords:
        pts = [map_pt(np.array([x, c]), M, cx, cy, scale) for x in t]
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        lw = "1.2" if abs(c) < 1e-6 else "0.85"
        col = "#CFCBC2" if abs(c) < 1e-6 else stroke
        lines.append(f'  <path d="{d}" fill="none" stroke="{col}" stroke-width="{lw}"/>')
    lines.append("</g>")
    return "\n".join(lines)


def make_transformed_circle(
    M: np.ndarray,
    cx: float,
    cy: float,
    scale: float,
    fill: str,
    stroke: str,
    fill_opacity: float = 0.42,
    stroke_width: float = 2.0,
) -> str:
    thetas = np.linspace(0, 2 * math.pi, 120, endpoint=False)
    pts = [map_pt(np.array([math.cos(th), math.sin(th)]), M, cx, cy, scale) for th in thetas]
    d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"
    return (
        f'<path d="{d}" fill="{fill}" fill-opacity="{fill_opacity}" '
        f'stroke="{stroke}" stroke-width="{stroke_width}" stroke-linejoin="round"/>'
    )


def make_angle_arc(
    v1: np.ndarray,
    v2: np.ndarray,
    cx: float,
    cy: float,
    radius_px: float,
    color: str,
    label: str,
    label_offset: float = 16.0,
) -> str:
    # Angles in standard math coords (CCW from +x)
    a1 = math.atan2(v1[1], v1[0])
    a2 = math.atan2(v2[1], v2[0])
    # Ensure short arc from a1 to a2
    diff = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
    if diff < 0:
        a1, a2 = a2, a1
        diff = -diff
    ts = np.linspace(a1, a1 + diff, 24)
    pts = [(cx + radius_px * math.cos(t), cy - radius_px * math.sin(t)) for t in ts]
    d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    amid = a1 + diff / 2.0
    lx = cx + (radius_px + label_offset) * math.cos(amid)
    ly = cy - (radius_px + label_offset) * math.sin(amid) + 4.0
    return (
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6"/>\n'
        f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#000000">{label}</text>'
    )


def make_vector_arrow(
    cx: float,
    cy: float,
    px: float,
    py: float,
    color: str,
    marker_id: str,
    lw: float = 2.4,
) -> str:
    # Shorten slightly so arrowhead sits cleanly on the point
    dx, dy = px - cx, py - cy
    dist = math.hypot(dx, dy)
    if dist > 8:
        px2 = cx + dx * (dist - 5.0) / dist
        py2 = cy + dy * (dist - 5.0) / dist
    else:
        px2, py2 = px, py
    return (
        f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{px2:.1f}" y2="{py2:.1f}" '
        f'stroke="{color}" stroke-width="{lw}" stroke-linecap="round" marker-end="url(#{marker_id})"/>'
    )


def build_svg() -> Path:
    W, H = 1280, 412

    # Panel geometry (3 equal editorial cards, no top suptitle -> caption in LaTeX)
    card_w = 368
    card_h = 378
    card_y = 16
    xs = [24, 456, 888]
    cxs = [x + card_w / 2 for x in xs]
    cy = 196
    scale = 76.0

    # Two representative unit embedding vectors in source space (angle = 55 deg)
    th1 = math.radians(18.0)
    th2 = math.radians(73.0)
    u1 = np.array([math.cos(th1), math.sin(th1)])
    u2 = np.array([math.cos(th2), math.sin(th2)])

    # 1. Identity (Source Space)
    M_src = np.eye(2)

    # 2. Orthogonal Procrustes: pure rigid rotation by +48 deg (s1 = s2 = 1.0)
    rot_op = math.radians(48.0)
    M_op = np.array([
        [math.cos(rot_op), -math.sin(rot_op)],
        [math.sin(rot_op),  math.cos(rot_op)],
    ])

    # 3. Ordinary Least Squares: rotation + anisotropic scaling & shear (s1 = 1.48, s2 = 0.50)
    rot_out = math.radians(32.0)
    R_out = np.array([
        [math.cos(rot_out), -math.sin(rot_out)],
        [math.sin(rot_out),  math.cos(rot_out)],
    ])
    S_ols = np.diag([1.48, 0.50])
    rot_in = math.radians(-18.0)
    R_in = np.array([
        [math.cos(rot_in), -math.sin(rot_in)],
        [math.sin(rot_in),  math.cos(rot_in)],
    ])
    M_ols = R_out @ S_ols @ R_in

    # Mapped vectors
    op_u1, op_u2 = M_op @ u1, M_op @ u2
    ols_u1, ols_u2 = M_ols @ u1, M_ols @ u2

    # Screen coords
    p_src1 = map_pt(u1, M_src, cxs[0], cy, scale)
    p_src2 = map_pt(u2, M_src, cxs[0], cy, scale)

    p_op1 = map_pt(u1, M_op, cxs[1], cy, scale)
    p_op2 = map_pt(u2, M_op, cxs[1], cy, scale)

    p_ols1 = map_pt(u1, M_ols, cxs[2], cy, scale)
    p_ols2 = map_pt(u2, M_ols, cxs[2], cy, scale)

    # Reference dashed unit circle helper
    def ref_unit_circle(cx_i: float) -> str:
        return f'<circle cx="{cx_i:.1f}" cy="{cy:.1f}" r="{scale:.1f}" fill="none" stroke="#B8B3AA" stroke-width="1.2" stroke-dasharray="5 4"/>'

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#FFFFFF; font-family: Arial, Helvetica, sans-serif;">
  <defs>
    <clipPath id="clip0"><rect x="{xs[0]+18}" y="68" width="{card_w-36}" height="246" rx="10"/></clipPath>
    <clipPath id="clip1"><rect x="{xs[1]+18}" y="68" width="{card_w-36}" height="246" rx="10"/></clipPath>
    <clipPath id="clip2"><rect x="{xs[2]+18}" y="68" width="{card_w-36}" height="246" rx="10"/></clipPath>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#3B5E82"/>
    </marker>
    <marker id="arrSage" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#3E6B52"/>
    </marker>
    <marker id="arrOrange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#B85334"/>
    </marker>
    <marker id="arrGray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#4A4A4A"/>
    </marker>
  </defs>

  <!-- Pure white canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>



  <!-- ===================================================================== -->
  <!-- PANEL A: SOURCE EMBEDDING SPACE                                       -->
  <!-- ===================================================================== -->
  <g id="panel-source">
    <rect x="{xs[0]}" y="{card_y}" width="{card_w}" height="{card_h}" rx="14" fill="#F7F5F0"/>
    <text x="{xs[0]+20}" y="{card_y+27}" font-size="13.2" font-weight="700" fill="#000000">A. Source Space (Input)</text>
    <text x="{xs[0]+20}" y="{card_y+44}" font-size="10.8" fill="#000000">Unit circle with orthogonal grid &amp; angle &#952;</text>

    <!-- Inner white plot frame -->
    <rect x="{xs[0]+18}" y="68" width="{card_w-36}" height="246" rx="10" fill="#FFFFFF"/>
    {make_transformed_grid(M_src, cxs[0], cy, scale, "clip0")}
    {make_transformed_circle(M_src, cxs[0], cy, scale, "#D6E4F0", "#3B5E82", fill_opacity=0.45, stroke_width=2.1)}
    {make_angle_arc(u1, u2, cxs[0], cy, 29.0, "#3B5E82", "&#952;", label_offset=14.0)}
    {make_vector_arrow(cxs[0], cy, p_src1[0], p_src1[1], "#3B5E82", "arrBlue")}
    {make_vector_arrow(cxs[0], cy, p_src2[0], p_src2[1], "#3B5E82", "arrBlue")}
    <circle cx="{cxs[0]:.1f}" cy="{cy:.1f}" r="3.2" fill="#000000"/>
    <circle cx="{p_src1[0]:.1f}" cy="{p_src1[1]:.1f}" r="4.2" fill="#3B5E82" stroke="#FFFFFF" stroke-width="1.1"/>
    <circle cx="{p_src2[0]:.1f}" cy="{p_src2[1]:.1f}" r="4.2" fill="#3B5E82" stroke="#FFFFFF" stroke-width="1.1"/>
    <text x="{p_src1[0]+14:.1f}" y="{p_src1[1]+4:.1f}" font-size="11.8" font-weight="700" fill="#000000">x<tspan dy="3" font-size="8.8">1</tspan></text>
    <text x="{p_src2[0]+10:.1f}" y="{p_src2[1]-8:.1f}" font-size="11.8" font-weight="700" fill="#000000">x<tspan dy="3" font-size="8.8">2</tspan></text>

    <!-- Footer Pill -->
    <rect x="{xs[0]+18}" y="324" width="{card_w-36}" height="56" rx="9" fill="#D6E4F0"/>
    <text x="{cxs[0]:.1f}" y="347" text-anchor="middle" font-size="11.4" font-weight="700" fill="#000000">Normalized Embeddings ||x|| = 1</text>
    <text x="{cxs[0]:.1f}" y="366" text-anchor="middle" font-size="10.4" fill="#000000">Similarity = cos(&#952;) = x<tspan dy="2.5" font-size="8.0">1</tspan><tspan dy="-6" font-size="8.0">T</tspan><tspan dy="3.5"> x</tspan><tspan dy="2.5" font-size="8.0">2</tspan></text>
  </g>

  <!-- Connector A -> B -->
  <line x1="{xs[0]+card_w+8}" y1="{cy}" x2="{xs[1]-10}" y2="{cy}" stroke="#4A4A4A" stroke-width="2.0" marker-end="url(#arrGray)"/>
  <text x="{(xs[0]+card_w+xs[1])/2:.1f}" y="{cy-12}" text-anchor="middle" font-size="11.2" font-weight="700" fill="#000000">W<tspan dy="3" font-size="8.4">OP</tspan></text>

  <!-- ===================================================================== -->
  <!-- PANEL B: ORTHOGONAL PROCRUSTES (ROTATION ONLY)                        -->
  <!-- ===================================================================== -->
  <g id="panel-op">
    <rect x="{xs[1]}" y="{card_y}" width="{card_w}" height="{card_h}" rx="14" fill="#F7F5F0"/>
    <text x="{xs[1]+20}" y="{card_y+27}" font-size="13.2" font-weight="700" fill="#000000">B. Orthogonal Procrustes (W<tspan dy="3" font-size="9.5">OP</tspan><tspan dy="-3">)</tspan></text>
    <text x="{xs[1]+20}" y="{card_y+44}" font-size="10.8" fill="#000000">Rigid rotation only (W<tspan dy="-3" font-size="8.2">T</tspan><tspan dy="3">W = I, s</tspan><tspan dy="2.5" font-size="8.2">1</tspan><tspan dy="-2.5"> = s</tspan><tspan dy="2.5" font-size="8.2">2</tspan><tspan dy="-2.5"> = 1)</tspan></text>

    <!-- Inner white plot frame -->
    <rect x="{xs[1]+18}" y="68" width="{card_w-36}" height="246" rx="10" fill="#FFFFFF"/>
    {make_transformed_grid(M_op, cxs[1], cy, scale, "clip1")}
    {make_transformed_circle(M_op, cxs[1], cy, scale, "#D3E7DA", "#3E6B52", fill_opacity=0.52, stroke_width=2.1)}
    <!-- Curved rotation indicator arrow in open bottom-right quadrant -->
    <path d="M {cxs[1]+56:.1f} {cy+72:.1f} A 92 92 0 0 0 {cxs[1]+90:.1f} {cy+12:.1f}" fill="none" stroke="#3E6B52" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arrSage)"/>
    <text x="{cxs[1]+104:.1f}" y="{cy+62:.1f}" text-anchor="middle" font-size="10.4" font-weight="700" fill="#000000">Rotate</text>

    {make_angle_arc(op_u1, op_u2, cxs[1], cy, 29.0, "#3E6B52", "&#952;", label_offset=14.0)}
    {make_vector_arrow(cxs[1], cy, p_op1[0], p_op1[1], "#3E6B52", "arrSage")}
    {make_vector_arrow(cxs[1], cy, p_op2[0], p_op2[1], "#3E6B52", "arrSage")}
    <circle cx="{cxs[1]:.1f}" cy="{cy:.1f}" r="3.2" fill="#000000"/>
    <circle cx="{p_op1[0]:.1f}" cy="{p_op1[1]:.1f}" r="4.2" fill="#3E6B52" stroke="#FFFFFF" stroke-width="1.1"/>
    <circle cx="{p_op2[0]:.1f}" cy="{p_op2[1]:.1f}" r="4.2" fill="#3E6B52" stroke="#FFFFFF" stroke-width="1.1"/>
    <text x="{p_op1[0]+10:.1f}" y="{p_op1[1]-6:.1f}" text-anchor="start" font-size="11.4" font-weight="700" fill="#000000">W<tspan dy="2.5" font-size="8.2">OP</tspan><tspan dy="-2.5">x</tspan><tspan dy="2.5" font-size="8.2">1</tspan></text>
    <text x="{p_op2[0]-10:.1f}" y="{p_op2[1]-8:.1f}" text-anchor="end" font-size="11.4" font-weight="700" fill="#000000">W<tspan dy="2.5" font-size="8.2">OP</tspan><tspan dy="-2.5">x</tspan><tspan dy="2.5" font-size="8.2">2</tspan></text>

    <!-- Footer Pill -->
    <rect x="{xs[1]+18}" y="324" width="{card_w-36}" height="56" rx="9" fill="#D3E7DA"/>
    <text x="{cxs[1]:.1f}" y="347" text-anchor="middle" font-size="11.4" font-weight="700" fill="#000000">Preserves Shape, Lengths &amp; Angles</text>
    <text x="{cxs[1]:.1f}" y="366" text-anchor="middle" font-size="10.4" fill="#000000">||W<tspan dy="2.5" font-size="8.0">OP</tspan><tspan dy="-2.5">x|| = ||x||   |   cos(&#952;) unchanged</tspan></text>
  </g>

  <!-- Connector B -> C (versus badge) -->
  <rect x="{(xs[1]+card_w+xs[2])/2 - 18:.1f}" y="{cy-14}" width="36" height="28" rx="14" fill="#EAE6DF"/>
  <text x="{(xs[1]+card_w+xs[2])/2:.1f}" y="{cy+4}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#000000">vs.</text>

  <!-- ===================================================================== -->
  <!-- PANEL C: ORDINARY LEAST SQUARES (ROTATION + SCALING & SHEAR)          -->
  <!-- ===================================================================== -->
  <g id="panel-ols">
    <rect x="{xs[2]}" y="{card_y}" width="{card_w}" height="{card_h}" rx="14" fill="#F7F5F0"/>
    <text x="{xs[2]+20}" y="{card_y+27}" font-size="13.2" font-weight="700" fill="#000000">C. Ordinary Least Squares (W<tspan dy="3" font-size="9.5">OLS</tspan><tspan dy="-3">)</tspan></text>
    <text x="{xs[2]+20}" y="{card_y+44}" font-size="10.8" fill="#000000">Rotation + anisotropic scaling &amp; shear (s<tspan dy="2.5" font-size="8.2">1</tspan><tspan dy="-2.5"> &#8800; s</tspan><tspan dy="2.5" font-size="8.2">2</tspan><tspan dy="-2.5">)</tspan></text>

    <!-- Inner white plot frame -->
    <rect x="{xs[2]+18}" y="68" width="{card_w-36}" height="246" rx="10" fill="#FFFFFF"/>
    {make_transformed_grid(M_ols, cxs[2], cy, scale, "clip2")}
    {ref_unit_circle(cxs[2])}
    {make_transformed_circle(M_ols, cxs[2], cy, scale, "#F6DEC9", "#B85334", fill_opacity=0.58, stroke_width=2.1)}
    <!-- Principal stretch/compress labels positioned cleanly in open margins -->
    <text x="{cxs[2]+96:.1f}" y="{cy-100:.1f}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#000000">Stretch (s<tspan dy="2.5" font-size="7.8">1</tspan><tspan dy="-2.5"> &gt; 1)</tspan></text>
    <text x="{cxs[2]-92:.1f}" y="{cy-46:.1f}" text-anchor="middle" font-size="10.0" font-weight="700" fill="#000000">Squash (s<tspan dy="2.5" font-size="7.8">2</tspan><tspan dy="-2.5"> &lt; 1)</tspan></text>

    {make_angle_arc(ols_u1, ols_u2, cxs[2], cy, 34.0, "#B85334", "&#952;'", label_offset=14.0)}
    {make_vector_arrow(cxs[2], cy, p_ols1[0], p_ols1[1], "#B85334", "arrOrange")}
    {make_vector_arrow(cxs[2], cy, p_ols2[0], p_ols2[1], "#B85334", "arrOrange")}
    <circle cx="{cxs[2]:.1f}" cy="{cy:.1f}" r="3.2" fill="#000000"/>
    <circle cx="{p_ols1[0]:.1f}" cy="{p_ols1[1]:.1f}" r="4.2" fill="#B85334" stroke="#FFFFFF" stroke-width="1.1"/>
    <circle cx="{p_ols2[0]:.1f}" cy="{p_ols2[1]:.1f}" r="4.2" fill="#B85334" stroke="#FFFFFF" stroke-width="1.1"/>
    <text x="{p_ols1[0]-4:.1f}" y="{p_ols1[1]+20:.1f}" text-anchor="middle" font-size="11.0" font-weight="700" fill="#000000">W<tspan dy="2.5" font-size="8.0">OLS</tspan><tspan dy="-2.5">x</tspan><tspan dy="2.5" font-size="8.0">1</tspan></text>
    <text x="{p_ols2[0]-6:.1f}" y="{p_ols2[1]-12:.1f}" text-anchor="end" font-size="11.0" font-weight="700" fill="#000000">W<tspan dy="2.5" font-size="8.0">OLS</tspan><tspan dy="-2.5">x</tspan><tspan dy="2.5" font-size="8.0">2</tspan></text>

    <!-- Footer Pill -->
    <rect x="{xs[2]+18}" y="324" width="{card_w-36}" height="56" rx="9" fill="#F6DEC9"/>
    <text x="{cxs[2]:.1f}" y="347" text-anchor="middle" font-size="11.4" font-weight="700" fill="#000000">Distorts Lengths, Grid &amp; Angles</text>
    <text x="{cxs[2]:.1f}" y="366" text-anchor="middle" font-size="10.4" fill="#000000">||W<tspan dy="2.5" font-size="8.0">OLS</tspan><tspan dy="-2.5">x|| &#8800; ||x||   |   &#952;' &#8800; &#952; (breaks cosine)</tspan></text>
  </g>
</svg>
"""

    svg_path = OUT_DIR / "fig_method_ols_vs_procrustes.svg"
    svg_path.write_text(svg, encoding="utf-8")

    html_wrapper = OUT_DIR / "_tmp_method_print.html"
    raw_pdf = OUT_DIR / "_tmp_method_raw.pdf"
    final_pdf = OUT_DIR / "fig_method_ols_vs_procrustes.pdf"
    final_png = OUT_DIR / "fig_method_ols_vs_procrustes.png"

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ size: {W}px {H}px; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: {W}px; height: {H}px; overflow: hidden; background: #FFFFFF; }}
  svg {{ display: block; width: {W}px; height: {H}px; }}
</style>
</head>
<body>
{svg}
</body>
</html>"""
    html_wrapper.write_text(html, encoding="utf-8")

    edge_candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    edge_bin = next((p for p in edge_candidates if p.exists()), None)
    if edge_bin is None:
        raise FileNotFoundError("Microsoft Edge not found for SVG->PDF export")

    subprocess.run(
        [
            str(edge_bin),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={raw_pdf.resolve()}",
            html_wrapper.resolve().as_uri(),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    doc = fitz.open(str(raw_pdf))
    page = doc[0]
    pix = page.get_pixmap(dpi=240, alpha=False)
    pix.save(str(final_png))
    doc.save(str(final_pdf))
    doc.close()

    html_wrapper.unlink(missing_ok=True)
    raw_pdf.unlink(missing_ok=True)
    print(f"Exported {svg_path.name}, {final_pdf.name}, {final_png.name} ({pix.width}x{pix.height})")
    return final_png


if __name__ == "__main__":
    build_svg()
