from __future__ import annotations

import base64
import io
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "report" / "figures" / "assets"
OUT_DIR = ROOT / "report" / "figures"


def encode_photo_b64(path: Path, size: tuple[int, int] = (240, 172)) -> str:
    im = Image.open(path).convert("RGB")
    im = ImageOps.fit(im, size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_waveform_bars(x: float, y: float, w: float, h: float, color: str, mode: str, seed: int) -> str:
    rng = np.random.default_rng(seed)
    n = 30
    ts = np.linspace(0.0, 1.0, n)
    if mode == "bark":
        env = (
            0.95 * np.exp(-((ts - 0.20) / 0.085) ** 2)
            + 0.86 * np.exp(-((ts - 0.52) / 0.09) ** 2)
            + 0.74 * np.exp(-((ts - 0.81) / 0.075) ** 2)
        )
    elif mode == "guitar":
        env = np.where(ts < 0.14, ts / 0.14, np.exp(-2.6 * (ts - 0.14))) * (0.78 + 0.22 * np.sin(16 * ts))
    else:
        env = 0.42 + 0.48 * np.abs(np.sin(4.2 * math.pi * ts))

    amps = np.clip(env * rng.uniform(0.76, 1.04, size=n), 0.10, 0.95) * (h * 0.43)
    yc = y + h / 2.0
    xs = np.linspace(x + 6, x + w - 6, n)
    parts = [
        f'<line x1="{x + 3:.1f}" y1="{yc:.1f}" x2="{x + w - 3:.1f}" y2="{yc:.1f}" stroke="#D6D3CE" stroke-width="0.9"/>'
    ]
    for xi, ai in zip(xs, amps):
        parts.append(
            f'<line x1="{xi:.1f}" y1="{yc - ai:.1f}" x2="{xi:.1f}" y2="{yc + ai:.1f}" '
            f'stroke="{color}" stroke-width="2.1" stroke-linecap="round"/>'
        )
    return "\n".join(parts)


def make_snowflake(cx: float, cy: float, r: float, color: str) -> str:
    lines = []
    for deg in (0, 60, 120):
        rad = math.radians(deg)
        dx, dy = r * math.cos(rad), r * math.sin(rad)
        lines.append(
            f'<line x1="{cx - dx:.1f}" y1="{cy - dy:.1f}" x2="{cx + dx:.1f}" y2="{cy + dy:.1f}" '
            f'stroke="{color}" stroke-width="1.4" stroke-linecap="round"/>'
        )
        for sgn in (-1, 1):
            bx, by = cx + sgn * 0.56 * dx, cy + sgn * 0.56 * dy
            for branch in (rad + math.radians(36), rad - math.radians(36)):
                lines.append(
                    f'<line x1="{bx:.1f}" y1="{by:.1f}" '
                    f'x2="{bx - sgn * 3.2 * math.cos(branch):.1f}" y2="{by - sgn * 3.2 * math.sin(branch):.1f}" '
                    f'stroke="{color}" stroke-width="1.1" stroke-linecap="round"/>'
                )
    return "\n".join(lines)


def make_trapezoid_encoder(x: float, yc: float, w: float, hl: float, hr: float, fill: str, stroke: str, l1: str, l2: str) -> str:
    y1, y2 = yc - hl / 2, yc + hl / 2
    y3, y4 = yc - hr / 2, yc + hr / 2
    pts = f"{x:.1f},{y1:.1f} {x + w:.1f},{y3:.1f} {x + w:.1f},{y4:.1f} {x:.1f},{y2:.1f}"
    snow = make_snowflake(x + 20, y1 + 17, 6.8, stroke)
    tx = x + w * 0.54
    return f"""<g class="encoder">
  <polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.4" stroke-linejoin="round"/>
  {snow}
  <text x="{tx:.1f}" y="{yc - 4:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#000000">{l1}</text>
  <text x="{tx:.1f}" y="{yc + 13:.1f}" text-anchor="middle" font-size="10.2" font-weight="400" fill="#000000">{l2}</text>
</g>"""


def make_token_strip(x: float, yc: float, colors: list[str], top_svg: str, bot_txt: str) -> tuple[str, float]:
    step = 18.0
    w = len(colors) * step + 14.0
    h = 28.0
    items = [
        f'<rect x="{x:.1f}" y="{yc - h/2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="#FFFFFF" stroke="#CFCBC4" stroke-width="1.1"/>'
    ]
    for i, col in enumerate(colors):
        cx = x + 14.0 + i * step
        if col == "dots":
            for d in (-4.5, 0.0, 4.5):
                items.append(f'<circle cx="{cx + d:.1f}" cy="{yc:.1f}" r="1.5" fill="#000000"/>')
        else:
            items.append(f'<circle cx="{cx:.1f}" cy="{yc:.1f}" r="6.6" fill="{col}"/>')
    mid = x + w / 2.0
    items.append(f'<text x="{mid:.1f}" y="{yc - 20:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#000000">{top_svg}</text>')
    if bot_txt:
        items.append(f'<text x="{mid:.1f}" y="{yc + 27:.1f}" text-anchor="middle" font-size="10.2" fill="#000000">{bot_txt}</text>')
    return "<g>\n" + "\n".join(items) + "\n</g>", x + w


def make_cone_patch(
    ox: float,
    oy: float,
    cap_x: float,
    cap_y: float,
    rx: float,
    ry: float,
    rot_deg: float,
    fill_light: str,
    stroke_col: str,
    dot_col: str,
    seed: int,
    n_dots: int = 8,
    draw_cone_rays: bool = True,
) -> str:
    """Render a 3D perspective cone from origin (ox, oy) to an elliptical surface cap with embedding dots."""
    rad = math.radians(rot_deg)
    # Major axis endpoints of the rotated ellipse (rx is perpendicular to cone axis)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -math.sin(rad), math.cos(rad)
    e1x, e1y = cap_x + rx * ux, cap_y + rx * uy
    e2x, e2y = cap_x - rx * ux, cap_y - rx * uy

    parts = []
    if draw_cone_rays:
        parts.append(
            f'<polygon points="{ox:.1f},{oy:.1f} {e1x:.1f},{e1y:.1f} {e2x:.1f},{e2y:.1f}" '
            f'fill="{fill_light}" fill-opacity="0.34" stroke="none"/>'
        )
        parts.append(
            f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{e1x:.1f}" y2="{e1y:.1f}" stroke="{stroke_col}" stroke-width="0.95" stroke-opacity="0.55" stroke-dasharray="2.5 2"/>'
        )
        parts.append(
            f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{e2x:.1f}" y2="{e2y:.1f}" stroke="{stroke_col}" stroke-width="0.95" stroke-opacity="0.55" stroke-dasharray="2.5 2"/>'
        )

    # Surface elliptical cap
    parts.append(
        f'<ellipse cx="{cap_x:.1f}" cy="{cap_y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" '
        f'transform="rotate({rot_deg:.1f} {cap_x:.1f} {cap_y:.1f})" '
        f'fill="{fill_light}" fill-opacity="0.72" stroke="{stroke_col}" stroke-width="1.3"/>'
    )

    # Deterministic scattered embedding points inside the elliptical cap
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * math.pi, n_dots, endpoint=False) + rng.uniform(-0.25, 0.25, size=n_dots)
    radii = rng.uniform(0.28, 0.78, size=n_dots)
    for a, rr in zip(angles, radii):
        lx = rr * rx * math.cos(a)
        ly = rr * ry * math.sin(a)
        px = cap_x + lx * ux + ly * vx
        py = cap_y + lx * uy + ly * vy
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.2" fill="{dot_col}" fill-opacity="0.92"/>')

    # Centroid marker
    parts.append(f'<circle cx="{cap_x:.1f}" cy="{cap_y:.1f}" r="3.1" fill="{stroke_col}" stroke="#FFFFFF" stroke-width="0.9"/>')
    return "\n".join(parts)


def make_sphere_shell(cx: float, cy: float, r: float) -> str:
    """Clean 3D-shaded unit hypersphere shell with subtle latitude/longitude wireframe."""
    return f"""<g class="hypersphere-shell">
      <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="url(#sphereGrad)" stroke="#BFB9B0" stroke-width="1.35"/>
      <ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{r * 0.98:.1f}" ry="{r * 0.30:.1f}" fill="none" stroke="#D8D4CC" stroke-width="0.95" stroke-dasharray="3.5 3"/>
      <ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{r * 0.34:.1f}" ry="{r * 0.98:.1f}" fill="none" stroke="#E2DFD7" stroke-width="0.85" stroke-dasharray="3.5 3"/>
      <circle cx="{cx:.1f}" cy="{cy + r * 0.12:.1f}" r="2.3" fill="#5C5C5C"/>
    </g>"""


def build_svg() -> Path:
    dog_b64 = encode_photo_b64(ASSETS_DIR / "dog.jpg")
    guitar_b64 = encode_photo_b64(ASSETS_DIR / "guitar.jpg")
    train_b64 = encode_photo_b64(ASSETS_DIR / "train.jpg")

    W, H = 1480, 740

    blue_tokens = ["#3B5E82", "#5B7FA6", "#88A7C7", "dots", "#B5CBE0"]
    sage_tokens = ["#457359", "#6E9C82", "#97BCA7", "dots", "#BFE0CC"]

    # Stage 1 token strips
    s1_xt_svg, s1_xt_end = make_token_strip(
        508, 128, blue_tokens,
        'X<tspan dy="3" font-size="8.8">txt</tspan><tspan dy="-3"> &#8712; R</tspan><tspan dy="-4" font-size="8.5">N&#215;512</tspan>',
        "PR = 12.1 (narrow)",
    )
    s1_yt_svg, s1_yt_end = make_token_strip(
        508, 252, sage_tokens,
        'Y<tspan dy="3" font-size="8.8">txt</tspan><tspan dy="-3"> &#8712; R</tspan><tspan dy="-4" font-size="8.5">N&#215;512</tspan>',
        "PR = 38.7 (broad)",
    )

    # Stage 2 token strips
    s2_xa_svg, s2_xa_end = make_token_strip(
        508, 496, blue_tokens,
        'X<tspan dy="3" font-size="8.8">aud</tspan><tspan dy="-3"> (512-d)</tspan>',
        "PR = 24.3",
    )
    s2_yi_svg, s2_yi_end = make_token_strip(
        508, 648, sage_tokens,
        'Y<tspan dy="3" font-size="8.8">img</tspan><tspan dy="-3"> (512-d)</tspan>',
        "PR = 61.4",
    )

    # Stacked Text Anchor Cards (3 layered offset cards in Stage 1)
    # Back card (T3), Middle card (T2), Front card (T1)
    stacked_text_cards = f"""
    <g id="stacked-text-anchors">
      <!-- Back card: Train -->
      <rect x="66" y="96" width="206" height="58" rx="9" fill="#EDEAE3" stroke="#C9C4BC" stroke-width="1.1"/>
      <text x="80" y="114" font-size="9.5" fill="#4A4A4A">"Train moving on tracks"</text>
      <!-- Middle card: Guitar -->
      <rect x="54" y="124" width="206" height="58" rx="9" fill="#F6F4EF" stroke="#BFB9B0" stroke-width="1.1"/>
      <text x="68" y="142" font-size="9.8" fill="#292929">"Acoustic guitar melody"</text>
      <!-- Front hero card: Dog -->
      <rect x="42" y="154" width="212" height="72" rx="10" fill="#FFFFFF" stroke="#8E887E" stroke-width="1.3"/>
      <rect x="54" y="166" width="46" height="19" rx="5" fill="#F5D5C0"/>
      <text x="77" y="179.5" text-anchor="middle" font-size="9.8" font-weight="700" fill="#000000">Text i</text>
      <text x="54" y="202" font-size="11.2" font-weight="700" fill="#000000">"Dog barking repeatedly"</text>
      <text x="54" y="217" font-size="9.5" fill="#3A3A3A">Same string fed to both encoders</text>
      <!-- Stack caption -->
      <text x="154" y="252" text-anchor="middle" font-size="11.5" font-weight="700" fill="#000000">Shared Text Anchors</text>
      <text x="154" y="269" text-anchor="middle" font-size="10.2" fill="#000000">N = 10,192 basic phrases</text>
    </g>"""

    # Stacked Audio Waveform Cards (Stage 2 top-left)
    wav_back = make_waveform_bars(84, 444, 174, 34, "#7A95B2", "train", 33)
    wav_mid = make_waveform_bars(72, 456, 174, 34, "#D97757", "guitar", 22)
    wav_front = make_waveform_bars(58, 474, 182, 42, "#3B5E82", "bark", 11)
    stacked_audio_cards = f"""
    <g id="stacked-audio">
      <rect x="74" y="438" width="194" height="48" rx="8" fill="#EDEAE3" stroke="#C9C4BC" stroke-width="1.1"/>
      {wav_back}
      <rect x="62" y="452" width="194" height="50" rx="8" fill="#F6F4EF" stroke="#BFB9B0" stroke-width="1.1"/>
      {wav_mid}
      <rect x="48" y="468" width="200" height="56" rx="9" fill="#FFFFFF" stroke="#5B7FA6" stroke-width="1.35"/>
      <rect x="56" y="474" width="34" height="15" rx="4" fill="#D6E4F0"/>
      <text x="73" y="485" text-anchor="middle" font-size="8.8" font-weight="700" fill="#000000">.wav</text>
      {wav_front}
      <text x="154" y="542" text-anchor="middle" font-size="11.2" font-weight="700" fill="#000000">Audio Queries (M = 5,000)</text>
    </g>"""

    # Stacked Real Image Cards (Stage 2 bottom-left)
    stacked_image_cards = f"""
    <g id="stacked-images">
      <!-- Back photo card (Train) -->
      <g transform="translate(116, 566)">
        <rect x="0" y="0" width="136" height="96" rx="9" fill="#FFFFFF" stroke="#C9C4BC" stroke-width="1.2"/>
        <image href="data:image/jpeg;base64,{train_b64}" x="4" y="4" width="128" height="88" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipPhoto)"/>
      </g>
      <!-- Middle photo card (Guitar) -->
      <g transform="translate(84, 582)">
        <rect x="0" y="0" width="136" height="96" rx="9" fill="#FFFFFF" stroke="#B5B0A6" stroke-width="1.2"/>
        <image href="data:image/jpeg;base64,{guitar_b64}" x="4" y="4" width="128" height="88" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipPhoto)"/>
      </g>
      <!-- Front photo card (Dog) -->
      <g transform="translate(50, 598)">
        <rect x="0" y="0" width="136" height="96" rx="9" fill="#FFFFFF" stroke="#6E9C82" stroke-width="1.5"/>
        <image href="data:image/jpeg;base64,{dog_b64}" x="4" y="4" width="128" height="88" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipPhoto)"/>
      </g>
      <text x="154" y="713" text-anchor="middle" font-size="11.2" font-weight="700" fill="#000000">Image Gallery (M = 5,000)</text>
    </g>"""

    # Similarity Matrix 3x3 (Stage 2 right)
    mx0, my0, cell = 1212, 520, 52
    sim_vals = [
        [0.84, 0.12, 0.07],
        [0.10, 0.81, 0.09],
        [0.08, 0.11, 0.79],
    ]
    thumbs = [dog_b64, guitar_b64, train_b64]
    sim_parts = []
    for j, b64 in enumerate(thumbs):
        tx = mx0 + j * cell + 5
        ty = my0 - 38
        sim_parts.append(f'<rect x="{tx:.1f}" y="{ty:.1f}" width="42" height="32" rx="5" fill="#FFFFFF" stroke="#C9C4BC" stroke-width="1.0"/>')
        sim_parts.append(f'<image href="data:image/jpeg;base64,{b64}" x="{tx+2:.1f}" y="{ty+2:.1f}" width="38" height="28" preserveAspectRatio="xMidYMid slice"/>')

    mini_modes = [("bark", 11, "#3B5E82"), ("guitar", 22, "#D97757"), ("train", 33, "#457359")]
    for i, (m_mode, m_seed, m_col) in enumerate(mini_modes):
        ry = my0 + i * cell
        sim_parts.append(f'<rect x="1146" y="{ry + 10:.1f}" width="58" height="32" rx="6" fill="#F7F5F0" stroke="#D6D3CE" stroke-width="0.9"/>')
        sim_parts.append(make_waveform_bars(1148, ry + 12, 54, 28, m_col, m_mode, m_seed))
        for j in range(3):
            cx = mx0 + j * cell
            diag = i == j
            fc = "#D97757" if diag else "#F3F1EC"
            tc = "#FFFFFF" if diag else "#000000"
            fw = "700" if diag else "400"
            sim_parts.append(f'<rect x="{cx + 3:.1f}" y="{ry + 3:.1f}" width="{cell - 6}" height="{cell - 6}" rx="8" fill="{fc}"/>')
            sim_parts.append(f'<text x="{cx + cell/2:.1f}" y="{ry + cell/2 + 4:.1f}" text-anchor="middle" font-size="11.5" font-weight="{fw}" fill="{tc}">{sim_vals[i][j]:.2f}</text>')
    sim_matrix_svg = "\n".join(sim_parts)

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#FFFFFF; font-family: Arial, Helvetica, sans-serif;">
  <defs>
    <radialGradient id="sphereGrad" cx="34%" cy="28%" r="72%">
      <stop offset="0%" stop-color="#FFFFFF"/>
      <stop offset="68%" stop-color="#FAF9F6"/>
      <stop offset="100%" stop-color="#EDEAE2"/>
    </radialGradient>
    <marker id="arrowOrangeStart" viewBox="0 0 10 10" refX="1.5" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto">
      <path d="M 9 1.4 L 0.5 5 L 9 8.6 z" fill="#B85334"/>
    </marker>
    <clipPath id="clipPhoto">
      <rect x="4" y="4" width="128" height="88" rx="7"/>
    </clipPath>
    <marker id="arrowDark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#4A4A4A"/>
    </marker>
    <marker id="arrowOrange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.8" markerHeight="6.8" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#B85334"/>
    </marker>
    <marker id="arrowPlum" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#6D5A88"/>
    </marker>
  </defs>

  <!-- Pure White Canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ===================================================================== -->
  <!-- STAGE 1: ZERO-SHOT TEXT-ANCHOR BRIDGE FITTING                         -->
  <!-- ===================================================================== -->
  <g id="stage1">
    <rect x="18" y="16" width="1444" height="314" rx="16" fill="#F7F5F0"/>
    <rect x="36" y="28" width="68" height="24" rx="6" fill="#D97757"/>
    <text x="70" y="44" text-anchor="middle" font-size="11" font-weight="700" fill="#FFFFFF">STAGE 1</text>
    <text x="116" y="44.5" font-size="13.5" font-weight="700" fill="#000000">Zero-Shot Text-Anchor Bridge Fitting (No Paired Audio&#8211;Image Supervision)</text>

    {stacked_text_cards}

    <!-- Arrows from stacked captions to frozen text encoders -->
    <line x1="254" y1="192" x2="294" y2="192" stroke="#4A4A4A" stroke-width="1.7"/>
    <path d="M 294 192 L 294 128 L 324 128" fill="none" stroke="#4A4A4A" stroke-width="1.7" stroke-linejoin="round" marker-end="url(#arrowDark)"/>
    <path d="M 294 192 L 294 252 L 324 252" fill="none" stroke="#4A4A4A" stroke-width="1.7" stroke-linejoin="round" marker-end="url(#arrowDark)"/>

    <!-- Frozen Text Encoders -->
    {make_trapezoid_encoder(328, 128, 150, 86, 56, "#D6E4F0", "#3B5E82", "CLAP Text", "Frozen RoBERTa")}
    {make_trapezoid_encoder(328, 252, 150, 86, 56, "#D3E7DA", "#457359", "CLIP Text", "Frozen Transformer")}

    <line x1="478" y1="128" x2="504" y2="128" stroke="#4A4A4A" stroke-width="1.7" marker-end="url(#arrowDark)"/>
    <line x1="478" y1="252" x2="504" y2="252" stroke="#4A4A4A" stroke-width="1.7" marker-end="url(#arrowDark)"/>

    {s1_xt_svg}
    {s1_yt_svg}

    <!-- Centering & PCA-k Basis -->
    <path d="M {s1_xt_end:.1f} 128 L 632 128 L 632 162 L 650 162" fill="none" stroke="#4A4A4A" stroke-width="1.7" stroke-linejoin="round" marker-end="url(#arrowDark)"/>
    <path d="M {s1_yt_end:.1f} 252 L 632 252 L 632 218 L 650 218" fill="none" stroke="#4A4A4A" stroke-width="1.7" stroke-linejoin="round" marker-end="url(#arrowDark)"/>

    <rect x="654" y="96" width="214" height="188" rx="14" fill="#F6DEC9"/>
    <text x="761" y="122" text-anchor="middle" font-size="12.5" font-weight="700" fill="#000000">Centering &amp; PCA-k Basis</text>
    <rect x="668" y="136" width="186" height="60" rx="9" fill="#FFFFFF"/>
    <text x="761" y="158" text-anchor="middle" font-size="11.2" font-weight="700" fill="#000000">1. Subtract &#956;<tspan dy="3" font-size="8.5">X,txt</tspan><tspan dy="-3"> , &#956;</tspan><tspan dy="3" font-size="8.5">Y,txt</tspan></text>
    <text x="761" y="180" text-anchor="middle" font-size="10.0" fill="#000000">Zero-mean text anchors</text>
    <rect x="668" y="206" width="186" height="64" rx="9" fill="#FFFFFF"/>
    <text x="761" y="229" text-anchor="middle" font-size="11.2" font-weight="700" fill="#000000">2. Top-k SVD (V<tspan dy="3" font-size="8.5">X,k</tspan><tspan dy="-3"> , V</tspan><tspan dy="3" font-size="8.5">Y,k</tspan><tspan dy="-3">)</tspan></text>
    <text x="761" y="252" text-anchor="middle" font-size="10.0" fill="#000000">Prunes noisy tail (k = 128)</text>

    <line x1="868" y1="190" x2="904" y2="190" stroke="#4A4A4A" stroke-width="1.7" marker-end="url(#arrowDark)"/>

    <!-- Closed-Form Linear Bridge Card -->
    <rect x="908" y="66" width="534" height="246" rx="14" fill="#FFFFFF" stroke="#DFDCD5" stroke-width="1.2"/>
    <text x="1175" y="91" text-anchor="middle" font-size="12.5" font-weight="700" fill="#000000">Closed-Form Linear Bridge on Shared Subspace</text>

    <!-- Left: 3D Unit Hypersphere Isometric Rotation -->
    {make_sphere_shell(1002, 204, 56)}
    {make_cone_patch(1002, 211, 969, 184, 15.5, 8.5, -36, "#D6E4F0", "#3B5E82", "#2C4D6E", seed=101, n_dots=7)}
    {make_cone_patch(1002, 211, 1035, 184, 16.5, 9.0, 36, "#D3E7DA", "#457359", "#2E5B42", seed=202, n_dots=7)}
    <path d="M 976 165 Q 1002 142 1028 165" fill="none" stroke="#B85334" stroke-width="2.1" marker-end="url(#arrowOrange)"/>
    <text x="1002" y="128" text-anchor="middle" font-size="10.8" font-weight="700" fill="#000000">Isometry W<tspan dy="3" font-size="8.2">OP</tspan></text>
    <text x="962" y="214" text-anchor="middle" font-size="9.2" font-weight="700" fill="#2C4D6E">CLAP</text>
    <text x="1042" y="214" text-anchor="middle" font-size="9.2" font-weight="700" fill="#2E5B42">CLIP</text>
    <text x="1002" y="281" text-anchor="middle" font-size="10.2" fill="#000000">Unit Sphere S<tspan dy="-4" font-size="8.2">k&#8722;1</tspan></text>

    <!-- Right: Two Tested Closed-Form Solvers (OP & OLS) -->
    <rect x="1096" y="108" width="328" height="90" rx="10" fill="#D3E7DA"/>
    <rect x="1110" y="120" width="68" height="19" rx="5" fill="#457359"/>
    <text x="1144" y="133.5" text-anchor="middle" font-size="9.2" font-weight="700" fill="#FFFFFF">METHOD 1</text>
    <text x="1186" y="134" font-size="11.5" font-weight="700" fill="#000000">Orthogonal Procrustes</text>
    <text x="1110" y="159" font-size="11.2" font-weight="700" fill="#000000">W<tspan dy="3" font-size="8.5">OP</tspan><tspan dy="-3"> = U V</tspan><tspan dy="-4" font-size="8.5">T</tspan><tspan dy="4">   (W</tspan><tspan dy="-4" font-size="8.5">T</tspan><tspan dy="4">W = I</tspan><tspan dy="3" font-size="8.5">k</tspan><tspan dy="-3">)</tspan></text>
    <text x="1110" y="182" font-size="10.0" fill="#000000">Singular values s<tspan dy="3" font-size="8.0">i</tspan><tspan dy="-3"> = 1 &#8594; preserves cosine</tspan></text>

    <rect x="1096" y="210" width="328" height="86" rx="10" fill="#F8EFEA" stroke="#D97757" stroke-width="1.1"/>
    <rect x="1110" y="221" width="68" height="19" rx="5" fill="#D97757"/>
    <text x="1144" y="234.5" text-anchor="middle" font-size="9.2" font-weight="700" fill="#FFFFFF">METHOD 2</text>
    <text x="1186" y="235" font-size="11.2" font-weight="700" fill="#000000">Ordinary Least Squares</text>
    <text x="1110" y="256" font-size="11.0" fill="#000000">W<tspan dy="3" font-size="8.5">OLS</tspan><tspan dy="-3"> = V</tspan><tspan dy="3" font-size="8.5">X</tspan><tspan dy="-3"> &#931;</tspan><tspan dy="3" font-size="8.5">X</tspan><tspan dy="-7" font-size="8.2">&#8722;1</tspan><tspan dy="4"> U</tspan><tspan dy="3" font-size="8.5">X</tspan><tspan dy="-7" font-size="8.2">T</tspan><tspan dy="4"> Y</tspan></text>
    <text x="1110" y="280" font-size="10.0" fill="#000000">Inverts tiny &#963;<tspan dy="3" font-size="8.0">min</tspan><tspan dy="-3"> &#8594; 369&#215; test MSE blow-up</tspan></text>
  </g>

  <!-- ===================================================================== -->
  <!-- STAGE 2: INDUCTIVE CALIBRATION & BIDIRECTIONAL RETRIEVAL              -->
  <!-- ===================================================================== -->
  <g id="stage2">
    <rect x="18" y="384" width="1444" height="340" rx="16" fill="#F7F5F0"/>
    <rect x="36" y="396" width="68" height="24" rx="6" fill="#6E9C82"/>
    <text x="70" y="412" text-anchor="middle" font-size="11" font-weight="700" fill="#FFFFFF">STAGE 2</text>
    <text x="116" y="412.5" font-size="13.5" font-weight="700" fill="#000000">Inductive Cone-Offset Calibration &amp; Bidirectional Retrieval (Flickr-SoundNet)</text>

    {stacked_audio_cards}
    {stacked_image_cards}

    <!-- Arrows from stacked audio & image inputs -->
    <line x1="256" y1="496" x2="324" y2="496" stroke="#4A4A4A" stroke-width="1.7" marker-end="url(#arrowDark)"/>
    <line x1="252" y1="648" x2="324" y2="648" stroke="#4A4A4A" stroke-width="1.7" marker-end="url(#arrowDark)"/>

    {make_trapezoid_encoder(328, 496, 150, 86, 56, "#D6E4F0", "#3B5E82", "CLAP Audio", "Frozen HTSAT")}
    {make_trapezoid_encoder(328, 648, 150, 86, 56, "#D3E7DA", "#457359", "CLIP Image", "Frozen ViT-B/32")}

    <line x1="478" y1="496" x2="504" y2="496" stroke="#4A4A4A" stroke-width="1.7" marker-end="url(#arrowDark)"/>
    <line x1="478" y1="648" x2="504" y2="648" stroke="#4A4A4A" stroke-width="1.7" marker-end="url(#arrowDark)"/>

    {s2_xa_svg}
    {s2_yi_svg}

    <!-- Unlabeled Calibration Badge -->
    <rect x="498" y="546" width="128" height="52" rx="10" fill="#E6E0F0" stroke="#8E7AB5" stroke-width="1.1"/>
    <text x="562" y="567" text-anchor="middle" font-size="10.8" font-weight="700" fill="#000000">Unlabeled Cal.</text>
    <text x="562" y="586" text-anchor="middle" font-size="10.0" fill="#000000">&#956;<tspan dy="3" font-size="8.0">aud</tspan><tspan dy="-3"> , &#956;</tspan><tspan dy="3" font-size="8.0">img</tspan><tspan dy="-3"> (N=1k)</tspan></text>

    <line x1="{s2_xa_end:.1f}" y1="496" x2="650" y2="496" stroke="#4A4A4A" stroke-width="1.7" marker-end="url(#arrowDark)"/>
    <line x1="{s2_yi_end:.1f}" y1="648" x2="650" y2="648" stroke="#4A4A4A" stroke-width="1.7" marker-end="url(#arrowDark)"/>
    <line x1="626" y1="572" x2="650" y2="572" stroke="#6D5A88" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arrowPlum)"/>

    <!-- Cone-Offset Removal & Subspace Projection Card -->
    <rect x="654" y="434" width="442" height="276" rx="14" fill="#FFFFFF" stroke="#DFDCD5" stroke-width="1.2"/>
    <text x="875" y="458" text-anchor="middle" font-size="12.2" font-weight="700" fill="#000000">Inductive Cone-Offset Removal &amp; Alignment</text>

    <!-- Sphere 1: Disjoint Cones on 3D Unit Hypersphere (Liang et al. style) -->
    {make_sphere_shell(734, 548, 52)}
    {make_cone_patch(734, 554, 704, 522, 14.0, 7.8, -38, "#D6E4F0", "#3B5E82", "#2C4D6E", seed=303, n_dots=7)}
    {make_cone_patch(734, 554, 765, 560, 16.0, 8.8, 24, "#D3E7DA", "#457359", "#2E5B42", seed=404, n_dots=8)}
    <!-- Curved geodesic arc showing Modality Gap between Audio & Image cones -->
    <path d="M 717 513 Q 754 499 769 544" fill="none" stroke="#B85334" stroke-width="1.7" stroke-dasharray="3.5 2.5" marker-start="url(#arrowOrangeStart)" marker-end="url(#arrowOrange)"/>
    <rect x="742" y="476" width="38" height="18" rx="5" fill="#FFF5EE" stroke="#D97757" stroke-width="0.9"/>
    <text x="761" y="488" text-anchor="middle" font-size="9.8" font-weight="700" fill="#000000">&#916;<tspan dy="2.5" font-size="7.6">gap</tspan></text>
    <text x="702" y="549" text-anchor="middle" font-size="8.6" font-weight="700" fill="#2C4D6E">Audio</text>
    <text x="761" y="583" text-anchor="middle" font-size="8.6" font-weight="700" fill="#2E5B42">Image</text>
    <text x="734" y="619" text-anchor="middle" font-size="10.8" font-weight="700" fill="#000000">Before Calibration</text>
    <text x="734" y="635" text-anchor="middle" font-size="9.8" fill="#000000">Disjoint cones (Gap/R = 1.48)</text>

    <!-- Arrow between spheres -->
    <line x1="800" y1="548" x2="918" y2="548" stroke="#B85334" stroke-width="2.2" marker-end="url(#arrowOrange)"/>
    <text x="859" y="530" text-anchor="middle" font-size="10.2" font-weight="700" fill="#000000">&#8722;&#956;<tspan dy="3" font-size="8.0">aud</tspan><tspan dy="-3"> , &#8722;&#956;</tspan><tspan dy="3" font-size="8.0">img</tspan></text>
    <text x="859" y="568" text-anchor="middle" font-size="10.2" fill="#000000">&#215; V<tspan dy="3" font-size="8.0">X,k</tspan><tspan dy="-3"> W</tspan><tspan dy="3" font-size="8.0">OP</tspan></text>

    <!-- Sphere 2: Overlapping Aligned Manifold on 3D Unit Hypersphere -->
    {make_sphere_shell(994, 548, 52)}
    {make_cone_patch(994, 554, 998, 525, 22.0, 11.8, 14, "#D3E7DA", "#457359", "#2E5B42", seed=505, n_dots=9, draw_cone_rays=True)}
    {make_cone_patch(994, 554, 996, 526, 17.5, 9.5, 14, "#D6E4F0", "#3B5E82", "#2C4D6E", seed=606, n_dots=8, draw_cone_rays=False)}
    <text x="996" y="485" text-anchor="middle" font-size="9.4" font-weight="700" fill="#000000">Aligned &#195; &#8776; &#296;</text>
    <text x="994" y="618" text-anchor="middle" font-size="10.8" font-weight="700" fill="#000000">After Calibration + OP</text>
    <text x="994" y="635" text-anchor="middle" font-size="9.8" fill="#000000">Merged manifold (Gap/R = 0.032)</text>

    <!-- Clean Alignment Equation Footer (precomposed Ã and Ĩ for native Arial centering) -->
    <rect x="670" y="652" width="410" height="44" rx="9" fill="#F6DEC9"/>
    <text x="875" y="679" text-anchor="middle" font-size="11.0" font-weight="700" fill="#000000">&#195; = norm((X<tspan dy="3" font-size="8.2">aud</tspan><tspan dy="-3"> &#8722; &#956;</tspan><tspan dy="3" font-size="8.2">aud</tspan><tspan dy="-3">) V</tspan><tspan dy="3" font-size="8.2">X,k</tspan><tspan dy="-3"> W</tspan><tspan dy="3" font-size="8.2">OP</tspan><tspan dy="-3">) ,   &#296; = norm((Y</tspan><tspan dy="3" font-size="8.2">img</tspan><tspan dy="-3"> &#8722; &#956;</tspan><tspan dy="3" font-size="8.2">img</tspan><tspan dy="-3">) V</tspan><tspan dy="3" font-size="8.2">Y,k</tspan><tspan dy="-3">)</tspan></text>

    <line x1="1096" y1="572" x2="1126" y2="572" stroke="#4A4A4A" stroke-width="1.7" marker-end="url(#arrowDark)"/>

    <!-- Bidirectional Similarity Matrix Card -->
    <rect x="1130" y="434" width="312" height="276" rx="14" fill="#FFFFFF" stroke="#DFDCD5" stroke-width="1.2"/>
    <text x="1286" y="458" text-anchor="middle" font-size="12.2" font-weight="700" fill="#000000">Cosine Matrix &#195; &#296;<tspan dy="-4" font-size="8.5">T</tspan></text>

    {sim_matrix_svg}

    <rect x="1146" y="680" width="280" height="22" rx="6" fill="#D3E7DA"/>
    <text x="1286" y="695" text-anchor="middle" font-size="9.8" font-weight="700" fill="#000000">A2I &amp; I2A Retrieval: R@1, R@5, mAP</text>
  </g>

  <!-- ===================================================================== -->
  <!-- CROSS-STAGE ZERO-SHOT TRANSFER CONNECTORS                             -->
  <!-- ===================================================================== -->
  <path d="M 761 284 L 761 356 L 832 356 L 832 430" fill="none" stroke="#B85334" stroke-width="1.8" stroke-dasharray="6 4" stroke-linejoin="round" marker-end="url(#arrowOrange)"/>
  <rect x="690" y="343" width="138" height="25" rx="7" fill="#FFFFFF" stroke="#D97757" stroke-width="1.2"/>
  <text x="759" y="359.5" text-anchor="middle" font-size="10.2" font-weight="700" fill="#000000">Subspaces V<tspan dy="3" font-size="8.0">X,k</tspan><tspan dy="-3"> , V</tspan><tspan dy="3" font-size="8.0">Y,k</tspan></text>

  <path d="M 1260 312 L 1260 356 L 932 356 L 932 430" fill="none" stroke="#B85334" stroke-width="2.0" stroke-dasharray="6 4" stroke-linejoin="round" marker-end="url(#arrowOrange)"/>
  <rect x="1022" y="343" width="192" height="25" rx="7" fill="#FFFFFF" stroke="#D97757" stroke-width="1.2"/>
  <text x="1118" y="359.5" text-anchor="middle" font-size="10.4" font-weight="700" fill="#000000">Zero-Shot Bridge W<tspan dy="3" font-size="8.0">OP</tspan><tspan dy="-3"> = U V</tspan><tspan dy="-4" font-size="8.0">T</tspan></text>
</svg>
"""

    svg_path = OUT_DIR / "fig_pipeline.svg"
    svg_path.write_text(svg, encoding="utf-8")

    # Render SVG -> crisp vector PDF via headless Microsoft Edge (exact Chromium SVG/font layout!)
    html_wrapper = OUT_DIR / "_tmp_pipeline_print.html"
    raw_pdf = OUT_DIR / "_tmp_pipeline_raw.pdf"
    final_pdf = OUT_DIR / "fig_pipeline.pdf"
    final_png = OUT_DIR / "fig_pipeline.png"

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
        raise FileNotFoundError("Microsoft Edge not found for vector SVG->PDF export")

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

    # Trim any micro-margin and export 300-DPI PNG preview via PyMuPDF
    doc = fitz.open(str(raw_pdf))
    page = doc[0]
    pix = page.get_pixmap(dpi=240, alpha=False)
    pix.save(str(final_png))
    doc.save(str(final_pdf))
    doc.close()

    html_wrapper.unlink(missing_ok=True)
    raw_pdf.unlink(missing_ok=True)
    print(f"Exported vector SVG -> {svg_path}, PDF -> {final_pdf}, PNG -> {final_png} ({pix.width}x{pix.height})")
    return final_png


if __name__ == "__main__":
    build_svg()
