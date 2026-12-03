from __future__ import annotations

import base64
import io
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageOps
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
MEDIA_DIR = ROOT / "outputs" / "qualitative_media"
IMG_DIR = MEDIA_DIR / "images"
OUT_DIR = ROOT / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 5 diverse, visually iconic Rank-1 A2I retrieval examples from PCA-128 Orthogonal Procrustes
SELECTED = [
    ("3997471425", "Dog Barking", "#D97757"),
    ("3768890249", "Guitar Music", "#5B7FA6"),
    ("11251040813", "Subway Train", "#457359"),
    ("12754322005", "Flowing River", "#3B6E8C"),
    ("14454409288", "Fireworks", "#8E7AB5"),
]


def encode_img_b64(path: Path, size: tuple[int, int] = (280, 196)) -> str:
    im = Image.open(path).convert("RGB")
    im = ImageOps.fit(im, size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_real_waveform_svg(x: float, y: float, w: float, h: float, env: list[float], color: str) -> str:
    if not env:
        env = [0.25] * 48
    # Downsample to 44 crisp bars
    step = max(1, len(env) // 44)
    bars = env[::step][:44]
    n = len(bars)
    yc = y + h / 2.0
    parts = [
        f'<line x1="{x + 4:.1f}" y1="{yc:.1f}" x2="{x + w - 4:.1f}" y2="{yc:.1f}" stroke="#D6D3CE" stroke-width="1.0"/>'
    ]
    dx = (w - 14.0) / max(n - 1, 1)
    for i, val in enumerate(bars):
        xi = x + 7.0 + i * dx
        ai = max(0.08, min(1.0, float(val))) * (h * 0.44)
        parts.append(
            f'<line x1="{xi:.1f}" y1="{yc - ai:.1f}" x2="{xi:.1f}" y2="{yc + ai:.1f}" '
            f'stroke="{color}" stroke-width="2.4" stroke-linecap="round"/>'
        )
    return "\n".join(parts)


def build_svg() -> Path:
    manifest = json.loads((MEDIA_DIR / "manifest.json").read_text(encoding="utf-8"))
    waveforms = json.loads((MEDIA_DIR / "waveforms.json").read_text(encoding="utf-8"))
    by_id = {c["query_id"]: c for c in manifest["candidates"]}

    W = 1320
    top_pad = 44
    row_h = 166
    H = top_pad + len(SELECTED) * row_h + 18

    # Column geometry
    q_x, q_w = 18, 250
    img_x0 = 296
    img_w, img_h = 236, 134
    img_gap = 20

    col_headers = [
        (q_x + q_w / 2, "Audio Query (Real .wav)"),
        (img_x0 + 0 * (img_w + img_gap) + img_w / 2, "Top-1 Retrieved (Ground Truth)"),
        (img_x0 + 1 * (img_w + img_gap) + img_w / 2, "Top-2 Retrieved"),
        (img_x0 + 2 * (img_w + img_gap) + img_w / 2, "Top-3 Retrieved"),
        (img_x0 + 3 * (img_w + img_gap) + img_w / 2, "Top-4 Retrieved"),
    ]

    defs_clips = []
    body_parts = []

    # Header row
    for hx, htxt in col_headers:
        body_parts.append(
            f'<text x="{hx:.1f}" y="26" text-anchor="middle" font-size="13.5" font-weight="700" fill="#000000">{htxt}</text>'
        )
    body_parts.append(
        f'<line x1="18" y1="36" x2="{W - 18}" y2="36" stroke="#D6D3CE" stroke-width="1.1"/>'
    )

    for r_idx, (qid, label, accent) in enumerate(SELECTED):
        cand = by_id[qid]
        ry = top_pad + r_idx * row_h + 6

        # Query card on left
        body_parts.append(
            f'<rect x="{q_x}" y="{ry}" width="{q_w}" height="{img_h}" rx="12" fill="#F7F5F0"/>'
        )
        # Colored pill badge for class label
        body_parts.append(
            f'<rect x="{q_x + 12}" y="{ry + 11}" width="{q_w - 24}" height="26" rx="7" fill="{accent}"/>'
        )
        body_parts.append(
            f'<text x="{q_x + q_w / 2:.1f}" y="{ry + 28.5:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#FFFFFF">{label}</text>'
        )
        # Real audio waveform box
        body_parts.append(
            f'<rect x="{q_x + 12}" y="{ry + 45}" width="{q_w - 24}" height="62" rx="8" fill="#FFFFFF" stroke="#DFDCD5" stroke-width="0.9"/>'
        )
        body_parts.append(
            make_real_waveform_svg(q_x + 14, ry + 48, q_w - 28, 56, waveforms.get(qid, []), accent)
        )
        # Subtle metadata footer inside query card
        body_parts.append(
            f'<text x="{q_x + q_w / 2:.1f}" y="{ry + 123:.1f}" text-anchor="middle" font-size="10.2" fill="#000000">Flickr ID: {qid}  |  Rank 1</text>'
        )

        # Small arrow from query card to Top-1 image
        ay = ry + img_h / 2
        body_parts.append(
            f'<line x1="{q_x + q_w + 5}" y1="{ay:.1f}" x2="{img_x0 - 8}" y2="{ay:.1f}" stroke="#4A4A4A" stroke-width="1.8" marker-end="url(#arrDark)"/>'
        )

        # Top-4 retrieved images
        for j, (pid, score) in enumerate(zip(cand["top4_ids"], cand["top4_scores"])):
            ix = img_x0 + j * (img_w + img_gap)
            is_gt = (pid == qid)
            clip_id = f"clip_{r_idx}_{j}"
            defs_clips.append(
                f'<clipPath id="{clip_id}"><rect x="{ix}" y="{ry}" width="{img_w}" height="{img_h}" rx="10"/></clipPath>'
            )
            b64 = encode_img_b64(IMG_DIR / f"{pid}.jpg")
            body_parts.append(
                f'<image href="data:image/jpeg;base64,{b64}" x="{ix}" y="{ry}" width="{img_w}" height="{img_h}" preserveAspectRatio="xMidYMid slice" clip-path="url(#{clip_id})"/>'
            )
            if is_gt:
                # Crisp sage-green highlight border for Rank-1 Ground Truth match
                body_parts.append(
                    f'<rect x="{ix}" y="{ry}" width="{img_w}" height="{img_h}" rx="10" fill="none" stroke="#3E7B5B" stroke-width="3.2"/>'
                )
                # Small GT badge in top-left corner
                body_parts.append(
                    f'<rect x="{ix + 7}" y="{ry + 7}" width="58" height="20" rx="5" fill="#3E7B5B"/>'
                )
                body_parts.append(
                    f'<text x="{ix + 36}" y="{ry + 20.5}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#FFFFFF">GT Match</text>'
                )
            else:
                body_parts.append(
                    f'<rect x="{ix}" y="{ry}" width="{img_w}" height="{img_h}" rx="10" fill="none" stroke="#D6D3CE" stroke-width="1.0"/>'
                )

            # Cosine similarity score below image
            fw = "700" if is_gt else "400"
            body_parts.append(
                f'<text x="{ix + img_w / 2:.1f}" y="{ry + img_h + 15:.1f}" text-anchor="middle" font-size="10.8" font-weight="{fw}" fill="#000000">cos = {score:.3f}</text>'
            )

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#FFFFFF; font-family: Arial, Helvetica, sans-serif;">
  <defs>
    <marker id="arrDark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#4A4A4A"/>
    </marker>
    {"\n    ".join(defs_clips)}
  </defs>
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  {"\n  ".join(body_parts)}
</svg>
"""

    svg_path = OUT_DIR / "fig_exp8_qualitative_retrieval.svg"
    svg_path.write_text(svg, encoding="utf-8")

    html_wrapper = OUT_DIR / "_tmp_qual_print.html"
    raw_pdf = OUT_DIR / "_tmp_qual_raw.pdf"
    final_pdf = OUT_DIR / "fig_exp8_qualitative_retrieval.pdf"
    final_png = OUT_DIR / "fig_exp8_qualitative_retrieval.png"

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
    pix = page.get_pixmap(dpi=220, alpha=False)
    pix.save(str(final_png))
    doc.save(str(final_pdf))
    doc.close()

    html_wrapper.unlink(missing_ok=True)
    raw_pdf.unlink(missing_ok=True)
    print(f"Exported {svg_path.name}, {final_pdf.name}, {final_png.name} ({pix.width}x{pix.height})")
    return final_png


if __name__ == "__main__":
    build_svg()
