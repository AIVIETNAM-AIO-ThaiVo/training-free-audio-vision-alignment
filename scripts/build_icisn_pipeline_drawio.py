"""Method pipeline figure for ICISN 2027 as an editable draw.io file (native shapes, connectors, embedded real photos).

Writes report/icisn2027/figures/fig_icisn_pipeline.drawio. Export with:
  draw.io.exe -x -f pdf --crop -o fig_icisn_pipeline.pdf fig_icisn_pipeline.drawio
Run from the project root: py scripts/build_icisn_pipeline_drawio.py
"""
from __future__ import annotations

import base64
import math
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "report" / "figures" / "assets"
OUT = ROOT / "report" / "icisn2027" / "figures" / "fig_icisn_pipeline.drawio"

FONT = "Times New Roman"
INK, GRAY_L, GRAY_D = "#1a1a1a", "#E6E6E6", "#666666"
TEXT_F, TEXT_S = "#EAF1FB", "#5B8BD0"       # text modality
AUD_F, AUD_S = "#E8F4EA", "#3C9A5F"         # audio modality
KEY_F, KEY_S = "#FDEBD3", "#D9822B"         # fitted projection (U_k, V_k)

cells: list[str] = []
_n = [1]


def nid() -> str:
    _n[0] += 1
    return f"c{_n[0]}"


def vertex(value, style, x, y, w, h, parent="1", cid=None) -> str:
    cid = cid or nid()
    cells.append(f'<mxCell id="{cid}" value={quoteattr(value)} style={quoteattr(style)} vertex="1" parent="{parent}">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return cid


def edge(src, tgt, style_extra="", points=None, value="", exit_xy=None, entry_xy=None) -> str:
    cid = nid()
    st = ("edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;html=1;endArrow=block;endFill=1;endSize=4;"
          f"strokeWidth=1.2;strokeColor={INK};fontFamily={FONT};fontSize=12;fontColor={INK};labelBackgroundColor=#ffffff;")
    if exit_xy:
        st += f"exitX={exit_xy[0]};exitY={exit_xy[1]};exitDx=0;exitDy=0;"
    if entry_xy:
        st += f"entryX={entry_xy[0]};entryY={entry_xy[1]};entryDx=0;entryDy=0;"
    st += style_extra
    pts = ""
    if points:
        pts = "<Array as=\"points\">" + "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points) + "</Array>"
    cells.append(f'<mxCell id="{cid}" value={quoteattr(value)} style={quoteattr(st)} edge="1" parent="1" source="{src}" target="{tgt}">'
                 f'<mxGeometry relative="1" as="geometry">{pts}</mxGeometry></mxCell>')
    return cid


def base(fill="#ffffff", stroke=INK, size=12, extra="") -> str:
    return (f"rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=1;"
            f"fontFamily={FONT};fontSize={size};fontColor={INK};{extra}")


def label(value, x, y, w, h, size=12, italic=False, align="left", color=INK) -> str:
    st = (f"text;html=1;strokeColor=none;fillColor=none;align={align};verticalAlign=middle;whiteSpace=wrap;"
          f"fontFamily={FONT};fontSize={size};fontColor={color};{'fontStyle=2;' if italic else ''}")
    return vertex(value, st, x, y, w, h)


def photo(name, x, y, w, h) -> str:
    b64 = base64.b64encode((ASSETS / f"{name}.jpg").read_bytes()).decode()
    st = f"shape=image;imageAspect=0;aspect=fixed;verticalLabelPosition=bottom;verticalAlign=top;image=data:image/jpeg,{b64};strokeColor={GRAY_D};strokeWidth=1;"
    return vertex("", st, x, y, w, h)


def wave_card(x, y, w, h, seed) -> str:
    card = vertex("", base(AUD_F, AUD_S, extra="arcSize=10;"), x, y, w, h)
    n = 17
    for i in range(n):
        env = 0.35 + 0.65 * abs(math.sin((i + seed) * 0.55)) * (0.5 + 0.5 * math.cos((i - n / 2) * 0.28 + seed))
        bh = max(3.0, env * (h - 8))
        bx = 6 + i * ((w - 12) / n)
        vertex("", f"rounded=0;fillColor={AUD_S};strokeColor=none;", round(bx, 1), round((h - bh) / 2, 1), 2, round(bh, 1), parent=card)
    return card


def stack_text(texts, x, y, w, h, step):
    ids = []
    for i, t in enumerate(texts):
        ids.append(vertex(t, base(TEXT_F, TEXT_S, 11, "shadow=0;align=left;spacingLeft=6;"), x, y + i * step, w, h))
    return ids


# ------------------------------------------------------------------ panels
W, H = 760, 308
vertex("", f"rounded=1;arcSize=3;fillColor=none;strokeColor=#8a8a8a;dashed=1;dashPattern=4 3;strokeWidth=1;", 4, 6, 752, 110)
label("Fit time (anchors only, run once)", 12, 8, 300, 18, 12, italic=True)
vertex("", f"rounded=1;arcSize=3;fillColor=none;strokeColor=#8a8a8a;dashed=1;dashPattern=4 3;strokeWidth=1;", 4, 126, 752, 176)
label("Inference time", 12, 128, 200, 18, 12, italic=True)

# ------------------------------------------------------------------ fit time
anchors = ["Dog Barking Repeatedly", "Acoustic Guitar Playing A Steady Rhythm", "Passenger Train Moving Across The Scene"]
stack_text(anchors, 14, 32, 206, 22, 18)
apile = vertex("", "fillColor=none;strokeColor=none;", 14, 32, 206, 58)
label("⋮  N = 10,192 anchors", 14, 92, 206, 16, 11)

ga = vertex("CLAP text <i>g</i><sub>a</sub>", base(GRAY_L, GRAY_D), 250, 28, 96, 26)
gv = vertex("CLIP text <i>g</i><sub>v</sub>", base(GRAY_L, GRAY_D), 250, 62, 96, 26)
X = vertex("<b>X</b>", base(TEXT_F, TEXT_S, 12, "align=center;"), 372, 28, 26, 26)
Y = vertex("<b>Y</b>", base(TEXT_F, TEXT_S, 12, "align=center;"), 372, 62, 26, 26)
cen = vertex("center<br><b>X</b><sub>c</sub>, <b>Y</b><sub>c</sub>", base(), 420, 33, 66, 50)
svd = vertex("SVD<br><b>X</b><sub>c</sub><sup>⊤</sup><b>Y</b><sub>c</sub> = <b>UΣV</b><sup>⊤</sup>", base(), 508, 41, 124, 34)
topk = vertex("top-<i>k</i><br><b>U</b><sub><i>k</i></sub>, <b>V</b><sub><i>k</i></sub>", base(KEY_F, KEY_S), 654, 41, 66, 34)

edge(apile, ga, exit_xy=(1, 0.155), entry_xy=(0, 0.5))
edge(apile, gv, exit_xy=(1, 0.741), entry_xy=(0, 0.5))
edge(ga, X, exit_xy=(1, 0.5), entry_xy=(0, 0.5))
edge(gv, Y, exit_xy=(1, 0.5), entry_xy=(0, 0.5))
edge(X, cen, exit_xy=(1, 0.5), entry_xy=(0, 0.16))
edge(Y, cen, exit_xy=(1, 0.5), entry_xy=(0, 0.84))
edge(cen, svd, exit_xy=(1, 0.5), entry_xy=(0, 0.5))
edge(svd, topk, exit_xy=(1, 0.5), entry_xy=(0, 0.5))

# ------------------------------------------------------------------ inference
# audio pile (real waveform cards) and image pile (real photos)
apile_a = wave_card(14, 151, 84, 38, 2.3)
label("audio query", 10, 191, 92, 14, 11, align="center")
photo("train", 14, 221, 64, 48)
photo("guitar", 19, 226, 64, 48)
photo("dog", 24, 231, 64, 48)
apile_i = vertex("", "fillColor=none;strokeColor=none;", 14, 221, 74, 58)
label("image gallery", 10, 281, 92, 14, 11, align="center")

fa = vertex("CLAP audio <i>f</i><sub>a</sub>", base(GRAY_L, GRAY_D), 124, 155, 100, 30)
fv = vertex("CLIP image <i>f</i><sub>v</sub>", base(GRAY_L, GRAY_D), 124, 235, 100, 30)
ca = vertex("<b>a</b> − <b>μ</b><sub>a</sub>", base(), 254, 155, 66, 30)
cv = vertex("<b>v</b> − <b>μ</b><sub>v</sub>", base(), 254, 235, 66, 30)
ma = vertex("<b>μ</b><sub>a</sub> (buffer)", base("#ffffff", GRAY_D, 11, "dashed=1;"), 244, 130, 86, 20)
mv = vertex("<b>μ</b><sub>v</sub> (buffer)", base("#ffffff", GRAY_D, 11, "dashed=1;"), 244, 272, 86, 20)
pa = vertex("· <b>U</b><sub><i>k</i></sub>", base(KEY_F, KEY_S), 350, 155, 50, 30)
pv = vertex("· <b>V</b><sub><i>k</i></sub>", base(KEY_F, KEY_S), 350, 235, 50, 30)
cos = vertex("cosine<br><i>s</i>(<b>a</b>, <b>v</b>)", base(), 450, 190, 80, 40)

label("A2I ranking", 556, 170, 152, 18, 12, align="center")
rk = vertex("", "fillColor=none;strokeColor=none;", 556, 191, 152, 38)
for i, nm in enumerate(["dog", "guitar", "train"]):
    photo(nm, 560 + i * 50, 192, 44, 33)
    label(str(i + 1), 560 + i * 50, 228, 44, 14, 11, align="center")

edge(apile_a, fa, exit_xy=(1, 0.5), entry_xy=(0, 0.5))
edge(apile_i, fv, exit_xy=(1, 0.5), entry_xy=(0, 0.5))
edge(fa, ca, exit_xy=(1, 0.5), entry_xy=(0, 0.5))
edge(fv, cv, exit_xy=(1, 0.5), entry_xy=(0, 0.5))
edge(ma, ca, exit_xy=(0.5, 1), entry_xy=(0.5, 0))
edge(mv, cv, exit_xy=(0.5, 0), entry_xy=(0.5, 1))
edge(ca, pa, exit_xy=(1, 0.5), entry_xy=(0, 0.5))
edge(cv, pv, exit_xy=(1, 0.5), entry_xy=(0, 0.5))
edge(pa, cos, exit_xy=(1, 0.5), entry_xy=(0, 0.25), points=[(425, 170), (425, 200)])
edge(pv, cos, exit_xy=(1, 0.5), entry_xy=(0, 0.75), points=[(425, 250), (425, 220)])
edge(cos, rk, exit_xy=(1, 0.5), entry_xy=(0, 0.5))
dash = f"dashed=1;dashPattern=5 3;strokeColor={KEY_S};strokeWidth=1.4;"
edge(topk, pa, dash, exit_xy=(0.5, 1), entry_xy=(0.5, 0), points=[(687, 121), (375, 121)])
edge(topk, pv, dash, exit_xy=(1, 0.5), entry_xy=(0.5, 1), points=[(740, 58), (740, 294), (375, 294)])

xml = (f'<mxfile host="app.diagrams.net"><diagram name="pipeline" id="pipeline"><mxGraphModel dx="{W}" dy="{H}" grid="1" gridSize="2" '
       f'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" math="0" shadow="0">'
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(xml, encoding="utf-8")
print("saved", OUT)
