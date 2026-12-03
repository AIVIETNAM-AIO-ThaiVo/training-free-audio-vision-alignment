from __future__ import annotations

import base64
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEDIA_DIR = ROOT / "outputs" / "qualitative_media"
IMG_DIR = MEDIA_DIR / "images"
AUD_DIR = MEDIA_DIR / "audio"
OUT_HTML = ROOT / "report" / "qualitative_audio_image_demo.html"

FEATURED_IDS = {"3997471425", "3768890249", "11251040813", "12754322005", "14454409288"}

ACCENT_MAP = {
    "3997471425": "#D97757",
    "3768890249": "#5B7FA6",
    "14915173978": "#6B7FA6",
    "11251040813": "#457359",
    "14749682120": "#557A67",
    "12754322005": "#3B6E8C",
    "3846547178": "#4C8299",
    "14454409288": "#8E7AB5",
    "10007103323": "#C48B3B",
    "16002001584": "#B36A73",
}


def b64_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_waveform_svg(env: list[float], color: str) -> str:
    if not env:
        env = [0.25] * 48
    step = max(1, len(env) // 48)
    bars = env[::step][:48]
    n = len(bars)
    w, h = 240, 48
    yc = h / 2.0
    dx = (w - 12.0) / max(n - 1, 1)
    lines = [f'<line x1="4" y1="{yc:.1f}" x2="{w - 4}" y2="{yc:.1f}" stroke="#DFDCD5" stroke-width="1"/>']
    for i, v in enumerate(bars):
        x = 6.0 + i * dx
        a = max(0.08, min(1.0, float(v))) * (h * 0.43)
        lines.append(
            f'<line x1="{x:.1f}" y1="{yc - a:.1f}" x2="{x:.1f}" y2="{yc + a:.1f}" '
            f'stroke="{color}" stroke-width="2.4" stroke-linecap="round"/>'
        )
    return f'<svg viewBox="0 0 {w} {h}" class="wave-svg" aria-hidden="true">' + "".join(lines) + "</svg>"


def main() -> None:
    manifest = json.loads((MEDIA_DIR / "manifest.json").read_text(encoding="utf-8"))
    waveforms = json.loads((MEDIA_DIR / "waveforms.json").read_text(encoding="utf-8"))
    candidates = manifest["candidates"]
    saved_audio = manifest.get("saved_audio", {})

    cards_html = []
    for idx, c in enumerate(candidates, start=1):
        qid = c["query_id"]
        label = c["class_hint"]
        fam = c["family"].replace("_", " ").title()
        is_featured = qid in FEATURED_IDS
        accent = ACCENT_MAP.get(qid, "#D97757")
        wave_svg = build_waveform_svg(waveforms.get(qid, []), accent)

        aud_rel = saved_audio.get(qid, f"audio/{qid}.mp3")
        aud_path = MEDIA_DIR / aud_rel
        mime = "audio/mpeg" if aud_path.suffix.lower() == ".mp3" else "audio/wav"
        aud_b64 = b64_file(aud_path)

        img_cards = []
        for rank_i, (pid, score) in enumerate(zip(c["top4_ids"], c["top4_scores"]), start=1):
            is_gt = pid == qid
            img_b64 = b64_file(IMG_DIR / f"{pid}.jpg")
            gt_class = "img-card is-gt" if is_gt else "img-card"
            badge = '<span class="gt-badge">Rank 1 · GT Match</span>' if is_gt else f'<span class="rank-badge">Top-{rank_i}</span>'
            img_cards.append(
                f'''<div class="{gt_class}" data-src="data:image/jpeg;base64,{img_b64}" data-caption="{html.escape(label)} — Top-{rank_i} (Flickr ID {pid}, cos = {score:.3f})">
                  <div class="img-wrap">
                    <img src="data:image/jpeg;base64,{img_b64}" alt="{html.escape(label)} Top-{rank_i}" loading="lazy"/>
                    {badge}
                  </div>
                  <div class="img-meta">
                    <span class="pid">ID: {pid}</span>
                    <span class="cos">cos = <strong>{score:.3f}</strong></span>
                  </div>
                </div>'''
            )

        feat_pill = '<span class="paper-pill">In Paper (Fig. 9)</span>' if is_featured else '<span class="extra-pill">Extended Gallery</span>'
        cards_html.append(
            f'''<article class="example-row" data-featured="{'true' if is_featured else 'false'}" data-search="{html.escape((label + ' ' + fam + ' ' + qid).lower())}">
              <div class="query-col">
                <div class="query-head">
                  <span class="class-pill" style="background:{accent};">{idx:02d} · {html.escape(label)}</span>
                  {feat_pill}
                </div>
                <div class="family-line">Family: {html.escape(fam)}</div>
                <div class="wave-box">{wave_svg}</div>
                <audio controls preload="none" class="audio-player">
                  <source src="data:{mime};base64,{aud_b64}" type="{mime}"/>
                </audio>
                <div class="query-foot">Query ID: <code>{qid}</code> &nbsp;|&nbsp; Rank-1 Hit</div>
              </div>
              <div class="results-grid">
                {"".join(img_cards)}
              </div>
            </article>'''
        )

    page_html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Zero-Parameter Audio-to-Image Retrieval — Interactive Audio Showcase</title>
<style>
  :root {{
    --bg: #FFFFFF;
    --surface: #F7F5F0;
    --card: #FFFFFF;
    --border: #E2DFD7;
    --text: #000000;
    --muted: #4A4A4A;
    --accent: #D97757;
    --sage: #3E7B5B;
    --sage-soft: #E5F1EA;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Arial, "Helvetica Neue", Helvetica, sans-serif;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    max-width: 1320px;
    margin: 0 auto;
    padding: 36px 24px 64px;
  }}
  header {{
    border-bottom: 1.5px solid var(--border);
    padding-bottom: 20px;
    margin-bottom: 22px;
  }}
  .eyebrow {{
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 8px;
  }}
  h1 {{
    margin: 0 0 10px;
    font-size: 28px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }}
  .subtitle {{
    margin: 0;
    font-size: 14.5px;
    color: var(--muted);
    max-width: 920px;
  }}
  .disclaimer {{
    margin-top: 16px;
    background: var(--surface);
    border-left: 3.5px solid var(--accent);
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 13.5px;
    color: var(--text);
  }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
    margin: 22px 0 24px;
  }}
  .filter-group {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .btn {{
    appearance: none;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }}
  .btn:hover {{ background: var(--surface); }}
  .btn.active {{
    background: var(--text);
    color: #FFFFFF;
    border-color: var(--text);
  }}
  .search-input {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
    min-width: 240px;
    color: var(--text);
    background: var(--bg);
  }}
  .examples-list {{
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  .example-row {{
    display: grid;
    grid-template-columns: 290px 1fr;
    gap: 18px;
    background: var(--surface);
    border-radius: 14px;
    padding: 16px;
    align-items: center;
  }}
  .query-col {{
    display: flex;
    flex-direction: column;
    gap: 9px;
  }}
  .query-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .class-pill {{
    display: inline-block;
    color: #FFFFFF;
    font-size: 12.5px;
    font-weight: 700;
    padding: 5px 10px;
    border-radius: 7px;
  }}
  .paper-pill {{
    font-size: 11px;
    font-weight: 700;
    color: var(--sage);
    background: var(--sage-soft);
    padding: 3px 8px;
    border-radius: 6px;
  }}
  .extra-pill {{
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
    background: #EAE6DF;
    padding: 3px 8px;
    border-radius: 6px;
  }}
  .family-line {{
    font-size: 12px;
    color: var(--muted);
  }}
  .wave-box {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 6px 8px;
  }}
  .wave-svg {{
    display: block;
    width: 100%;
    height: 48px;
  }}
  .audio-player {{
    width: 100%;
    height: 36px;
  }}
  .query-foot {{
    font-size: 11.5px;
    color: var(--muted);
  }}
  .results-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
  }}
  .img-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    cursor: zoom-in;
    transition: transform 0.15s;
  }}
  .img-card:hover {{ transform: translateY(-2px); }}
  .img-card.is-gt {{
    border: 2.5px solid var(--sage);
  }}
  .img-wrap {{
    position: relative;
    aspect-ratio: 10 / 7;
    background: #EAE6DF;
  }}
  .img-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }}
  .gt-badge, .rank-badge {{
    position: absolute;
    top: 7px;
    left: 7px;
    font-size: 11px;
    font-weight: 700;
    padding: 3px 7px;
    border-radius: 5px;
  }}
  .gt-badge {{
    background: var(--sage);
    color: #FFFFFF;
  }}
  .rank-badge {{
    background: rgba(0, 0, 0, 0.68);
    color: #FFFFFF;
  }}
  .img-meta {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 9px;
    font-size: 11.5px;
  }}
  .pid {{ color: var(--muted); }}
  .lightbox {{
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.82);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
    z-index: 999;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox-inner {{
    background: #FFFFFF;
    border-radius: 12px;
    padding: 14px;
    max-width: 720px;
    width: 100%;
    text-align: center;
  }}
  .lightbox-inner img {{
    width: 100%;
    height: auto;
    border-radius: 8px;
    display: block;
  }}
  .lightbox-cap {{
    margin-top: 10px;
    font-size: 13.5px;
    font-weight: 700;
    color: var(--text);
  }}
  footer {{
    margin-top: 32px;
    padding-top: 16px;
    border-top: 1px solid var(--border);
    font-size: 12.5px;
    color: var(--muted);
  }}
  @media (max-width: 980px) {{
    .example-row {{ grid-template-columns: 1fr; }}
    .results-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
</style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="eyebrow">Zero-Parameter, Training-Free Audio–Vision Alignment · Interactive Qualitative Demo</div>
      <h1>Listen &amp; Inspect: Zero-Shot Audio-to-Image Retrieval (CLAP → CLIP)</h1>
      <p class="subtitle">
        Real audio clips from <strong>Flickr-SoundNet (5,000-pair gallery)</strong> mapped via closed-form
        <strong>PCA-128 Orthogonal Procrustes</strong> with unlabeled Modality-Mean zero-centering
        (0 trainable parameters, 0 paired audio-image training samples).
      </p>
      <div class="disclaimer">
        <strong>Methodological Transparency Note:</strong> All 10 clips below are <em>curated top-scoring Rank-1 success cases</em>
        selected across diverse acoustic categories from the 53 exact Rank-1 hits out of 5,000 queries
        (overall 1-to-1 gallery metrics: <strong>A2I R@1 = 1.06%</strong>, <strong>R@5 = 3.58%</strong>, <strong>mAP = 3.35%</strong>).
        Click any audio player to listen to the original Flickr-SoundNet track, and click any retrieved image to zoom.
      </div>
    </header>

    <div class="toolbar">
      <div class="filter-group">
        <button class="btn active" data-filter="all">All 10 Examples</button>
        <button class="btn" data-filter="featured">Featured 5 in Paper (Fig. 9)</button>
        <button class="btn" data-filter="extra">Additional 5 Examples</button>
      </div>
      <input type="search" id="searchBox" class="search-input" placeholder="Filter by class, family, or Flickr ID..."/>
    </div>

    <section class="examples-list" id="examplesList">
      {"".join(cards_html)}
    </section>

    <footer>
      Generated locally from cached LAION-CLAP (<code>laion/clap-htsat-unfused</code>) and OpenAI CLIP
      (<code>openai/clip-vit-base-patch32</code>) embeddings + Flickr-SoundNet media extracted via Kaggle Job
      <code>20261203-064515-942373</code>. Fully self-contained single-file HTML (works offline).
    </footer>
  </div>

  <div class="lightbox" id="lightbox">
    <div class="lightbox-inner">
      <img id="lbImg" src="" alt="Zoomed retrieved image"/>
      <div class="lightbox-cap" id="lbCap"></div>
    </div>
  </div>

  <script>
    const buttons = document.querySelectorAll('.btn[data-filter]');
    const rows = document.querySelectorAll('.example-row');
    const searchBox = document.getElementById('searchBox');
    let activeFilter = 'all';

    function applyFilters() {{
      const q = searchBox.value.trim().toLowerCase();
      rows.forEach(row => {{
        const isFeat = row.dataset.featured === 'true';
        const matchTab = activeFilter === 'all' || (activeFilter === 'featured' ? isFeat : !isFeat);
        const matchSearch = !q || row.dataset.search.includes(q);
        row.style.display = (matchTab && matchSearch) ? '' : 'none';
      }});
    }}

    buttons.forEach(btn => {{
      btn.addEventListener('click', () => {{
        buttons.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        activeFilter = btn.dataset.filter;
        applyFilters();
      }});
    }});
    searchBox.addEventListener('input', applyFilters);

    // Pause other audio players when one starts playing
    const players = document.querySelectorAll('audio');
    players.forEach(p => {{
      p.addEventListener('play', () => {{
        players.forEach(other => {{ if (other !== p) other.pause(); }});
      }});
    }});

    // Lightbox zoom
    const lb = document.getElementById('lightbox');
    const lbImg = document.getElementById('lbImg');
    const lbCap = document.getElementById('lbCap');
    document.querySelectorAll('.img-card').forEach(card => {{
      card.addEventListener('click', () => {{
        lbImg.src = card.dataset.src;
        lbCap.textContent = card.dataset.caption;
        lb.classList.add('open');
      }});
    }});
    lb.addEventListener('click', () => lb.classList.remove('open'));
    document.addEventListener('keydown', e => {{ if (e.key === 'Escape') lb.classList.remove('open'); }});
  </script>
</body>
</html>
'''

    OUT_HTML.write_text(page_html, encoding="utf-8")
    size_mb = OUT_HTML.stat().st_size / (1024 * 1024)
    print(f"Generated self-contained HTML showcase: {OUT_HTML} ({size_mb:.2f} MB, {len(candidates)} playable audio examples)")


if __name__ == "__main__":
    main()
