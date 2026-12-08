# Experimental & Visual Conventions (L3 Factory)

Stable rules that apply across all runs of the CLAP → CLIP alignment pipeline.

## Core experimental invariants

1. **Gallery-size parity:** When comparing Inductive Calibration Split (`4,000` test) against Transductive oracle, ALWAYS evaluate both on the exact same `4,000`-item gallery to avoid gallery-size difficulty bias.
2. **Verified Flickr-SoundNet baseline (Job `20261202-045715-57703d`, 5,000 pairs):** Uncentered MRR `1.89%` → Anchor Mean `2.05%` → Modality Mean 512-d `2.84%` → **PCA-128 Modality Mean `3.11%` (R@10 `6.74%`)**.
3. **Anisotropy & Whitening/CORAL:** Full-dim Whitening/CORAL degrades retrieval by amplifying noise in CLAP's low-rank spectral tail (`PR = 12.1–24.3`). Unconstrained 512-d OLS collapses to chance (`0.24%` A2I mAP) due to condition number blow-up.
4. **One home per fact:**
   - Canonical manuscript: `report/audio_image_alignment_report.tex` → `report/audio_image_alignment_report.pdf`.
   - Canonical interactive demo: `docs/index.html` (served by GitHub Pages).
   - Never commit duplicate HTML demos into `report/` or duplicate `.tex` drafts.

## Visual & publication standards

- **Figure style:** Anthropic editorial palette, crisp black text (`#000000`), export both 300 DPI `.png` and vector `.pdf` into `report/figures/`.
- **Visual QA:** Inspect rendered figures and compiled PDF pages before finalizing (`visual-chart-qa` / `pdf-qa`).
- **Runtime:** Local Python is `py` (Python 3.13). Run package modules from workspace root via `py -m src.<module>`.
