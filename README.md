# Zero-Parameter, Training-Free Audio–Vision Alignment: Bridging CLAP and CLIP

[![ICISN 2027 Paper](https://img.shields.io/badge/ICISN%202027-LNCS%20PDF%20(10%20pages)-1D5B9B?style=flat-square)](report/icisn2027/main.pdf)
[![Paper PDF](https://img.shields.io/badge/Technical%20Report-PDF%20(17%20pages)-B85435?style=flat-square)](report/audio_image_alignment_report.pdf)
[![Interactive Audio Demo](https://img.shields.io/badge/Interactive%20Demo-Listen%20%26%20Inspect-2E6F4E?style=flat-square)](https://aivietnam-aio-thaivo.github.io/training-free-audio-vision-alignment/)
[![Models](https://img.shields.io/badge/Encoders-LAION--CLAP%20%2B%20CLIP%20ViT--B%2F32-1D5B9B?style=flat-square)](https://huggingface.co/laion/clap-htsat-unfused)

**Author:** Thai Vo (`thai.vo.250035@student.fulbright.edu.vn`)  
**Date:** December 2026

Can independently trained audio and visual foundation models—specifically **LAION-CLAP** (`laion/clap-htsat-unfused`) and **OpenAI CLIP** (`openai/clip-vit-base-patch32`)—be bridged with **zero neural training** and **zero paired audio–image data**, using closed-form linear algebra alone?

This repository accompanies:
- **Conference Paper (ICISN 2027, Springer LNCS, 10 pages):** ***Audio–Image Retrieval Without Pairs: Training-Free CLAP–CLIP Alignment from Text Anchors*** ([PDF](report/icisn2027/main.pdf) | [LaTeX source](report/icisn2027/main.tex) | reproduce via `py -m src.compute_icisn_xcov_paper`, `py scripts/build_icisn_figures.py`, `py scripts/build_icisn_qualitative.py`).
- **Extended Technical Report (17 pages):** ***Zero-Parameter, Training-Free Audio–Vision Alignment: Linear-Algebraic Stitching and Modality-Gap Geometry Between CLAP and CLIP*** ([PDF](report/audio_image_alignment_report.pdf)).

![Two-Phase Zero-Shot Alignment Pipeline](report/figures/fig_pipeline.png)

---

## Key Findings

1. **Isometry Prevents Anisotropic Collapse (OLS vs. Orthogonal Procrustes):**  
   Because CLAP's text manifold is strongly low-rank (Participation Ratio `PR = 12.1` vs. CLIP's `38.7–61.4`), unconstrained 512-d Ordinary Least Squares (OLS) inverts vanishing tail singular values (`||W_OLS||_2 = 308.5`, `cond = 6.18e6`), causing a **369× train-to-test MSE blow-up** and collapsing retrieval to random chance (`0.24%` A2I mAP). Enforcing orthogonality (`W^T W = I`) preserves hyperspherical cosine geometry and boosts retrieval by **>13×–18×** in closed form.

2. **Inductive Modality-Gap Calibration (Zero Test-Set Leakage):**  
   Subtracting per-modality centroids in zero-mean space collapses the cross-modal Gap/Radius ratio **46×** (`1.48 → 0.032`). On 5-seed disjoint **Calibration Split Tests** (`1,000` unlabeled calibration / `4,000` disjoint test), inductive calibration matches the transductive oracle within **`0.01–0.04 pp`** and saturates with just **`N_cal = 100`** unlabeled samples.

3. **Empirical Validation of Procrustes Bounds (Maystre et al., 2025):**  
   PCA-128 truncation with Modality-Mean centering tightens the theoretical Gram-matrix upper bound `sqrt(2D) * delta` from `8.37` down to **`3.49`** while minimizing zero-shot text-bridge transfer error (`1.89 → 1.54`).

4. **Cross-Benchmark Competitiveness (Flickr-SoundNet + AVE):**  
   Under the verified 1-to-1 **Flickr-SoundNet** (`5,000` pairs) and **AVE** (`4,097` video clips) protocols (C-MCR Table 1), a single closed-form orthogonal rotation computed in **< 2 seconds** from `10,192` LLM-generated generic phrases **outperforms supervised Wav2CLIP** (`11.7M` params, `200k` VGGSound clips) on Flickr-SoundNet (both directions) and AVE A2I (`2.80%`). It also **surpasses 134.1M-parameter AudioCLIP** (`1.8M` AudioSet clips) on Flickr-SoundNet A2I (`3.10%`) and across **both** directions on AVE (`0.98%` A2I / `2.50%` I2A mAP).

5. **Drop-In Isometric Systems Upgrade (e.g., for LUMA-RAG):**  
   Recent streaming multimodal RAG systems such as **LUMA-RAG** (Wandre et al., 2025) still rely on *naive, uncentered* 512-d Orthogonal Procrustes between frozen CLAP and CLIP. Replacing that bridge with **Inductive Modality-Mean Centering + PCA-k Orthogonal Procrustes** pairs a 1-Lipschitz PCA projection (`||V_k||_2 = 1`) with an exact k-d orthogonal rotation (`W_k^T W_k = I_k`) to preserve the unit-Lipschitz alignment property behind `Safe@k`, compresses vector-index dimensionality by **`2.7×–4×`** (`k ∈ {128, 192}`), and lifts real-audio retrieval mAP by **`30%–63%`** over naive Uncentered 512-d Procrustes (**Flickr-SoundNet:** `2.06% → 3.35%` A2I [`+62.5%`], `2.41% → 3.62%` I2A [`+50.3%`], disjoint inductive split `2.47% → 3.89%` [`+57.4%`]; **AVE:** `2.51% → 3.27%` A2I [`+30.6%`], `2.41% → 3.47%` I2A [`+44.0%`]).

---

## Main Benchmark Results (Flickr-SoundNet 5,000 Pairs & AVE 4,097 Clips, 1-to-1 Protocol)

| Model | Supervision / Bridge | Params | Flickr A2I R@1 / R@5 / mAP (%) | Flickr I2A R@1 / R@5 / mAP (%) | AVE A2I R@1 / R@5 / mAP (%) | AVE I2A R@1 / R@5 / mAP (%) |
|---|---|---:|---:|---:|---:|---:|
| Random Baseline | — | — | 0.02 / 0.06 / 0.17 | 0.02 / 0.06 / 0.17 | 0.02 / 0.12 / 0.25 | 0.02 / 0.12 / 0.25 |
| Wav2CLIP (ICASSP 2022) | Paired A–V (200k VGGSound) | 11.7M | 0.58 / 3.16 / 2.52 | 1.12 / 4.34 / 3.47 | 0.76 / 3.08 / 2.80 | 1.14 / 4.42 / 4.01 |
| AudioCLIP (ICASSP 2022) | Paired A–V–T (1.8M AudioSet) | 134.1M | 1.00 / 4.02 / 3.10 | 1.58 / 5.92 / 4.43 | 0.22 / 0.85 / 0.98 | 1.00 / 2.83 / 2.50 |
| C-MCR (NeurIPS 2023) | Text-bridged MLP (2.33M txt) | 2.1M | 1.38 / 5.40 / 4.57 | 1.58 / 5.98 / 4.92 | 1.25 / 4.54 / 4.11 | 1.25 / 4.44 / 4.13 |
| **Proposed: OP PCA-128 (Mod. Mean)** | **Text-bridged SVD (10k txt)** | **0** | **1.06** / 3.58 / **3.35** | 0.90 / 3.82 / 3.39 | **0.85** / 3.64 / 3.24 | 0.63 / 3.56 / 3.16 |
| **Proposed: OP PCA-192 (Mod. Mean)** | **Text-bridged SVD (10k txt)** | **0** | 0.74 / **3.70** / 3.20 | **1.02** / 3.98 / **3.62** | 0.73 / **4.00** / **3.27** | 0.98 / **3.88** / **3.47** |
| **Proposed: OP 512-d (Mod. Mean)** | **Text-bridged SVD (10k txt)** | **0** | 0.80 / 3.44 / 3.12 | 0.98 / **4.10** / 3.60 | 0.63 / 3.56 / 3.08 | **1.00** / 3.83 / 3.43 |

---

## Interactive Audio–Image Retrieval Showcase

Audition all 10 extracted Flickr-SoundNet real `.mp3` audio queries and inspect their Top-4 retrieved images interactively:
- **Live GitHub Pages Demo:** https://aivietnam-aio-thaivo.github.io/training-free-audio-vision-alignment/
- **Offline Self-Contained HTML:** [`docs/index.html`](docs/index.html)

*(Note: The qualitative showcase displays curated top-scoring Rank-1 success cases across diverse acoustic categories out of 53 Rank-1 hits / 5,000 queries.)*

---

## Repository Structure

```text
.
├── report/
│   ├── audio_image_alignment_report.pdf   # Compiled 17-page NeurIPS-style preprint
│   ├── audio_image_alignment_report.tex   # Primary LaTeX manuscript source
│   ├── references.bib                     # 19 programmatically verified BibTeX entries
│   └── figures/                           # Publication vector PDF/SVG & 300-DPI PNG figures
├── docs/
│   └── index.html                         # GitHub Pages interactive audio-image demo
├── src/
│   ├── embed_extract.py                   # Frozen CLAP & CLIP embedding extraction
│   ├── procrustes_ablation.py             # Centering, Whitening/CORAL, PCA-k, Anchor-N
│   ├── calibration_split_test.py          # 5-seed Inductive Calibration Split (1k Cal / 4k Test)
│   ├── run_bidirectional_benchmark.py     # Bidirectional A2I & I2A benchmark
│   ├── compute_paper_metrics.py           # OLS vs. OP & Maystre et al. (2025) Procrustes Bounds
│   ├── compute_controlled_ablations.py    # Controlled OLS vs. OP centering & anchor-N ablations
│   └── extract_qualitative_media.py       # Real Flickr-SoundNet audio/image extraction
├── scripts/
│   ├── build_academic_pipeline_svg.py     # Editable vector pipeline diagram builder
│   ├── build_method_ols_vs_op_svg.py      # 3-panel OP vs. OLS geometric comparison diagram
│   ├── build_controlled_exp_figures.py    # Controlled experiment figures
│   ├── build_qualitative_retrieval_svg.py # Qualitative Rank-1 retrieval grid (Fig. 9)
│   ├── build_qualitative_html_demo.py     # Self-contained interactive HTML generator
│   └── generate_report_figures.py         # UMAP, spectral anisotropy, bounds & appendix plots
├── outputs/
│   ├── paper_metrics/                     # Reproducible CSV/JSON tables for the paper
│   └── bidirectional/                     # Bidirectional ablation CSVs
├── data/                                  # Basic text anchor sentence corpus (10,192 phrases)
└── requirements.txt
```

---

## Reproducing Experiments

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Extract embeddings on Kaggle GPU T4 (or load cached `outputs/embeddings/*.npz`):**
   ```bash
   python -m src.run_experiment
   python -m src.calibration_split_test
   ```
3. **Run local linear-algebraic benchmarks & generate all paper figures:**
   ```bash
   python -m src.compute_paper_metrics
   python -m src.compute_controlled_ablations
   python scripts/build_controlled_exp_figures.py
   ```

---

## Citation

```bibtex
@misc{vo2026zeroparameter,
  author = {Vo, Thai},
  title  = {Zero-Parameter, Training-Free Audio--Vision Alignment: Linear-Algebraic Stitching and Modality-Gap Geometry Between CLAP and CLIP},
  year   = {2026},
  url    = {https://github.com/AIVIETNAM-AIO-ThaiVo/training-free-audio-vision-alignment}
}
```
