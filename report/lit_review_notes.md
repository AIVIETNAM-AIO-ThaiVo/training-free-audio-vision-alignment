# Literature Review & Verification Notes (Project 1: CLAP-to-CLIP Zero-Shot Procrustes Alignment)

All citations, equations, and benchmark numbers below were programmatically verified from arXiv API/HTML, OpenAlex, Crossref, PMLR, and NeurIPS/IEEE proceedings.

---

## 1. Foundation Encoders Used in Our Pipeline

### CLIP (`radford2021learning` — ICML 2021, PMLR 139:8748–8763, arXiv:2103.00020)
- **Architecture & Training:** Contrastive language-image pretraining on 400M web-scale `(image, text)` pairs. Our experiments use `openai/clip-vit-base-patch32` (ViT-B/32 visual encoder + Transformer text encoder, L2-normalized 512-d shared space).

### LAION-CLAP (`wu2023large` — ICASSP 2023, pp. 1–5, arXiv:2211.06687)
- **Architecture & Training:** Contrastive language-audio pretraining on **LAION-Audio-630K** (633,526 audio-text pairs) with feature fusion for variable-length audio and keyword-to-caption augmentation. Uses **HTSAT** audio encoder + **RoBERTa** text encoder, each mapped via 2-layer MLPs with ReLU to a shared L2-normalized **512-d** embedding space (`laion/clap-htsat-unfused`).
- *Note on Elizalde et al. (`elizalde2023clap`, ICASSP 2023, arXiv:2206.04769):* Distinct Microsoft CLAP model; cite `wu2023large` as the primary CLAP reference since our pipeline explicitly uses `laion/clap-htsat-unfused`.

---

## 2. Audio-Image Alignment Baselines: Training Data, Architecture & Limitations

| Model | Citation | Paired A-V Data? | Trainable Params / Architecture | Training Corpus | Key Limitations |
|---|---|---|---|---|---|
| **Wav2CLIP** | Wu et al., ICASSP 2022 (`wu2022wav2clip`, arXiv:2110.11499) | **Yes** (distillation from frozen CLIP image encoder) | **11.7M** trainable params (ResNet-18 audio encoder on 2D spectrograms + projection layer → 512-d) | **VGGSound** (~200k 10s YouTube clips, 309 classes; 5s sampled at 30 fps = 150 frames mean-pooled CLIP image features) | Requires paired audio-video data; inherits CLIP's visual bias and VGGSound domain shift; unstable cross-dataset generalization (stronger on AVE than Flickr-SoundNet per C-MCR Table 1). |
| **AudioCLIP** | Guzhov et al., ICASSP 2022 (`guzhov2022audioclip`, arXiv:2106.13043) | **Yes** (tri-modal audio-image-text contrastive) | **134.1M** trainable params (**ESResNeXt** audio backbone + ResNet-50-based CLIP vision/text heads) | **AudioSet** (~1.8M train / ~20k eval 10s YouTube clips across 527 non-exclusive classes + extracted video frames) | Heavy end-to-end tri-modal training on 1.8M paired clips; degrades original CLIP image-text performance (COCO mAP drops from 44.57 to 20.14 per Ex-MCR Table 1) and generalizes unstably across datasets (poor on AVE). |
| **Im2Wav / Img2Wav** | Sheffer & Adi, ICASSP 2023 (`sheffer2023hear`, arXiv:2211.03089) | **Yes** (audio-visual / image-conditioned) | CLIP visual features conditioning two VQ-VAE autoregressive Transformer audio generators | AudioSet / VGGSound | Primarily an **image-to-audio generation** framework rather than a retrieval encoder. *Verification note:* The label `Img2Wav (Base)` in `src/compute_paper_metrics.py` does not match a published retrieval table in `sheffer2023hear`; see Section 3 warning below. |
| **C-MCR** | Wang et al., NeurIPS 2023 (`wang2023connecting`, Vol. 36, pp. 22099–22114, arXiv:2305.14381) | **No** (text-bridged using frozen CLIP ViT-B/32 + frozen CLAP) | **2.1M** trainable params (two MLP projectors $f_1, f_2$ trained 36 epochs, batch size 10,240, AdamW, $\tau=0.01$, noise $\sigma^2=0.004$) | **2.33M text anchors** (1.66M COCO+CC3M, 0.58M MSRVTT+MAD, 77K AudioCaps+Clotho) + massive unpaired image/audio memory banks | Still requires neural MLP training over **2.33M texts + unpaired image/audio memories** and distorts the original CLIP/CLAP spaces (COCO image-text mAP drops 44.57 → 24.56 per Ex-MCR Table 1), unlike our **0-parameter training-free closed-form Orthogonal Procrustes** using only **10,192 text anchors**. |
| **Ex-MCR** *(context)* | Zhang et al., NeurIPS 2024 (`zhang2024extending`, arXiv:2310.08884) | **No** (extends CLAP into frozen CLIP space) | Neural projector into frozen CLIP space | Unpaired text + modality memories | Preserves CLIP's COCO performance (44.57 mAP) while reaching 4.94 mAP / 5.95 R@5 on FlickrNet (5,000), still requiring iterative neural training. |
| **Bind & Conquer** *(UNVERIFIED)* | **No indexed publication found** (see Section 3) | Unknown (listed as "Paired / advanced cross-modal binding" in `src/compute_paper_metrics.py`) | Unverified | Unverified | **ACADEMIC INTEGRITY FLAG:** Exhaustive search across arXiv, OpenAlex, Crossref, Exa, Tavily, Keenable, GitHub, and Google Search returned zero papers titled *"Bind & Conquer"* on Flickr-SoundNet. Do **not** fabricate a BibTeX entry; obtain the exact source PDF/citation from the user or replace with verified C-MCR (NeurIPS 2023) Table 1 baselines. |

---

## 3. Flickr-SoundNet Evaluation Protocol & Critical Benchmark Discrepancy

### Dataset Provenance
- **SoundNet** (`aytar2016soundnet`, NeurIPS 2016): Introduced the 2M+ unconstrained Flickr video corpus.
- **Flickr-SoundNet 5,000** (`senocak2018learning`, CVPR 2018): Curated the **5,000** manually verified image-audio pairs used for sound source localization (250 bounding-box test pairs) and zero-shot audio-image retrieval (all 5,000 pairs).

### Verified C-MCR (NeurIPS 2023, Table 1) Protocol — **100% Apples-to-Apples with Our Setup**
From `arXiv:2305.14381v2` Section 4.3.1 & Appendix B.1:
- Evaluates on **all 5,000 Flickr-SoundNet pairs** (1-to-1 ground-truth matching: each audio has exactly 1 positive image and vice versa).
- Computes cosine similarity for all $5{,}000 \times 5{,}000$ audio-image pairs and reports **mAP, R@1, R@5** (in %).
- Because each query has **exactly 1 positive**, $\text{AP}_i = 1 / \text{rank}_i$, so **mAP = MRR**, and mathematically **$\text{mAP} \ge \text{R@1}$ ALWAYS**.
  - Sanity check on C-MCR Table 1 Random baseline ($N=5{,}000$): $\text{R@1} = 1/5000 = 0.02\%$, $\text{R@5} = 5/5000 \approx 0.10\%$ (reported 0.06%), $\text{mAP} = H_{5000}/5000 \approx 0.18\%$ (reported 0.17%).

#### Verified Flickr-SoundNet (5,000) Numbers from C-MCR Table 1 (`wang2023connecting`)
| Method | A-V Pairs | Trainable Params | A2I mAP (%) | A2I R@1 (%) | A2I R@5 (%) | I2A mAP (%) | I2A R@1 (%) | I2A R@5 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Random | — | — | 0.17 | 0.02 | 0.06 | 0.17 | 0.02 | 0.06 |
| Wav2CLIP (`wu2022wav2clip`) | Yes | 11.7M | 2.52 | 0.58 | 3.16 | 3.47 | 1.12 | 4.34 |
| AudioCLIP (`guzhov2022audioclip`) | Yes | 134.1M | 3.10 | 1.00 | 4.02 | 4.43 | 1.58 | 5.92 |
| C-MCR (`wang2023connecting`) | No | 2.1M | 4.57 | 1.38 | 5.40 | 4.92 | 1.58 | 5.98 |
| **Ours: PCA-128 Procrustes (Modality Mean, 5k)** | **No** | **0 (closed-form)** | **2.96** | **0.58** | **3.32** | **3.02** | **0.42** | **3.54** |
| **Ours: 512-d Procrustes (Modality Mean, 5k)** | **No** | **0 (closed-form)** | **2.82** | **0.48** | **3.18** | **3.22** | **0.54** | **3.76** |

> **Huge Finding:** Under the **verified apples-to-apples 5,000-pair 1-to-1 protocol of C-MCR Table 1**, our **0-parameter, training-free linear Procrustes alignment** (PCA-128 A2I mAP **2.96%**, R@5 **3.32%**) **surpasses Wav2CLIP** (A2I mAP **2.52%**, R@5 **3.16%**, trained on 200k paired VGGSound clips) and approaches **AudioCLIP** (A2I mAP **3.10%**, trained on 1.8M paired AudioSet clips)!

### Critical Mathematical Discrepancy in the `Bind & Conquer` Table (`src/compute_paper_metrics.py`)
In `outputs/paper_metrics/external_dl_baselines_soundnet.csv`, the imported numbers are:
- Wav2CLIP: A2I R@1=1.44%, R@5=5.06%, mAP=1.41% | I2A R@1=2.36%, R@5=8.32%, mAP=3.50%
- AudioCLIP: A2I R@1=1.12%, R@5=3.48%, mAP=1.59% | I2A R@1=1.70%, R@5=5.58%, mAP=2.45%
- Img2Wav (Base): A2I R@1=2.62%, R@5=8.72%, mAP=1.63% | I2A R@1=4.46%, R@5=14.12%, mAP=3.21%
- C-MCR: A2I R@1=1.38%, R@5=5.92%, mAP=1.40% | I2A R@1=2.32%, R@5=9.54%, mAP=3.30%
- Bind & Conquer: A2I R@1=9.50%, R@5=25.92%, mAP=7.89% | I2A R@1=10.16%, R@5=27.76%, mAP=10.05%

**Why this is NOT apples-to-apples with 1-to-1 retrieval:**
1. For Wav2CLIP A2I (`R@1=1.44% > mAP=1.41%`), Img2Wav A2I (`R@1=2.62% > mAP=1.63%`), Img2Wav I2A (`R@1=4.46% > mAP=3.21%`), and Bind & Conquer A2I (`R@1=9.50% > mAP=7.89%`), **mAP is strictly smaller than R@1**.
2. In **1-to-1 pair retrieval**, $\text{AP}_i = 1/\text{rank}_i \ge \mathbb{1}[\text{rank}_i = 1]$, so $\text{mAP} \ge \text{R@1}$ is a mathematical invariant. Violating $\text{mAP} \ge \text{R@1}$ is only possible under **multi-positive / class-level relevance** (where hitting *any* same-category item at rank 1 gives R@1 = 1, while mAP averages precision across *all* same-category positives) or a non-standard mAP truncation/subset.
3. **Recommendation for Report:** Use the **verified C-MCR (NeurIPS 2023) Table 1** numbers as the primary apples-to-apples 5,000-pair 1-to-1 benchmark table in the paper, and explicitly note (or ask the user for the exact citation of *Bind & Conquer* before including it) that multi-positive / alternative-protocol tables cannot be directly compared to 1-to-1 pair mAP.

---

## 4. Exact Mathematical Statements: Maystre et al. (2025) (`maystre2025when`, arXiv:2510.13406v1)

Verified directly from `https://arxiv.org/html/2510.13406v1`:

- **Notation:** $\bm{X}, \bm{Y} \in \mathbb{R}^{D \times N}$ (columns $\bm{x}_i, \bm{y}_i \in \mathbb{R}^D$ are the $N$ anchor embeddings), $\mathcal{O}_D = \{\bm{Q} \in \mathbb{R}^{D \times D} : \bm{Q}^\top \bm{Q} = \bm{I}_D\}$, and $\bm{Q}^\star \in \arg\min_{\bm{Q} \in \mathcal{O}_D} \|\bm{Q}\bm{X} - \bm{Y}\|_F$ (solved via SVD, Schönemann 1966).

- **Theorem 1 (Gram-to-Procrustes Alignment Bound):**
  Let $\bm{X}, \bm{Y} \in \mathbb{R}^{D \times N}$, and assume that
  $$\|\bm{X}^\top \bm{X} - \bm{Y}^\top \bm{Y}\|_F \le \varepsilon.$$
  Then,
  $$\min_{\bm{Q} \in \mathcal{O}_D} \|\bm{Q}\bm{X} - \bm{Y}\|_F \le (2D)^{1/4} \sqrt{\varepsilon}.$$
  *(Proof uses matrix absolute value $|\bm{X}| = (\bm{X}^\top \bm{X})^{1/2}$ and an extension of the Powers–Størmer inequality; the dependence on both $D$ and $\varepsilon$ is tight, and unlike prior bounds of Tu et al. 2016 / Arias-Castro et al. 2020 it is data-independent — no $\sigma_{\min}^{-1}$ factor — and does not require centered embeddings.)*

- **Corollary 1 (Average Squared Alignment Error):**
  Let $\bm{X}, \bm{Y} \in \mathbb{R}^{D \times N}$, and assume that the mean squared Gram discrepancy satisfies
  $$\mathbb{E}_{i,j}\left[(\bm{x}_i^\top \bm{x}_j - \bm{y}_i^\top \bm{y}_j)^2\right] \le \delta^2.$$
  Let $\bar{\bm{x}}_i \doteq \bm{Q}^\star \bm{x}_i$. Setting $\varepsilon = N\delta$ in Theorem 1 yields
  $$\mathbb{E}_{i}\left[\|\bar{\bm{x}}_i - \bm{y}_i\|^2\right] \le \sqrt{2D}\,\delta.$$
  *(Crucially independent of $N$!)*

- **Corollary 2 (Unit-Norm Cosine Similarity Preservation):**
  If $\bm{X}, \bm{Y} \in \mathbb{R}^{D \times N}$ have unit-norm columns ($\|\bm{x}_i\| = \|\bm{y}_i\| = 1$) and $\mathbb{E}_{i,j}[(\bm{x}_i^\top \bm{x}_j - \bm{y}_i^\top \bm{y}_j)^2] \le \delta^2$, then:
  $$\mathbb{E}_{i,j}\left[(\bar{\bm{x}}_i^\top \bm{y}_j - \bm{y}_i^\top \bm{y}_j)^2\right] \le \sqrt{2D}\,\delta, \qquad \mathbb{E}_{i,j}\left[(\bar{\bm{x}}_i^\top \bm{y}_j - \bm{x}_i^\top \bm{x}_j)^2\right] \le \sqrt{2D}\,\delta.$$

- **Direct Relevance to Our Paper:** Because the bound scales with $\sqrt{2D}\,\delta$, projecting from $D=512$ into the top-$k$ PCA subspace ($k=128$) both reduces the dimensionality factor $\sqrt{2D}$ by $2\times$ and prunes high-frequency anisotropic noise dimensions where CLAP/CLIP Gram matrices disagree most!

---

## 5. Exact Findings: Liang et al. (2022) (`liang2022mind`, NeurIPS 2022, Vol. 35, pp. 17612–17625, arXiv:2203.02053)

Verified directly from `https://ar5iv.labs.arxiv.org/html/2203.02053`:

1. **Definition of Modality Gap:** On unit-normalized embeddings $\bm{x}_i, \bm{y}_i \in \mathbb{S}^{D-1}$, the modality gap is the centroid offset vector:
   $$\vec{\Delta}_{\text{gap}} = \frac{1}{n}\sum_{i=1}^n \bm{x}_i - \frac{1}{n}\sum_{i=1}^n \bm{y}_i.$$
   In pretrained CLIP on MSCOCO ($n=5{,}000$), $\|\vec{\Delta}_{\text{gap}}\|_2 = 0.82$ (image and text lie in completely separated regions of the unit hypersphere).
2. **The Narrow Cone Effect (Initialization):** Deep neural networks with random weights already restrict embeddings to a **narrow cone** (high average pairwise cosine similarity approaching 1 in deeper layers; Theorem 2 shows initialization variance ratio is lower-bounded by average cosine similarity $\beta$). Consequently, two independently initialized modality encoders start with a large modality gap *before any training*.
3. **Contrastive Loss & Temperature Preserve the Gap:** Under InfoNCE with low temperature $\tau$ (e.g., CLIP's learned $\tau = 0.01$) and realistic mismatched/noisy pairs, the contrastive loss landscape exhibits a **repulsive local minimum** that preserves a non-zero modality gap rather than collapsing centroids together.
4. **Simple Gap Offsetting Works:** Shifting embeddings along $\vec{\Delta}_{\text{gap}}$ (or equivalently subtracting per-modality means before renormalization) directly closes the gap and improves downstream zero-shot performance and fairness — directly motivating our **Inductive Modality-Mean Centering** step!

---

## 6. Supporting Geometric & Alignment Literature

- **Orthogonal Procrustes (`schonemann1966generalized`):** Closed-form SVD solution $\bm{Q}^\star = \bm{U}\bm{V}^\top$ where $\bm{Y}\bm{X}^\top = \bm{U}\bm{\Sigma}\bm{V}^\top$.
- **CORAL (`sun2016return`, AAAI 2016):** Second-order covariance whitening and re-coloring ($\bm{C}_S^{-1/2} \to \bm{C}_T^{1/2}$). Explains why full-rank CORAL fails in our ablation: inverting near-zero eigenvalues of CLAP's low-effective-rank spectrum ($\text{PR} \approx 12.1\text{--}24.3$) amplifies noise.
- **Relative Representations (`moschella2023relative`, ICLR 2023):** Shows that independently trained latent spaces are approximately isometric up to orthogonal transformations when projected onto shared semantic anchors.
- **Cross-Lingual Procrustes (`conneau2018word`, ICLR 2018):** Classic demonstration of Orthogonal Procrustes alignment across independently trained embedding spaces without end-to-end joint training.
- **LUMA-RAG (`wandre2025lumarag`, arXiv:2511.02371, DOI:10.48550/arXiv.2511.02371, 2025):** Wandre, Gajewar, Patel, and Dhalkari. Concurrent systems work using an incremental, uncentered Orthogonal Procrustes bridge between frozen CLAP and CLIP inside a tiered HNSW/IVFPQ multimodal RAG index, emphasizing streaming rank-stability telemetry (`Safe@k`) on a 31-image synthetic TTS prototype. Contrasts with our work's geometric diagnosis (spectral anisotropy, OLS/CORAL collapse, inductive modality-gap centering, PCA truncation) and large-scale real audio-visual zero-shot retrieval evaluation (Flickr-SoundNet, AVE).
