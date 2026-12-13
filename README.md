# ZeroBridge: Training-Free Bridging of Frozen Contrastive Encoders Through a Shared Modality

Official implementation of **ZeroBridge**, a training-free, zero-parameter linear bridge connecting frozen contrastive encoders through a shared modality (instantiated for audio–image retrieval with frozen **LAION-CLAP** and **OpenAI CLIP** via `2,400` short text anchors).

![ZeroBridge Pipeline](assets/pipeline.png)

## Overview

ZeroBridge aligns two independently trained contrastive encoders (e.g., `laion/clap-htsat-unfused` and `openai/clip-vit-base-patch32`) with **0 trainable parameters** and **0 paired audio–image data** in two closed-form steps:

1. **Modality-Mean Centering:** Subtracts per-modality centroids estimated from a small unlabeled, unpaired buffer ($\sim 100$ samples suffice), collapsing the cross-modal modality gap and removing hubness.
2. **Cross-Covariance Truncation (`xcov-k`):** Projects both centered spaces onto the top-$k$ singular vectors ($k = 128$) of the centered shared-modality anchor cross-covariance $\mathbf{X}_c^\top \mathbf{Y}_c$ (reproducing Orthogonal Procrustes scores at full rank $k = d$, while discarding low-energy anchor directions).

Fitting `xcov-128` on $N = 2{,}400$ text anchors takes **$0.14\,\text{s}$ on CPU**.

---

## File Structure

```
.
├── assets/
│   ├── pipeline.png               # ZeroBridge overview diagram
│   └── analysis.png               # Gap, hubness, anchor coverage, and buffer-size analysis
├── data/
│   └── anchors_48fam_2400.csv     # 2,400 short English text anchors (48 semantic families × 50)
├── zerobridge/
│   ├── __init__.py
│   ├── bridge.py                  # ZeroBridge (centering + xcov-k) & training-free baselines
│   ├── encoders.py                # Frozen LAION-CLAP and CLIP ViT-B/32 extractors
│   └── metrics.py                 # A2I/I2A R@1, R@5, mAP, hubness skewness, permutation tests
├── scripts/
│   ├── reproduce_tables.py        # Reproduce Table 1 (Main Results) & Table 2 (Ablation)
│   └── plot_analysis.py           # Regenerate assets/analysis.png from results/*.csv
├── results/                       # Verified CSV metrics for tables and analysis plots
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
conda create -n zerobridge python=3.10
conda activate zerobridge
pip install -r requirements.txt
```

Pretrained frozen encoders are downloaded automatically from Hugging Face on first run:
- **Audio–Text:** [`laion/clap-htsat-unfused`](https://huggingface.co/laion/clap-htsat-unfused) (512-d)
- **Image–Text:** [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) (512-d)

---

## Usage

### Quickstart Inference

```python
import pandas as pd
from zerobridge import ZeroBridge
from zerobridge.encoders import FrozenEncoders

# 1. Load frozen encoders & encode the 2,400 shared-modality text anchors
enc = FrozenEncoders()
anchors = pd.read_csv("data/anchors_48fam_2400.csv")["text_en"].tolist()
X_text, Y_text = enc.encode_text_anchors(anchors)

# 2. Fit ZeroBridge (closed-form SVD, ~0.14 s on CPU)
bridge = ZeroBridge(k=128, center=True).fit(X_text, Y_text)

# 3. Encode audio queries and image gallery
audio_embeds = enc.encode_audio(["dog.wav", "guitar.wav", "train.wav"])
image_embeds = enc.encode_images(["dog.jpg", "guitar.jpg", "train.jpg"])

# 4. Calibrate modality centroids from unlabeled buffers (optional: defaults to input batch)
bridge.calibrate(audio_buffer=audio_embeds, image_buffer=image_embeds)

# 5. Plain cosine similarity matrix S[i, j] = s(a_i, v_j)
sim = bridge.score(audio_embeds, image_embeds)
print(sim)
```

### Reproducing Paper Results & Figures

1. **Reproduce Table 1 & Table 2** (from cached `.npz` embeddings):
   ```bash
   python scripts/reproduce_tables.py \
       --anchors-npz <path/to/anchors_48fam_2400.npz> \
       --flickr-npz <path/to/flickr_embeddings.npz> \
       --ave-npz <path/to/ave_embeddings.npz>
   ```
2. **Regenerate the 4-panel analysis figure (`assets/analysis.png`):**
   ```bash
   python scripts/plot_analysis.py
   ```

---

## Main Results

Zero-shot audio–image retrieval (**mAP %**, plain cosine scoring) on **Flickr-SoundNet** (5,000 pairs) and **AVE** (4,097 clips):

| Method | Params | Bridge Data | Flickr A2I | Flickr I2A | AVE A2I | AVE I2A | Avg mAP |
|---|---:|---|---:|---:|---:|---:|---:|
| *Training-free shared-modality alignment* | | | | | | | |
| Naive OP (uncentered) | 0 | 2.4k text | 2.25 | 2.42 | 3.31 | 2.08 | 2.52 |
| Full-OP (centered) | 0 | 2.4k text | 3.43 | 3.99 | 3.83 | 4.10 | 3.84 |
| PCA-128 OP | 0 | 2.4k text | 3.26 | 3.61 | 3.62 | 3.89 | 3.59 |
| Reg-CCA-128 | 0 | 2.4k text | 3.59 | 3.87 | 3.98 | **4.21** | 3.91 |
| **ZeroBridge (centering + xcov-128)** | **0** | **2.4k text** | **3.65** | **4.01** | **4.16** | 4.09 | **3.98** |
| *Trained baselines (reference, from C-MCR)* | | | | | | | |
| Wav2CLIP | 11.7M | 200k A–V | 2.52 | 3.47 | 2.80 | 4.01 | 3.20 |
| AudioCLIP | 134.1M | 1.8M A–V–T | 3.10 | 4.43 | 0.98 | 2.50 | 2.75 |
| C-MCR | 2.1M | 2.33M text | 4.57 | 4.92 | 4.11 | 4.13 | 4.43 |

![ZeroBridge Analysis](assets/analysis.png)

---

## Acknowledgement

Built on open-source pretrained models and evaluation protocols from [LAION-CLAP](https://github.com/LAION-AI/CLAP), [OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch32), and [C-MCR](https://github.com/MCR-PEFT/C-MCR).

## License

This project is released under the [MIT License](LICENSE).
