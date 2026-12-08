# Cross-covariance (xcov) top-k vs PCA-k — experiment notes (not in the paper yet)

**Method.** Centering, then top-k singular pairs of the centered-anchor cross-covariance `X^T Y`
(`U, S, V^T = svd(Xc^T Yc)`); audio is projected on `U[:, :k]`, image on `V[:, :k]`; cosine scoring.
At k = 512 it is identical to the 512-d Procrustes map. The idea is our own (PLS-style); no paper found that uses this exact form.

**Scripts** (run from the project root, `py -m src.<name>`):
- `compute_icisn_variants.py` -> `final_variants.csv` (xcov_proj / xcov_map vs robust Procrustes, All-but-the-Top)
- `compute_icisn_xcov_test.py` -> `final_xcov_test.csv` (every k, Holm over 12 mAP tests, bootstrap CI for R@1/R@5),
  `final_xcov_heldout.csv` (k chosen on AVE-train, evaluated on AVE-test and Flickr-5k)
- `compute_icisn_xcov_benchmark.py` -> `final_pca_vs_xcov_benchmark.csv` (both methods at their own best k)

**Results (mAP, %).**

| Track | PCA (k) | xcov (k) | Δ, p |
|---|---|---|---|
| Flickr A2I | 3.35 (128) | 3.45 (128) | +0.10, 0.34 |
| Flickr I2A | 3.62 (192) | 3.76 (128) | +0.14, 0.082 |
| AVE A2I | 3.24 (128) | 3.54 (128) | +0.30, 0.009 (Holm over 4: 0.036) |
| AVE I2A | 3.47 (192) | 3.55 (128) | +0.08, 0.32 |

- Same-k comparison: xcov >= PCA in 11 of 12 cells (k < 512); after Holm only I2A at k = 128 is significant
  (both datasets), and PCA at k = 128 is its weak setting for I2A.
- Held-out k (AVE-train -> AVE-test): no gain (A2I -0.54 pp p=0.48; I2A -0.06 pp p=0.92); Flickr-5k +0.24 (p=0.009) / +0.12 (p=0.105).
- R@1 / R@5: nearly all paired-bootstrap CIs include 0. Flickr A2I R@1 is lower for xcov (0.94 vs 1.06).
- k for both methods is chosen on the evaluation benchmarks (same protocol as the paper), so both are mildly optimistic.

**Other directions tried, no reliable gain over PCA-k** (CSV in the same folder): per-dimension standardization
(`final_standardize.csv`), robust/weighted Procrustes, All-but-the-Top (`final_variants.csv`), domain-reweighted
Procrustes (`final_reweight.csv`), soft power-law whitening (`final_softwhiten.csv`). PCA bootstrap on R@1/R@5: `final_pca_boot.csv`.

**Status.** The paper (`report/icisn2027/sec_experiments.tex`) still uses PCA-k. Nothing committed.
