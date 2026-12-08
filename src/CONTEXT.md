# src - embedding extraction & alignment benchmarks (Stage 01–02)

One job: extract L2-normalized CLAP/CLIP embeddings and run closed-form Procrustes, OLS, PCA-k, calibration-split, and AVE benchmarks.

## Inputs
- Working (Stage 01): `../data/anchor_sentences_basic.csv`
- Working (Stage 02 cached embeddings): `../outputs/embeddings/anchor_embeddings.npz`
- Working (Stage 02 Flickr embeddings): `../outputs/embeddings/flickr_embeddings.npz`
- Working (Stage 02 AVE embeddings): `../outputs/embeddings/ave_embeddings.npz`
- Reference (every run): `../_shared/conventions.md`
- Reference (Kaggle GPU jobs): `../_shared/krun-ops.md`

Do NOT load: `../_archive/`, `../report/figures/`, `../docs/`.

## Process
1. If local `.npz` caches in `../outputs/embeddings/` are missing, extract on Kaggle T4 via `py -m krun run -m src.run_experiment --project . --gpu T4 --internet --dataset vhunhqucthilhp/flickr-soundnet-annotated --dataset vhunhqucthilhp/anchor-sentence`.
2. Run local linear-algebraic benchmarks from workspace root:
   - `py -m src.run_bidirectional_benchmark`
   - `py -m src.compute_paper_metrics`
   - `py -m src.compute_controlled_ablations`
   - `py -m src.run_ave_and_cross_dataset`
   - `py -m src.test_descriptive_anchors`
3. Never modify gallery-size parity (4,000 test vs. 4,000 transductive) when comparing Calibration Split results.

## Outputs
- `anchor_embeddings.npz`, `flickr_embeddings.npz`, `ave_embeddings.npz` -> `../outputs/embeddings/`
- Bidirectional ablation CSVs -> `../outputs/bidirectional/`
- Paper metric tables & bounds CSV/JSON -> `../outputs/paper_metrics/`

## Check
Verify `../outputs/paper_metrics/ols_vs_procrustes_5000.csv`, `../outputs/paper_metrics/ave_benchmark_full.csv`, and `../outputs/bidirectional/ablation_moments_bidir.csv` are updated and match the verified baseline invariants in `../_shared/conventions.md`.
