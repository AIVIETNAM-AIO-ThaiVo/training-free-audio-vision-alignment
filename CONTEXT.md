# Audio–Vision Alignment — Pipeline Map (L1)

The flow in one line: prepare text anchors → extract CLAP/CLIP embeddings → run closed-form Procrustes & ablation benchmarks → render figures & interactive demo → compile the LaTeX paper.

## Pipeline stages

| Order | Folder | Job | Contract |
|---|---|---|---|
| 01 | `data/` + `src/` | Build anchor corpora & extract L2-normalized embeddings | [data/CONTEXT.md](data/CONTEXT.md), [src/CONTEXT.md](src/CONTEXT.md) |
| 02 | `src/` → `outputs/` | Run Procrustes, OLS, PCA-k, calibration split & AVE metrics | [src/CONTEXT.md](src/CONTEXT.md), [outputs/CONTEXT.md](outputs/CONTEXT.md) |
| 03 | `scripts/` → `report/figures/`, `docs/` | Generate publication figures (300 DPI + PDF) & HTML demo | [scripts/CONTEXT.md](scripts/CONTEXT.md), [docs/CONTEXT.md](docs/CONTEXT.md) |
| 04 | `report/` | Author and compile the NeurIPS-format technical report | [report/CONTEXT.md](report/CONTEXT.md) |

## Factory vs. Product

- **Factory (stable across runs):** [_shared/conventions.md](_shared/conventions.md), [_shared/krun-ops.md](_shared/krun-ops.md), `report/neurips_2025.sty`.
- **Product (regenerated per run):** `outputs/embeddings/`, `outputs/paper_metrics/`, `outputs/bidirectional/`, `report/figures/*.pdf`, `report/audio_image_alignment_report.pdf`, `docs/index.html`.

## Intentional invariant exceptions

- **Invariant 3 (Numbered `stages/01_...` folders):** Kept canonical Python/LaTeX/GitHub Pages paths (`data/`, `src/`, `outputs/`, `scripts/`, `report/`, `docs/`) so `python -m src.<module>`, Kaggle `krun`, `README.md` PDF links, and GitHub Pages (`docs/index.html`) never break. Stage order is encoded in this table instead.
- **Out-of-scope folder:** `SDF Proposal/` (plus `scripts/fill_sdf_proposal.py`, `scripts/port_to_v51.py`) is an untracked conference event proposal kept in place by owner decision; excluded from `.krunignore` and unrelated to the research pipeline.

## Status check

A stage is current when its expected artifacts exist on disk (`outputs/embeddings/*.npz`, `outputs/paper_metrics/*.csv`, `report/figures/fig_*.pdf`, `report/audio_image_alignment_report.pdf`, `docs/index.html`) and `py -I _tools/links.py` exits 0.
