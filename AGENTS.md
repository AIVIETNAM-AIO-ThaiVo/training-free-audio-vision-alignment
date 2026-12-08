# Project 1 — Zero-Parameter Audio–Vision Alignment (CLAP → CLIP)

Training-free linear-algebraic alignment between `laion/clap-htsat-unfused` (512-d) and `openai/clip-vit-base-patch32` (512-d) via 10,192 text anchors, Orthogonal Procrustes, and modality-gap centering. Deliverable: reproducible experiments, 17-page LaTeX paper (`report/audio_image_alignment_report.pdf`), and GitHub Pages demo (`docs/index.html`).

## Where things live

| Folder | Role (ICM) | What it holds |
|---|---|---|
| [CONTEXT.md](CONTEXT.md) | L1 Pipeline Map | 4-stage flow, broken-invariant rationale, status check |
| `_shared/` | L3 Factory | Stable rules: [conventions.md](_shared/conventions.md), [krun-ops.md](_shared/krun-ops.md) |
| `_tools/` | ICM Tools | Link & input verifier (`py -I _tools/links.py`) |
| `data/` | Stage 01 Input | Text anchor corpora ([CONTEXT.md](data/CONTEXT.md)) |
| `src/` | Stage 01–02 Code | Embedding extraction & linear-algebra benchmarks ([CONTEXT.md](src/CONTEXT.md)) |
| `outputs/` | Stage 01–02 Product | Cached `.npz` embeddings, paper metrics CSV/JSON ([CONTEXT.md](outputs/CONTEXT.md)) |
| `scripts/` | Stage 03 Builders | Active figure & interactive HTML demo builders ([CONTEXT.md](scripts/CONTEXT.md)) |
| `report/` | Stage 04 Manuscript | LaTeX source, active figures, compiled PDF ([CONTEXT.md](report/CONTEXT.md)) |
| `docs/` | Published Demo | GitHub Pages single source of truth ([CONTEXT.md](docs/CONTEXT.md)) |
| `_archive/` | Archive | Legacy notebooks, old figures, superseded drafts & scripts |

## Route by task

| If you need to... | Go to | Then stop at |
|---|---|---|
| Understand the full research pipeline | [CONTEXT.md](CONTEXT.md) | stage list |
| Run Kaggle GPU jobs or manage cache | [_shared/krun-ops.md](_shared/krun-ops.md) | job status / local cache check |
| Check experimental & visual invariants | [_shared/conventions.md](_shared/conventions.md) | invariant checklist |
| Extract embeddings or run ablations | [src/CONTEXT.md](src/CONTEXT.md) | `outputs/` CSV/JSON check |
| Regenerate paper figures or HTML demo | [scripts/CONTEXT.md](scripts/CONTEXT.md) | visual QA / HTML check |
| Edit or compile the LaTeX manuscript | [report/CONTEXT.md](report/CONTEXT.md) | `tectonic` + `pdf-qa` check |
| Verify all workspace links & inputs | `py -I _tools/links.py` | 0 broken links |

## The one rule

Read only the `CONTEXT.md` and `_shared/` references needed for your stage; never load `_archive/` or raw `outputs/` unless the stage contract asks for them.
