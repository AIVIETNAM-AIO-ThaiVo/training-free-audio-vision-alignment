# report - LaTeX manuscript & compiled PDF (Stage 04)

One job: author and compile the NeurIPS-format technical report (`audio_image_alignment_report.pdf`).

## Inputs
- Working (figures): `figures/fig_pipeline.pdf`
- Working (bibliography): `references.bib`
- Working (style): `neurips_2025.sty`
- Working (metrics reference): `../outputs/paper_metrics/ols_vs_procrustes_5000.csv`
- Reference (every run): `../_shared/conventions.md`

Do NOT load: `../_archive/`, `../outputs/embeddings/`, `../SDF Proposal/`.

## Process
1. Edit only the canonical manuscript `audio_image_alignment_report.tex` and `references.bib`.
2. Compile from `report/` using the bundled portable compiler:
   - `..\.tools\tectonic\tectonic.exe audio_image_alignment_report.tex`
3. Never save duplicate `.tex` drafts or HTML demo copies inside `report/`.

## Outputs
- `audio_image_alignment_report.pdf` -> `report/`

## Check
Run `pdf-qa` on `audio_image_alignment_report.pdf` (verify 0 LaTeX undefined references, clean page breaks, no clipped figures/tables) before committing or pushing.
