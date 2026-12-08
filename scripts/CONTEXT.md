# scripts - publication figure & demo builders (Stage 03)

One job: render all paper figures (300 DPI PNG + vector PDF) into `report/figures/` and build the self-contained interactive HTML demo at `docs/index.html`.

## Inputs
- Working (paper metrics): `../outputs/paper_metrics/ols_vs_procrustes_5000.csv`
- Working (AVE metrics): `../outputs/paper_metrics/ave_benchmark_full.csv`
- Working (bidirectional ablations): `../outputs/bidirectional/ablation_moments_bidir.csv`
- Working (qualitative media): `../outputs/qualitative_media/manifest.json`
- Reference (every run): `../_shared/conventions.md`

Do NOT load: `../_archive/`, `../SDF Proposal/`, `fill_sdf_proposal.py`, `port_to_v51.py`.

## Process
1. If any required CSV/JSON input in `../outputs/` is missing, stop and run Stage 02 (`../src/CONTEXT.md`) first.
2. Regenerate active figures from workspace root:
   - `py scripts/generate_report_figures.py`
   - `py scripts/build_controlled_exp_figures.py`
   - `py scripts/build_ave_retrieval_fig.py`
   - `py scripts/build_academic_pipeline_svg.py`
   - `py scripts/build_method_ols_vs_op_svg.py`
   - `py scripts/build_qualitative_retrieval_svg.py`
3. Rebuild the interactive GitHub Pages demo:
   - `py scripts/build_qualitative_html_demo.py`

## Outputs
- Active paper figures (`fig_*.pdf`, `fig_*.png`) -> `../report/figures/`
- Interactive audio-image demo (`index.html`) -> `../docs/`

## Check
Inspect rendered figures visually (`visual-chart-qa`: zero label overlap, crisp `#000000` typography, balanced layout) and verify `../docs/index.html` opens cleanly with audio playback before compiling Stage 04.
