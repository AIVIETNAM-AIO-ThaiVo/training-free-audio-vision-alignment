# outputs - cached embeddings & benchmark artifacts (Stage 01–02 Product)

One job: hold generated binary embedding caches, metric CSV/JSON tables, and qualitative media consumed by `scripts/`.

## Inputs
- Working (producer): `../src/CONTEXT.md`
- Reference (every run): `../_shared/conventions.md`

Do NOT load: raw `.npz` files into LLM context; inspect only small summary CSV/JSON files when verifying numbers.

## Process
1. Treat `outputs/` strictly as generated product — never hand-edit CSV/JSON tables.
2. Keep `outputs/embeddings/` and `outputs/qualitative_media/` gitignored and excluded from `.krunignore`.
3. Track only lightweight reproducible tables (`outputs/paper_metrics/*.csv`, `outputs/bidirectional/*.csv`) in git.

## Outputs
- `embeddings/` (local binary cache: `.npz` + metadata CSV/JSON)
- `bidirectional/` (bidirectional A2I/I2A ablation tables)
- `paper_metrics/` (tables cited in the LaTeX manuscript)
- `qualitative_media/` (audio clips, images, waveforms for demo & Fig. 9)

## Check
Confirm all expected CSV/JSON tables in `paper_metrics/` and `bidirectional/` are non-empty and free of `NaN` values before running Stage 03 (`../scripts/CONTEXT.md`).
