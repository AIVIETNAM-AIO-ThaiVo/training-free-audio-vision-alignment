# data - text anchor corpora (Stage 01 Input)

One job: store the text anchor CSVs used as the zero-shot semantic bridge between CLAP and CLIP.

## Inputs
- Reference (every run): `../_shared/conventions.md`
- Working (regenerating CSVs): `../scripts/build_basic_csv.ps1`
- Working (regenerating descriptive CSV): `../scripts/build_anchor_csv.ps1`

Do NOT load: `../outputs/`, `../_archive/`, `../report/`.

## Process
1. Use `anchor_sentences_basic.csv` (10,192 generic phrases) as the default text bridge.
2. Use `anchor_sentences.csv` only for the descriptive-anchor ablation (`src/extract_descriptive_anchors.py`).
3. Do not edit CSV rows manually; regenerate via the PowerShell builders above if the corpus changes.

## Outputs
- `anchor_sentences_basic.csv` -> `data/`
- `anchor_sentences.csv` -> `data/`

## Check
Confirm both CSVs exist, are non-empty, and `anchor_sentences_basic.csv` contains 10,192 anchor rows before running `src/embed_extract.py`.
