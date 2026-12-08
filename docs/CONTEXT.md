# docs - GitHub Pages interactive demo (Published Output)

One job: serve the single canonical self-contained interactive audio-image retrieval demo on GitHub Pages.

## Inputs
- Working (builder script): `../scripts/build_qualitative_html_demo.py`
- Working (media manifest): `../outputs/qualitative_media/manifest.json`
- Reference (every run): `../_shared/conventions.md`

Do NOT load: `index.html` raw base64 body (3.77 MB) into LLM context.

## Process
1. Never hand-edit `index.html`; regenerate it by running `py scripts/build_qualitative_html_demo.py` from workspace root.
2. Keep `docs/index.html` as the sole copy of the HTML demo (do not duplicate into `report/`).

## Outputs
- `index.html` -> `docs/`

## Check
Confirm `index.html` is non-empty, loads without console errors in a browser, and plays embedded audio clips.
