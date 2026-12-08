# Kaggle KRun & Cache Operations (L3 Factory)

How GPU embedding extraction and local cached execution operate in this workspace.

## Environment

- Local interpreter: `py` (Python 3.13)
- Kaggle runner: `py -m krun` (KRun 0.2.1, auth `vhunhqucthilhp`)
- Datasets on Kaggle:
  - `vhunhqucthilhp/flickr-soundnet-annotated`
  - `vhunhqucthilhp/anchor-sentence`

## Standard commands

Submit a GPU T4 job from workspace root:
```powershell
py -m krun run -m src.<module> --project . --gpu T4 --internet --dataset vhunhqucthilhp/flickr-soundnet-annotated --dataset vhunhqucthilhp/anchor-sentence
```

Monitor and fetch outputs:
```powershell
py -m krun status <JOB_ID> --project .
py -m krun wait <JOB_ID> --project .
py -m krun logs <JOB_ID> --project .
```

Downloaded Kaggle artifacts land in `.krun/jobs/<job-id>/output/krun_outputs/outputs/`.

## Local cache & upload hygiene

- **Cache-first execution:** If `outputs/embeddings/` already contains `anchor_embeddings.npz`, `flickr_embeddings.npz`, and `ave_embeddings.npz`, all ablation and metric scripts read locally in seconds instead of re-extracting on Kaggle.
- **Keep `.krunignore` tight:** Always exclude `.krun/`, `.tools/`, `_archive/`, `_shared/`, `_tools/`, `SDF Proposal/`, `outputs/`, `figures/`, `report/`, `docs/`, `data/`, and binary extensions (`*.npz`, `*.npy`, `*.pt`, `*.pth`, `*.png`, `*.pdf`, `*.jpg`) so upload bundles stay small.
