from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer, CLIPModel

from src.embed_extract import (
    CLAP_MODEL_ID,
    CLIP_MODEL_ID,
    encode_texts,
)


def find_descriptive_anchor_csv(input_root: Path) -> Path:
    preferred = [
        "project_a_anchor_sentences.csv",
        "anchor_sentences.csv",
    ]
    for filename in preferred:
        matches = sorted(input_root.rglob(filename))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not find descriptive anchor CSV under {input_root}. "
        f"Available CSVs: {[str(p) for p in list(input_root.rglob('*.csv'))[:20]]}"
    )


def main() -> None:
    input_root = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path("data")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    anchor_csv = find_descriptive_anchor_csv(input_root)
    anchors = pd.read_csv(anchor_csv)
    if "fit_order" in anchors.columns:
        anchors = anchors.sort_values("fit_order").reset_index(drop=True)
    texts = anchors["text_en"].fillna("").astype(str).tolist()
    print(f"[Descriptive Anchors] Loaded {len(texts)} sentences from {anchor_csv}")
    assert len(texts) == 10192, f"Expected 10192 descriptive anchors, got {len(texts)}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    batch_size = 128
    print(f"[Descriptive Anchors] Device={device}, dtype={dtype}")

    clip_tok = AutoTokenizer.from_pretrained(CLIP_MODEL_ID)
    clip_model = (
        CLIPModel.from_pretrained(CLIP_MODEL_ID, torch_dtype=dtype if device == "cuda" else None)
        .to(device)
        .eval()
    )
    Y_text = encode_texts(texts, clip_tok, clip_model, device=device, batch_size=batch_size)
    del clip_model, clip_tok
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    clap_tok = AutoTokenizer.from_pretrained(CLAP_MODEL_ID)
    clap_model = (
        AutoModel.from_pretrained(CLAP_MODEL_ID, torch_dtype=dtype if device == "cuda" else None)
        .to(device)
        .eval()
    )
    X_text = encode_texts(texts, clap_tok, clap_model, device=device, batch_size=batch_size)
    del clap_model, clap_tok
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    assert X_text.shape == Y_text.shape == (10192, 512), (
        f"Unexpected shapes: X_text={X_text.shape}, Y_text={Y_text.shape}"
    )
    assert np.isfinite(X_text).all() and np.isfinite(Y_text).all()

    out_path = out_dir / "anchor_descriptive_embeddings.npz"
    save_kwargs = {
        "X_text": X_text.astype(np.float32),
        "Y_text": Y_text.astype(np.float32),
    }
    if "fit_order" in anchors.columns:
        save_kwargs["fit_order"] = anchors["fit_order"].to_numpy(dtype=np.int64)
    np.savez_compressed(out_path, **save_kwargs)
    print(f"[Descriptive Anchors] Saved {out_path}: X_text={X_text.shape}, Y_text={Y_text.shape}")


if __name__ == "__main__":
    main()
