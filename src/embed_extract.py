from __future__ import annotations

import gc
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoTokenizer,
    CLIPModel,
    CLIPProcessor,
    ClapModel,
    ClapProcessor,
)

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
CLAP_MODEL_ID = "laion/clap-htsat-unfused"
AUDIO_SAMPLE_RATE = 48000

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def extract_embedding_tensor(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    for attr in ("audio_embeds", "image_embeds", "text_embeds", "pooler_output", "last_hidden_state"):
        val = getattr(output, attr, None)
        if val is not None and torch.is_tensor(val):
            return val[:, 0] if attr == "last_hidden_state" else val
    if isinstance(output, (tuple, list)):
        for val in output:
            if torch.is_tensor(val):
                return val
    raise TypeError(f"Cannot extract tensor from output type={type(output)}")


def find_anchor_csv(input_root: Path) -> Path:
    preferred = [
        "project_a_anchor_sentences_basic.csv",
        "anchor_sentences_basic.csv",
        "project_a_anchor_sentences.csv",
    ]
    for filename in preferred:
        matches = sorted(input_root.rglob(filename))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not find basic anchor CSV under {input_root}. "
        f"Available CSVs: {[str(p) for p in list(input_root.rglob('*.csv'))[:10]]}"
    )


def find_flickr_dataset_root(input_root: Path) -> tuple[Path, Path]:
    dataset_dirs = [p for p in sorted(input_root.rglob("Dataset")) if p.is_dir()]
    if not dataset_dirs:
        raise FileNotFoundError(f"Could not find 'Dataset' directory under {input_root}")
    dataset_root = dataset_dirs[-1]
    data_root = dataset_root / "Data"
    ann_root = dataset_root / "Annotations"
    if not data_root.exists():
        raise FileNotFoundError(f"Missing Data directory: {data_root}")
    return data_root, ann_root


def canonical_id(path: Path) -> str:
    name = path.name.lower()
    suffixes = [
        ".mp4.mp3", ".wav", ".flac", ".ogg", ".m4a", ".mp3",
        ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".xml",
    ]
    for suffix in suffixes:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    while name.endswith((".mp4", ".avi", ".mov")):
        name = name.rsplit(".", 1)[0]
    return name


def parse_xml_label(xml_path: Path | None) -> str:
    if xml_path is None or not xml_path.exists():
        return "unknown"
    try:
        root = ET.parse(xml_path).getroot()
        names = [el.text.strip().lower() for el in root.findall(".//object/name") if el.text and el.text.strip()]
        if names:
            return names[0]
        for tag in ("label", "category", "class", "name"):
            el = root.find(f".//{tag}")
            if el is not None and el.text and el.text.strip():
                return el.text.strip().lower()
    except Exception:
        pass
    return "unknown"


def discover_flickr_pairs(data_root: Path, ann_root: Path) -> pd.DataFrame:
    audio_files = sorted([p for p in data_root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS])
    image_files = sorted([p for p in data_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    ann_files = sorted(ann_root.rglob("*.xml")) if ann_root.exists() else []

    audio_by_id = {}
    for p in audio_files:
        audio_by_id.setdefault(canonical_id(p), p)

    image_by_id = {}
    for p in image_files:
        image_by_id.setdefault(canonical_id(p), p)

    ann_by_id = {}
    for p in ann_files:
        ann_by_id.setdefault(canonical_id(p), p)

    if ann_files:
        candidate_ids = sorted(ann_by_id.keys())
    else:
        candidate_ids = sorted(set(audio_by_id.keys()) & set(image_by_id.keys()))

    pairs = []
    for item_id in candidate_ids:
        a_path = audio_by_id.get(item_id)
        i_path = image_by_id.get(item_id)
        if a_path is not None and i_path is not None:
            pairs.append({
                "pair_id": item_id,
                "audio_path": str(a_path),
                "image_path": str(i_path),
                "xml_label": parse_xml_label(ann_by_id.get(item_id)),
                "folder_group": a_path.parent.name,
            })
    df = pd.DataFrame(pairs)
    print(f"[Flickr] audio={len(audio_files)}, image={len(image_files)}, ann={len(ann_files)}, valid_pairs={len(df)}")
    return df


def encode_texts(texts: list[str], tokenizer: Any, model: Any, device: str, batch_size: int = 128) -> np.ndarray:
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = model.get_text_features(**inputs)
        emb = extract_embedding_tensor(out).detach().float().cpu().numpy()
        chunks.append(emb)
    return l2_normalize_rows(np.vstack(chunks))


def extract_anchor_embeddings(
    input_root: Path,
    out_dir: Path,
    device: str,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    anchor_csv = find_anchor_csv(input_root)
    anchors = pd.read_csv(anchor_csv).sort_values("fit_order").reset_index(drop=True)
    texts = anchors["text_en"].fillna("").astype(str).tolist()
    print(f"[Anchors] Loaded {len(texts)} basic anchors from {anchor_csv}")

    dtype = torch.float16 if device == "cuda" else torch.float32

    clip_tok = AutoTokenizer.from_pretrained(CLIP_MODEL_ID)
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID, torch_dtype=dtype if device == "cuda" else None).to(device).eval()
    Y_text = encode_texts(texts, clip_tok, clip_model, device=device, batch_size=batch_size)
    del clip_model, clip_tok
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    clap_tok = AutoTokenizer.from_pretrained(CLAP_MODEL_ID)
    clap_model = AutoModel.from_pretrained(CLAP_MODEL_ID, torch_dtype=dtype if device == "cuda" else None).to(device).eval()
    X_text = encode_texts(texts, clap_tok, clap_model, device=device, batch_size=batch_size)
    del clap_model, clap_tok
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    assert X_text.shape == Y_text.shape, f"Shape mismatch: {X_text.shape} vs {Y_text.shape}"
    assert np.isfinite(X_text).all() and np.isfinite(Y_text).all()

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "anchor_embeddings.npz",
        X_text=X_text.astype(np.float32),
        Y_text=Y_text.astype(np.float32),
        fit_order=anchors["fit_order"].to_numpy(dtype=np.int64),
    )
    cols_to_save = [c for c in ["anchor_id", "fit_order", "text_en", "semantic_family", "scene_context"] if c in anchors.columns]
    anchors[cols_to_save].to_csv(out_dir / "anchors_meta.csv", index=False)
    print(f"[Anchors] Saved X_text={X_text.shape}, Y_text={Y_text.shape}")
    return X_text, Y_text, anchors


def extract_flickr_embeddings(
    input_root: Path,
    out_dir: Path,
    device: str,
    audio_batch_size: int = 16,
    image_batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    data_root, ann_root = find_flickr_dataset_root(input_root)
    pairs_df = discover_flickr_pairs(data_root, ann_root)

    # 1. Encode audio with CLAP
    print("[Flickr] Loading CLAP for audio encoding...")
    clap_proc = ClapProcessor.from_pretrained(CLAP_MODEL_ID)
    clap_model = ClapModel.from_pretrained(CLAP_MODEL_ID).to(device).eval()

    audio_embeds_list: list[np.ndarray] = []
    valid_rows_audio: list[dict[str, Any]] = []
    audio_errors: list[dict[str, str]] = []

    for start in tqdm(range(0, len(pairs_df), audio_batch_size), desc="CLAP Audio"):
        batch_df = pairs_df.iloc[start:start + audio_batch_size]
        batch_audios = []
        batch_rows = []
        for _, row in batch_df.iterrows():
            try:
                wav, _ = librosa.load(str(row["audio_path"]), sr=AUDIO_SAMPLE_RATE, mono=True)
                wav = np.asarray(wav, dtype=np.float32)
                if wav.size == 0:
                    raise ValueError("Empty audio")
                batch_audios.append(wav)
                batch_rows.append(row.to_dict())
            except Exception as err:
                audio_errors.append({"pair_id": str(row["pair_id"]), "error": repr(err)})
        if not batch_audios:
            continue
        try:
            inputs = clap_proc(audios=batch_audios, sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                out = clap_model.get_audio_features(**inputs)
            emb = l2_normalize_rows(extract_embedding_tensor(out).detach().float().cpu().numpy())
            audio_embeds_list.append(emb)
            valid_rows_audio.extend(batch_rows)
        except Exception:
            # Fallback item-by-item
            for wav, row_dict in zip(batch_audios, batch_rows):
                try:
                    inputs = clap_proc(audios=[wav], sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="pt", padding=True)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    with torch.inference_mode():
                        out = clap_model.get_audio_features(**inputs)
                    emb = l2_normalize_rows(extract_embedding_tensor(out).detach().float().cpu().numpy())
                    audio_embeds_list.append(emb)
                    valid_rows_audio.append(row_dict)
                except Exception as err2:
                    audio_errors.append({"pair_id": str(row_dict["pair_id"]), "error": repr(err2)})

    del clap_model, clap_proc
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    X_audio_all = np.vstack(audio_embeds_list).astype(np.float32)
    audio_ok_df = pd.DataFrame(valid_rows_audio).reset_index(drop=True)
    print(f"[Flickr] Audio encoded: {X_audio_all.shape}, errors={len(audio_errors)}")

    # 2. Encode images with CLIP
    print("[Flickr] Loading CLIP for image encoding...")
    clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device).eval()

    final_audio: list[np.ndarray] = []
    final_image: list[np.ndarray] = []
    final_rows: list[dict[str, Any]] = []
    image_errors: list[dict[str, str]] = []

    for start in tqdm(range(0, len(audio_ok_df), image_batch_size), desc="CLIP Image"):
        batch_df = audio_ok_df.iloc[start:start + image_batch_size]
        batch_imgs = []
        batch_idx = []
        for idx, row in batch_df.iterrows():
            try:
                with Image.open(row["image_path"]) as img:
                    batch_imgs.append(img.convert("RGB"))
                batch_idx.append(idx)
            except Exception as err:
                image_errors.append({"pair_id": str(row["pair_id"]), "error": repr(err)})
        if not batch_imgs:
            continue
        inputs = clip_proc(images=batch_imgs, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = clip_model.get_image_features(**inputs)
        emb = l2_normalize_rows(extract_embedding_tensor(out).detach().float().cpu().numpy())
        for local_i, global_idx in enumerate(batch_idx):
            final_audio.append(X_audio_all[global_idx])
            final_image.append(emb[local_i])
            final_rows.append(audio_ok_df.iloc[global_idx].to_dict())

    del clip_model, clip_proc
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    X_audio = np.asarray(final_audio, dtype=np.float32)
    Y_image = np.asarray(final_image, dtype=np.float32)
    final_pairs_df = pd.DataFrame(final_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "flickr_embeddings.npz",
        X_audio=X_audio,
        Y_image=Y_image,
    )
    final_pairs_df[["pair_id", "xml_label", "folder_group"]].to_csv(out_dir / "flickr_pairs_meta.csv", index=False)
    with open(out_dir / "flickr_extract_stats.json", "w", encoding="utf-8") as f:
        json.dump({
            "n_pairs": int(len(final_pairs_df)),
            "audio_errors": len(audio_errors),
            "image_errors": len(image_errors),
            "unique_xml_labels": int(final_pairs_df["xml_label"].nunique()),
            "top_xml_labels": final_pairs_df["xml_label"].value_counts().head(15).to_dict(),
        }, f, indent=2)
    print(f"[Flickr] Saved X_audio={X_audio.shape}, Y_image={Y_image.shape}, image_errors={len(image_errors)}")
    return X_audio, Y_image, final_pairs_df
