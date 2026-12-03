# %% [markdown]
# Project A — Kaggle setup
#
# Mục tiêu:
# 1) Đọc anchor CSV từ Kaggle Input.
# 2) Ghép các shard embedding CLIP-text và CLAP-text thành hai ma trận.
# 3) Chuẩn hóa và lưu cặp ma trận dùng cho Procrustes / least-squares / MLP.
# 4) Tải Flickr-SoundNet từ Hugging Face vào /kaggle/working.
#
# Dataset Hugging Face:
# https://huggingface.co/datasets/cssen/audio-dataset-flickr-soundnet/tree/main/Dataset/Data

# %% 1. Imports and paths
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working/project_a")
WORK_ROOT.mkdir(parents=True, exist_ok=True)

ANCHOR_FILE_NAMES = [
    "project_a_anchor_sentences_basic.csv",
    "project_a_anchor_sentences.csv",
]

# Nếu auto-detect không đúng, sửa hai list này bằng đường dẫn tuyệt đối trong /kaggle/input.
CLIP_EMBED_FILES = []  # ví dụ: ["/kaggle/input/clip-embeddings/part_00.npy", ...]
CLAP_EMBED_FILES = []  # ví dụ: ["/kaggle/input/clap-embeddings/part_00.npy", ...]

print("INPUT_ROOT:", INPUT_ROOT)
print("WORK_ROOT:", WORK_ROOT)

# %% 2. Locate the anchor CSV
def find_anchor_csv():
    for filename in ANCHOR_FILE_NAMES:
        matches = sorted(INPUT_ROOT.rglob(filename))
        if matches:
            # Ưu tiên file basic nếu có; nếu không dùng file descriptive.
            return matches[0]
    raise FileNotFoundError(
        "Không tìm thấy anchor CSV. Hãy add Dataset chứa project_a_anchor_sentences*.csv vào Kaggle."
    )


anchor_path = find_anchor_csv()
anchors = pd.read_csv(anchor_path)
required_anchor_cols = {"anchor_id", "fit_order", "text_en"}
missing = required_anchor_cols.difference(anchors.columns)
if missing:
    raise ValueError(f"Anchor CSV thiếu cột bắt buộc: {sorted(missing)}")

anchors = anchors.sort_values("fit_order").reset_index(drop=True)
if anchors["anchor_id"].duplicated().any():
    raise ValueError("anchor_id bị trùng.")

print("Anchor file:", anchor_path)
print("Anchor rows:", len(anchors))
display(anchors[["anchor_id", "fit_order", "text_en"]].head(5))

# %% 3. Find embedding shards
def all_embedding_files():
    extensions = {".npy", ".npz", ".pt", ".pth", ".csv", ".parquet"}
    ignored_parts = {"project_a_anchor_sentences.csv", "project_a_anchor_sentences_basic.csv"}
    files = []
    for p in INPUT_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in extensions and p.name not in ignored_parts:
            files.append(p)
    return sorted(files)


def score_name(path, side):
    name = path.name.lower()
    positive = [side, "text", "embedding", "embed", "feature", "features"]
    negative = ["image", "audio", "wav", "frame", "label", "anchor"]
    score = sum(token in name for token in positive) - 2 * sum(token in name for token in negative)
    return score


def autodetect_embedding_files(side):
    files = all_embedding_files()
    ranked = sorted(files, key=lambda p: (-score_name(p, side), str(p)))
    # Chỉ tự chọn file có side token trong tên để tránh ghép nhầm audio/image.
    strict = [p for p in ranked if side in p.name.lower() and any(t in p.name.lower() for t in ["embed", "feature", "text", "matrix"])]
    return strict


if not CLIP_EMBED_FILES:
    CLIP_EMBED_FILES = [str(p) for p in autodetect_embedding_files("clip")]
if not CLAP_EMBED_FILES:
    CLAP_EMBED_FILES = [str(p) for p in autodetect_embedding_files("clap")]

print("CLIP candidates:")
for p in CLIP_EMBED_FILES:
    print("  ", p)
print("CLAP candidates:")
for p in CLAP_EMBED_FILES:
    print("  ", p)

if not CLIP_EMBED_FILES or not CLAP_EMBED_FILES:
    print("\nKhông auto-detect được cả hai nhóm embedding.")
    print("Hãy gán CLIP_EMBED_FILES và CLAP_EMBED_FILES ở Block 1, rồi chạy lại từ Block 3.")

# %% 4. Load one embedding file and concatenate shards
def _to_numpy(value):
    if isinstance(value, np.ndarray):
        return value
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(value)


def load_embedding_file(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return _to_numpy(np.load(path, allow_pickle=False))
    if suffix == ".npz":
        data = np.load(path, allow_pickle=False)
        preferred = ["embeddings", "embedding", "features", "features", "arr_0"]
        key = next((k for k in preferred if k in data.files), data.files[0])
        return _to_numpy(data[key])
    if suffix in {".pt", ".pth"}:
        import torch
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, dict):
            for key in ["embeddings", "embedding", "features", "text_embeddings", "arr_0"]:
                if key in obj:
                    obj = obj[key]
                    break
        return _to_numpy(obj)
    if suffix == ".csv":
        frame = pd.read_csv(path)
        numeric = frame.select_dtypes(include=[np.number])
        if numeric.empty:
            raise ValueError(f"CSV embedding không có cột numeric: {path}")
        return numeric.to_numpy()
    if suffix == ".parquet":
        frame = pd.read_parquet(path)
        numeric = frame.select_dtypes(include=[np.number])
        if numeric.empty:
            raise ValueError(f"Parquet embedding không có cột numeric: {path}")
        return numeric.to_numpy()
    raise ValueError(f"Định dạng embedding chưa hỗ trợ: {path}")


def concat_embedding_shards(paths, name):
    if not paths:
        raise ValueError(f"Chưa có file {name} embedding.")
    arrays = []
    for path in paths:
        arr = load_embedding_file(path)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"{name}: {path} có shape {arr.shape}; cần ma trận 2D.")
        arrays.append(arr.astype(np.float32, copy=False))
        print(f"{name}: {path} -> {arr.shape}")
    dims = {arr.shape[1] for arr in arrays}
    if len(dims) != 1:
        raise ValueError(f"Các shard {name} khác số chiều: {sorted(dims)}")
    matrix = np.concatenate(arrays, axis=0)
    print(f"{name} concatenated:", matrix.shape)
    return matrix


if CLIP_EMBED_FILES and CLAP_EMBED_FILES:
    clip_text = concat_embedding_shards(CLIP_EMBED_FILES, "CLIP-text")
    clap_text = concat_embedding_shards(CLAP_EMBED_FILES, "CLAP-text")
    if len(clip_text) != len(anchors) or len(clap_text) != len(anchors):
        raise ValueError(
            f"Số dòng không khớp: anchors={len(anchors)}, CLIP={len(clip_text)}, CLAP={len(clap_text)}. "
            "Kiểm tra thứ tự shard và số câu anchor đã dùng."
        )
else:
    clip_text = clap_text = None

# %% 5. Normalize, validate, and save the two aligned matrices
def l2_normalize_rows(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


if clip_text is not None and clap_text is not None:
    clip_text_norm = l2_normalize_rows(clip_text)
    clap_text_norm = l2_normalize_rows(clap_text)
    if not np.isfinite(clip_text_norm).all() or not np.isfinite(clap_text_norm).all():
        raise FloatingPointError("Embedding chứa NaN/Inf sau khi chuẩn hóa.")

    # X là source CLAP; Y là target CLIP cho audio -> image.
    X_clap = clap_text_norm
    Y_clip = clip_text_norm

    np.save(WORK_ROOT / "clip_text_matrix.npy", Y_clip)
    np.save(WORK_ROOT / "clap_text_matrix.npy", X_clap)
    np.savez_compressed(
        WORK_ROOT / "project_a_anchor_matrices.npz",
        X_clap=X_clap,
        Y_clip=Y_clip,
        anchor_id=anchors["anchor_id"].astype(str).to_numpy(),
        fit_order=anchors["fit_order"].to_numpy(dtype=np.int64),
    )
    anchors.to_csv(WORK_ROOT / "anchors_used.csv", index=False)

    print("Saved:")
    print("  X_clap:", X_clap.shape)
    print("  Y_clip:", Y_clip.shape)
    print("  ", WORK_ROOT / "project_a_anchor_matrices.npz")

# %% 6. Optional: prepare matrices for Procrustes / least squares
def center_rows(x):
    return x - x.mean(axis=0, keepdims=True)


if clip_text is not None and clap_text is not None:
    # Dùng bản này cho các thí nghiệm có centering.
    X_centered = center_rows(X_clap)
    Y_centered = center_rows(Y_clip)
    np.savez_compressed(
        WORK_ROOT / "project_a_anchor_matrices_centered.npz",
        X=X_centered,
        Y=Y_centered,
        X_mean=X_clap.mean(axis=0),
        Y_mean=Y_clip.mean(axis=0),
    )
    print("Centered matrices:", X_centered.shape, Y_centered.shape)

# %% 7. Install/download Flickr-SoundNet from Hugging Face
# Chạy block này khi muốn tải dataset. Dữ liệu khoảng 355 MB theo trang dataset.
try:
    from huggingface_hub import snapshot_download
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
    from huggingface_hub import snapshot_download

HF_REPO_ID = "cssen/audio-dataset-flickr-soundnet"
HF_DATA_DIR = WORK_ROOT / "flickr_soundnet"
HF_DATA_DIR.mkdir(parents=True, exist_ok=True)

snapshot_path = snapshot_download(
    repo_id=HF_REPO_ID,
    repo_type="dataset",
    revision="main",
    allow_patterns=["Dataset/Data/**"],
    local_dir=str(HF_DATA_DIR),
)
print("Downloaded to:", snapshot_path)

# %% 8. Build a manifest without loading all audio into RAM
soundnet_root = HF_DATA_DIR / "Dataset" / "Data"
if not soundnet_root.exists():
    raise FileNotFoundError(f"Không thấy thư mục dataset: {soundnet_root}")

audio_exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
image_exts = {".jpg", ".jpeg", ".png", ".webp"}
audio_files = sorted(p for p in soundnet_root.rglob("*") if p.is_file() and p.suffix.lower() in audio_exts)
image_files = sorted(p for p in soundnet_root.rglob("*") if p.is_file() and p.suffix.lower() in image_exts)

manifest = pd.DataFrame({
    "path": [str(p) for p in audio_files],
    "filename": [p.name for p in audio_files],
    "stem": [p.stem for p in audio_files],
    "split_dir": [p.parent.name for p in audio_files],
})
manifest.to_csv(WORK_ROOT / "flickr_soundnet_audio_manifest.csv", index=False)

print("Audio files:", len(audio_files))
print("Image files:", len(image_files))
display(manifest.head())

# %% 9. Final sanity checks
print("Project A output directory:", WORK_ROOT)
for p in sorted(WORK_ROOT.rglob("*")):
    if p.is_file():
        print(f"{p.relative_to(WORK_ROOT)}\t{p.stat().st_size / 1024**2:.2f} MB")
