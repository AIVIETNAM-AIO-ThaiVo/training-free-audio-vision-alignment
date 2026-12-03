from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# 10 diverse Rank-1 A2I retrieval candidates from PCA-128 Orthogonal Procrustes (Modality Mean)
# Each entry: (query_pair_id, short_class_hint, top4_pair_ids, top4_scores)
CANDIDATES: list[dict[str, Any]] = [
    {
        "query_id": "3997471425",
        "class_hint": "Dog Barking",
        "family": "domestic_animals",
        "top4_ids": ["3997471425", "5318174106", "2674781785", "15456817429"],
        "top4_scores": [0.3812, 0.3656, 0.3471, 0.3459],
    },
    {
        "query_id": "3768890249",
        "class_hint": "Guitar / Music",
        "family": "instrumental_music",
        "top4_ids": ["3768890249", "16936363069", "11262848583", "8312510474"],
        "top4_scores": [0.5683, 0.5522, 0.5506, 0.5312],
    },
    {
        "query_id": "14915173978",
        "class_hint": "Piano / Band",
        "family": "instrumental_music",
        "top4_ids": ["14915173978", "14556234101", "11444294614", "16617818072"],
        "top4_scores": [0.5308, 0.5293, 0.5165, 0.5163],
    },
    {
        "query_id": "11251040813",
        "class_hint": "Subway Train",
        "family": "air_rail_and_water_transport",
        "top4_ids": ["11251040813", "11127054355", "14571652671", "11796544455"],
        "top4_scores": [0.6159, 0.6134, 0.6090, 0.5939],
    },
    {
        "query_id": "14749682120",
        "class_hint": "Airplane",
        "family": "air_rail_and_water_transport",
        "top4_ids": ["14749682120", "14740134563", "5179373907", "15137420396"],
        "top4_scores": [0.5160, 0.4996, 0.4990, 0.4974],
    },
    {
        "query_id": "12754322005",
        "class_hint": "Flowing River",
        "family": "water_and_natural_flow",
        "top4_ids": ["12754322005", "3440789056", "25700223851", "2741784713"],
        "top4_scores": [0.6128, 0.6076, 0.6009, 0.5979],
    },
    {
        "query_id": "3846547178",
        "class_hint": "Boat / Surf",
        "family": "water_and_natural_flow",
        "top4_ids": ["3846547178", "4660141582", "2697020914", "3370165707"],
        "top4_scores": [0.5069, 0.4575, 0.4421, 0.4297],
    },
    {
        "query_id": "14454409288",
        "class_hint": "Fireworks",
        "family": "fire_explosion_and_thermal_events",
        "top4_ids": ["14454409288", "11957881415", "2733583103", "10784646436"],
        "top4_scores": [0.4386, 0.4362, 0.4360, 0.4328],
    },
    {
        "query_id": "10007103323",
        "class_hint": "Basketball",
        "family": "human_movement_and_sport",
        "top4_ids": ["10007103323", "5507747626", "7876796736", "18069207010"],
        "top4_scores": [0.4691, 0.4497, 0.4450, 0.4440],
    },
    {
        "query_id": "16002001584",
        "class_hint": "Telephone",
        "family": "household_and_daily_actions",
        "top4_ids": ["16002001584", "2559597806", "4265705216", "4479260803"],
        "top4_scores": [0.4443, 0.3442, 0.3286, 0.3286],
    },
]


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


def find_data_root(input_root: Path) -> Path:
    dataset_dirs = [p for p in sorted(input_root.rglob("Dataset")) if p.is_dir()]
    if not dataset_dirs:
        raise FileNotFoundError(f"Could not find Dataset dir under {input_root}")
    data_root = dataset_dirs[-1] / "Data"
    if not data_root.exists():
        raise FileNotFoundError(f"Missing Data dir: {data_root}")
    return data_root


def extract_waveform_envelope(audio_path: Path, n_bins: int = 80) -> list[float]:
    import librosa

    y, _ = librosa.load(str(audio_path), sr=16000, mono=True, duration=10.0)
    if len(y) == 0:
        return [0.1] * n_bins
    y = y / (np.max(np.abs(y)) + 1e-8)
    chunks = np.array_split(np.abs(y), n_bins)
    env = [float(np.sqrt(np.mean(c ** 2))) if len(c) > 0 else 0.0 for c in chunks]
    mx = max(env) + 1e-8
    return [round(v / mx, 4) for v in env]


def main() -> None:
    input_root = Path("/kaggle/input")
    out_dir = Path("outputs/qualitative_media")
    img_out = out_dir / "images"
    aud_out = out_dir / "audio"
    img_out.mkdir(parents=True, exist_ok=True)
    aud_out.mkdir(parents=True, exist_ok=True)

    data_root = find_data_root(input_root)
    print(f"[Qualitative] Scanning {data_root} ...")

    needed_img_ids = {pid for c in CANDIDATES for pid in c["top4_ids"]}
    needed_aud_ids = {c["query_id"] for c in CANDIDATES}

    img_map: dict[str, Path] = {}
    aud_map: dict[str, Path] = {}
    for p in data_root.rglob("*"):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in IMAGE_EXTS:
            cid = canonical_id(p)
            if cid in needed_img_ids and cid not in img_map:
                img_map[cid] = p
        elif suf in AUDIO_EXTS:
            cid = canonical_id(p)
            if cid in needed_aud_ids and cid not in aud_map:
                aud_map[cid] = p

    print(f"[Qualitative] Found images: {len(img_map)}/{len(needed_img_ids)}, audios: {len(aud_map)}/{len(needed_aud_ids)}")

    # Save resized real Flickr images
    saved_imgs = []
    for cid, src_p in sorted(img_map.items()):
        im = Image.open(src_p).convert("RGB")
        im = ImageOps.fit(im, (320, 224), Image.Resampling.LANCZOS)
        dst = img_out / f"{cid}.jpg"
        im.save(dst, quality=90)
        saved_imgs.append(cid)

    # Extract real audio waveform envelopes AND save playable audio files
    waveforms: dict[str, list[float]] = {}
    saved_audio: dict[str, str] = {}
    for cid, src_p in sorted(aud_map.items()):
        try:
            waveforms[cid] = extract_waveform_envelope(src_p, n_bins=72)
        except Exception as exc:
            print(f"[WARN] Audio load failed for {cid}: {exc}")
            waveforms[cid] = []
        try:
            suf = src_p.suffix.lower()
            if suf == ".mp3":
                dst = aud_out / f"{cid}.mp3"
                shutil.copy2(src_p, dst)
                saved_audio[cid] = f"audio/{cid}.mp3"
            else:
                import librosa
                import soundfile as sf
                y, sr = librosa.load(str(src_p), sr=16000, mono=True, duration=10.0)
                dst = aud_out / f"{cid}.wav"
                sf.write(str(dst), y, sr, subtype="PCM_16")
                saved_audio[cid] = f"audio/{cid}.wav"
        except Exception as exc:
            print(f"[WARN] Audio export failed for {cid}: {exc}")

    with open(out_dir / "waveforms.json", "w", encoding="utf-8") as f:
        json.dump(waveforms, f, indent=2)
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"candidates": CANDIDATES, "saved_images": saved_imgs, "saved_audio": saved_audio}, f, indent=2)

    print(f"[Qualitative] Done. Saved {len(saved_imgs)} images, {len(waveforms)} waveforms, and {len(saved_audio)} audio files to {out_dir}")


if __name__ == "__main__":
    main()
