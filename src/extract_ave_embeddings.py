from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoTokenizer, CLIPModel, CLIPProcessor, ClapModel, ClapProcessor

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
CLAP_MODEL_ID = "laion/clap-htsat-unfused"
AUDIO_SAMPLE_RATE = 48000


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


def parse_ave_split_file(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("category&"):
            continue
        parts = line.split("&")
        if len(parts) < 5:
            continue
        cat, vid, qual, s_str, e_str = parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip(), parts[4].strip()
        try:
            s_sec = float(s_str)
            e_sec = float(e_str)
        except ValueError:
            s_sec, e_sec = 0.0, 10.0
        rows.append({
            "video_id": vid,
            "category": cat,
            "quality": qual,
            "start_sec": s_sec,
            "end_sec": e_sec,
        })
    return rows


def discover_ave_dataset(input_root: Path) -> pd.DataFrame:
    ann_matches = sorted(input_root.rglob("Annotations.txt"))
    if not ann_matches:
        raise FileNotFoundError(f"Could not find Annotations.txt under {input_root}")
    ave_root = ann_matches[-1].parent
    print(f"[AVE] Found AVE root: {ave_root}")

    mp4_files = sorted(ave_root.rglob("*.mp4"))
    mp4_by_id = {p.stem: p for p in mp4_files}
    print(f"[AVE] Total .mp4 files on disk: {len(mp4_by_id)}")

    split_map: dict[str, str] = {}
    meta_by_id: dict[str, dict[str, Any]] = {}

    for split_name, fname in [("train", "trainSet.txt"), ("val", "valSet.txt"), ("test", "testSet.txt")]:
        for r in parse_ave_split_file(ave_root / fname):
            vid = r["video_id"]
            if vid not in split_map:
                split_map[vid] = split_name
            if vid not in meta_by_id:
                meta_by_id[vid] = r

    for r in parse_ave_split_file(ave_root / "Annotations.txt"):
        vid = r["video_id"]
        if vid not in meta_by_id:
            meta_by_id[vid] = r

    records: list[dict[str, Any]] = []
    for vid, mp4_path in sorted(mp4_by_id.items()):
        info = meta_by_id.get(vid, {
            "video_id": vid,
            "category": "unknown",
            "quality": "unknown",
            "start_sec": 0.0,
            "end_sec": 10.0,
        })
        records.append({
            "video_id": vid,
            "mp4_path": str(mp4_path),
            "category": info["category"],
            "start_sec": float(info["start_sec"]),
            "end_sec": float(info["end_sec"]),
            "split": split_map.get(vid, "unlisted"),
        })

    df = pd.DataFrame(records)
    print(f"[AVE] Matched valid videos: {len(df)} | Splits: {df['split'].value_counts().to_dict()} | Categories: {df['category'].nunique()}")
    return df


def decode_audio_ffmpeg(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None] | None:
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", row["mp4_path"],
        "-vn", "-ac", "1", "-ar", str(AUDIO_SAMPLE_RATE),
        "-f", "f32le", "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=15
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if wav.size < AUDIO_SAMPLE_RATE // 10:
        return None

    s_idx = max(0, int(round(row["start_sec"] * AUDIO_SAMPLE_RATE)))
    e_idx = min(wav.size, int(round(row["end_sec"] * AUDIO_SAMPLE_RATE)))
    # Skip duplicate event encoding when event covers the full clip (~66% of AVE)
    if s_idx <= AUDIO_SAMPLE_RATE // 10 and e_idx >= wav.size - AUDIO_SAMPLE_RATE // 10:
        wav_ev = None
    elif e_idx - s_idx >= AUDIO_SAMPLE_RATE // 2:
        wav_ev = wav[s_idx:e_idx]
    else:
        wav_ev = None
    return wav, wav_ev


def decode_frames_cv2(row: dict[str, Any]) -> tuple[Image.Image, Image.Image, list[Image.Image]] | None:
    cap = cv2.VideoCapture(row["mp4_path"])
    if not cap.isOpened():
        cap.release()
        return None
    try:
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 1.0 or not np.isfinite(fps):
            fps = max(n_frames / 10.0, 1.0)
        duration = n_frames / fps if n_frames > 0 else 10.0

        def sec_to_idx(t_sec: float) -> int:
            if n_frames <= 0:
                return 0
            return int(np.clip(round(t_sec * fps), 0, max(n_frames - 1, 0)))

        mid_idx = sec_to_idx(0.5 * duration)
        ev_mid_t = float(np.clip(0.5 * (float(row["start_sec"]) + float(row["end_sec"])), 0.0, max(duration - 0.05, 0.0)))
        ev_idx = sec_to_idx(ev_mid_t)
        grid_ts = np.linspace(0.1 * duration, 0.9 * duration, 5)
        grid_idxs = [sec_to_idx(float(t)) for t in grid_ts]

        # Single ascending pass over unique target frame indices eliminates backward H.264 seeks
        # and avoids re-decoding duplicate frames (e.g. mid_idx == grid_idxs[2]).
        targets = sorted(set([mid_idx, ev_idx, *grid_idxs]))
        frames_by_idx: dict[int, Image.Image] = {}
        cur_pos = 0
        for target_idx in targets:
            if n_frames > 0 and target_idx > cur_pos:
                gap = target_idx - cur_pos
                if gap <= 15:
                    for _ in range(gap):
                        if not cap.grab():
                            break
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            ok, bgr = cap.read()
            cur_pos = target_idx + 1
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames_by_idx[target_idx] = Image.fromarray(rgb)

        mid_img = frames_by_idx.get(mid_idx)
        if mid_img is None:
            if frames_by_idx:
                mid_img = next(iter(frames_by_idx.values()))
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    return None
                mid_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        ev_img = None if ev_idx == mid_idx else frames_by_idx.get(ev_idx, None)
        frames_5 = [frames_by_idx.get(idx, mid_img) for idx in grid_idxs]
        return mid_img, ev_img, frames_5
    finally:
        cap.release()


def main() -> None:
    t0 = time.time()
    input_root = Path("/kaggle/input")
    out_dir = Path("outputs/ave_embeddings")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prevent OpenCV internal threadpool from contending/deadlocking with ThreadPoolExecutor
    cv2.setNumThreads(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Extracting AVE CLAP & CLIP Embeddings on {device} ===", flush=True)
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

    df = discover_ave_dataset(input_root)
    rows = df.to_dict(orient="records")

    # 1. CLAP Audio + 28-Category Text Prompt Extraction
    t1 = time.time()
    clap_proc = ClapProcessor.from_pretrained(CLAP_MODEL_ID)
    clap_model = ClapModel.from_pretrained(CLAP_MODEL_ID).to(device).eval()

    audio_batch = 32
    n_audio_batches = (len(rows) + audio_batch - 1) // audio_batch
    X_aud_full_list: list[np.ndarray] = []
    X_aud_ev_list: list[np.ndarray] = []
    audio_ok_rows: list[dict[str, Any]] = []
    audio_err = 0

    def encode_audio_batch(wav_list: list[np.ndarray]) -> np.ndarray:
        inputs = clap_proc(audios=wav_list, sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = clap_model.get_audio_features(**inputs)
        return l2_normalize_rows(extract_embedding_tensor(out).detach().float().cpu().numpy())

    with ThreadPoolExecutor(max_workers=8) as pool:
        for b_idx, start in enumerate(tqdm(range(0, len(rows), audio_batch), desc="CLAP Audio"), start=1):
            chunk = rows[start:start + audio_batch]
            decoded = list(pool.map(decode_audio_ffmpeg, chunk))
            wavs_full: list[np.ndarray] = []
            wavs_ev_sub: list[np.ndarray] = []
            ev_sub_indices: list[int] = []
            ok_chunk: list[dict[str, Any]] = []
            for r, dec in zip(chunk, decoded):
                if dec is None:
                    audio_err += 1
                else:
                    local_i = len(wavs_full)
                    wavs_full.append(dec[0])
                    if dec[1] is not None:
                        wavs_ev_sub.append(dec[1])
                        ev_sub_indices.append(local_i)
                    ok_chunk.append(r)
            if not ok_chunk:
                continue

            emb_full = encode_audio_batch(wavs_full)
            emb_ev = emb_full.copy()
            if wavs_ev_sub:
                emb_ev_sub = encode_audio_batch(wavs_ev_sub)
                for pos, local_i in enumerate(ev_sub_indices):
                    emb_ev[local_i] = emb_ev_sub[pos]
            X_aud_full_list.append(emb_full)
            X_aud_ev_list.append(emb_ev)
            audio_ok_rows.extend(ok_chunk)
            if b_idx == 1 or b_idx % 20 == 0 or b_idx == n_audio_batches:
                print(f"[AVE][CLAP] batch {b_idx}/{n_audio_batches} ({time.time() - t1:.1f}s)", flush=True)

    # Encode AVE category text prompts with CLAP inside Phase 1 (avoids reloading CLAP later)
    audio_categories = sorted({r["category"] for r in audio_ok_rows if r["category"] != "unknown"})
    audio_cat_prompts = [f"a photo or sound of {c.lower()}" for c in audio_categories]
    clap_txt_inp = clap_proc(text=audio_cat_prompts, return_tensors="pt", padding=True, truncation=True)
    clap_txt_inp = {k: v.to(device) for k, v in clap_txt_inp.items()}
    with torch.inference_mode():
        X_cat_text_all = l2_normalize_rows(
            extract_embedding_tensor(clap_model.get_text_features(**clap_txt_inp)).detach().float().cpu().numpy()
        )
    clap_cat_text_map = {c: X_cat_text_all[i] for i, c in enumerate(audio_categories)}

    del clap_model, clap_proc
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    X_audio_full = np.vstack(X_aud_full_list).astype(np.float32)
    X_audio_event = np.vstack(X_aud_ev_list).astype(np.float32)
    print(f"[AVE] Audio done in {time.time() - t1:.1f}s: shape={X_audio_full.shape}, audio_err={audio_err}", flush=True)

    # 2. CLIP Image + 28-Category Text Prompt Extraction
    t2 = time.time()
    try:
        clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID, use_fast=True)
    except Exception:
        clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    clip_model = CLIPModel.from_pretrained(
        CLIP_MODEL_ID,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device).eval()
    # Encode 28 AVE category text prompts up front via clip_proc.tokenizer
    # (avoids transformers 4.55 CLIPImageProcessorFast _valid_processor_keys bug and fails fast).
    clip_txt_inp = clip_proc.tokenizer(
        audio_cat_prompts, return_tensors="pt", padding=True, truncation=True
    )
    clip_txt_inp = {k: v.to(device) for k, v in clip_txt_inp.items()}
    with torch.inference_mode():
        Y_cat_text_all = l2_normalize_rows(
            extract_embedding_tensor(clip_model.get_text_features(**clip_txt_inp)).detach().float().cpu().numpy()
        )
    clip_cat_text_map = {c: Y_cat_text_all[i] for i, c in enumerate(audio_categories)}
    print(f"[AVE][CLIP] Model, processor & {len(audio_categories)} text prompts ready ({time.time() - t2:.1f}s); starting frame extraction...", flush=True)

    img_batch = 64
    n_clip_batches = (len(audio_ok_rows) + img_batch - 1) // img_batch
    final_aud_full: list[np.ndarray] = []
    final_aud_ev: list[np.ndarray] = []
    Y_img_mid_list: list[np.ndarray] = []
    Y_img_ev_list: list[np.ndarray] = []
    Y_img_mean5_list: list[np.ndarray] = []
    final_rows: list[dict[str, Any]] = []
    img_err = 0

    def encode_pil_batch(imgs: list[Image.Image]) -> np.ndarray:
        inp = clip_proc(images=imgs, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        if device == "cuda" and "pixel_values" in inp:
            inp["pixel_values"] = inp["pixel_values"].half()
        with torch.inference_mode():
            out = clip_model.get_image_features(**inp)
        return l2_normalize_rows(extract_embedding_tensor(out).detach().float().cpu().numpy())

    with ThreadPoolExecutor(max_workers=6) as pool:
        for b_idx, start in enumerate(tqdm(range(0, len(audio_ok_rows), img_batch), desc="CLIP Frames"), start=1):
            chunk = audio_ok_rows[start:start + img_batch]
            decoded = list(pool.map(decode_frames_cv2, chunk))
            evs_sub: list[Image.Image] = []
            evs_sub_pos: list[int] = []
            f5_flat: list[Image.Image] = []
            valid_local_idx: list[int] = []
            for i_loc, (r, dec) in enumerate(zip(chunk, decoded)):
                if dec is None:
                    img_err += 1
                else:
                    local_valid_pos = len(valid_local_idx)
                    if dec[1] is not None:
                        evs_sub.append(dec[1])
                        evs_sub_pos.append(local_valid_pos)
                    f5_flat.extend(dec[2])
                    valid_local_idx.append(start + i_loc)
                    final_rows.append(r)
            if not valid_local_idx:
                continue

            # f5_flat[2] is 0.5 * duration (mid_img), so reuse it without re-encoding
            emb_5 = encode_pil_batch(f5_flat).reshape(len(valid_local_idx), 5, -1)
            emb_mid = emb_5[:, 2, :].copy()
            emb_ev = emb_mid.copy()
            if evs_sub:
                emb_ev_sub = encode_pil_batch(evs_sub)
                for pos, local_valid_pos in enumerate(evs_sub_pos):
                    emb_ev[local_valid_pos] = emb_ev_sub[pos]
            emb_mean5 = l2_normalize_rows(emb_5.mean(axis=1))

            Y_img_mid_list.append(emb_mid)
            Y_img_ev_list.append(emb_ev)
            Y_img_mean5_list.append(emb_mean5)
            final_aud_full.append(X_audio_full[valid_local_idx])
            final_aud_ev.append(X_audio_event[valid_local_idx])
            if b_idx == 1 or b_idx % 10 == 0 or b_idx == n_clip_batches:
                print(f"[AVE][CLIP] batch {b_idx}/{n_clip_batches} ({time.time() - t2:.1f}s)", flush=True)

    # Encode 28 AVE category text prompts with CLIP (CLAP category text already encoded in Phase 1)
    meta_df = pd.DataFrame(final_rows)
    categories = sorted([c for c in meta_df["category"].unique() if c != "unknown"])
    cat_prompts = [f"a photo or sound of {c.lower()}" for c in categories]
    clip_tok = AutoTokenizer.from_pretrained(CLIP_MODEL_ID)
    clip_txt_inp = clip_tok(cat_prompts, return_tensors="pt", padding=True, truncation=True)
    clip_txt_inp = {k: v.to(device) for k, v in clip_txt_inp.items()}
    with torch.inference_mode():
        Y_cat_text = l2_normalize_rows(
            extract_embedding_tensor(clip_model.get_text_features(**clip_txt_inp)).detach().float().cpu().numpy()
        )
    X_cat_text = np.vstack([clap_cat_text_map[c] for c in categories]).astype(np.float32)

    del clip_model, clip_proc
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    Xa_full = np.vstack(final_aud_full).astype(np.float32)
    Xa_ev = np.vstack(final_aud_ev).astype(np.float32)
    Yi_mid = np.vstack(Y_img_mid_list).astype(np.float32)
    Yi_ev = np.vstack(Y_img_ev_list).astype(np.float32)
    Yi_m5 = np.vstack(Y_img_mean5_list).astype(np.float32)

    np.savez_compressed(
        out_dir / "ave_embeddings.npz",
        X_audio_full=Xa_full,
        X_audio_event=Xa_ev,
        Y_image_mid=Yi_mid,
        Y_image_event_mid=Yi_ev,
        Y_image_mean5=Yi_m5,
        categories=np.array(categories, dtype=str),
        X_cat_text=X_cat_text.astype(np.float32),
        Y_cat_text=Y_cat_text.astype(np.float32),
    )
    meta_df[["video_id", "category", "start_sec", "end_sec", "split"]].to_csv(out_dir / "ave_meta.csv", index=False)
    stats = {
        "n_valid_videos": int(len(meta_df)),
        "audio_errors": int(audio_err),
        "image_errors": int(img_err),
        "n_categories": int(len(categories)),
        "split_counts": meta_df["split"].value_counts().to_dict(),
        "runtime_sec": round(time.time() - t0, 2),
    }
    (out_dir / "ave_extract_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[AVE] Extraction complete:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
