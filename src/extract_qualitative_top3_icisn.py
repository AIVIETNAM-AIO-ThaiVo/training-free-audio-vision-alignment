from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Verified Rank-1 Top-3 A2I retrieval hits under Directional OP (PCA-192 + Mod. Zero + CSLS K=10)
AVE_CANDIDATES: list[dict[str, Any]] = [
    {"query_id": "5K3CYm2u2zA", "label": "Frying (food)", "top3_ids": ["5K3CYm2u2zA", "-x849pIf37k", "ARGOH26GlSA"], "scores": [0.158, 0.005, -0.004]},
    {"query_id": "0NV_lqGSV2s", "label": "Cat meowing", "top3_ids": ["0NV_lqGSV2s", "0kY6vhTc4yE", "-PK81pz3534"], "scores": [0.106, 0.021, 0.013]},
    {"query_id": "1X5JrJwNOZw", "label": "Horse galloping", "top3_ids": ["1X5JrJwNOZw", "-0TTFAArJ9k", "08ty9EupxAY"], "scores": [0.063, 0.053, 0.050]},
    {"query_id": "BJr6qF5aEKs", "label": "Helicopter", "top3_ids": ["BJr6qF5aEKs", "9ZsdRZcDAk4", "ALdPf99u3s4"], "scores": [-0.021, -0.028, -0.061]},
    {"query_id": "L1wGG8KdOIw", "label": "Dog barking", "top3_ids": ["L1wGG8KdOIw", "2uRe-e8RVEM", "DZlflb3NkZ8"], "scores": [-0.004, -0.027, -0.062]},
    {"query_id": "2vqn1vRl-No", "label": "Chainsaw", "top3_ids": ["2vqn1vRl-No", "08zhZZn29jc", "73mQmyZZsSw"], "scores": [0.014, -0.011, -0.021]},
]

FLICKR_CANDIDATES: list[dict[str, Any]] = [
    {"query_id": "3780291476", "label": "Ocean waves & waterfall", "top3_ids": ["3780291476", "5607310495", "5398489514"], "scores": [0.049, 0.041, 0.039]},
    {"query_id": "10007103323", "label": "Basketball court", "top3_ids": ["10007103323", "22200627480", "5507747626"], "scores": [0.065, 0.050, 0.044]},
    {"query_id": "11612589264", "label": "Lawn mower engine", "top3_ids": ["11612589264", "13202593643", "3496562982"], "scores": [0.112, 0.071, 0.064]},
    {"query_id": "12245290084", "label": "Rushing waterfall", "top3_ids": ["12245290084", "2842658363", "11354653593"], "scores": [0.039, 0.031, 0.029]},
]


def canonical_id(path: Path) -> str:
    name = path.name.lower()
    for suffix in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def extract_mid_frame(mp4_path: Path, start_sec: float = 0.0, end_sec: float = 10.0) -> Image.Image:
    cap = cv2.VideoCapture(str(mp4_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    mid_sec = 0.5 * (start_sec + end_sec)
    target_idx = int(round(mid_sec * fps))
    if n_frames > 0:
        target_idx = max(0, min(n_frames - 1, target_idx))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame = cap.read()
    if not ok and n_frames > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n_frames // 2)
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame from {mp4_path}")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def main() -> None:
    input_root = Path("/kaggle/input")
    out_dir = Path("outputs/qualitative_icisn")
    ave_out = out_dir / "ave"
    flk_out = out_dir / "flickr"
    ave_out.mkdir(parents=True, exist_ok=True)
    flk_out.mkdir(parents=True, exist_ok=True)

    # Parse AVE Annotations.txt for event window
    ann_map: dict[str, tuple[float, float]] = {}
    for ann_p in input_root.rglob("Annotations.txt"):
        for line in ann_p.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split("&")
            if len(parts) >= 5 and not line.lower().startswith("category&"):
                try:
                    ann_map[parts[1].strip()] = (float(parts[3]), float(parts[4]))
                except ValueError:
                    pass

    needed_ave = {vid for c in AVE_CANDIDATES for vid in c["top3_ids"]}
    needed_flk = {pid for c in FLICKR_CANDIDATES for pid in c["top3_ids"]}

    ave_saved: list[str] = []
    flk_saved: list[str] = []

    for p in input_root.rglob("*"):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf == ".mp4" and p.stem in needed_ave:
            vid = p.stem
            dst = ave_out / f"{vid}.jpg"
            if not dst.exists():
                s_sec, e_sec = ann_map.get(vid, (2.0, 8.0))
                im = extract_mid_frame(p, s_sec, e_sec)
                im = ImageOps.fit(im, (360, 240), Image.Resampling.LANCZOS)
                im.save(dst, quality=92)
                ave_saved.append(vid)
        elif suf in IMAGE_EXTS:
            cid = canonical_id(p)
            if cid in needed_flk:
                dst = flk_out / f"{cid}.jpg"
                if not dst.exists():
                    im = Image.open(p).convert("RGB")
                    im = ImageOps.fit(im, (360, 240), Image.Resampling.LANCZOS)
                    im.save(dst, quality=92)
                    flk_saved.append(cid)

    manifest = {
        "ave_candidates": AVE_CANDIDATES,
        "flickr_candidates": FLICKR_CANDIDATES,
        "ave_saved": sorted(ave_saved),
        "flickr_saved": sorted(flk_saved),
    }
    (out_dir / "manifest_icisn_top3.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Qualitative ICISN] Saved AVE={len(ave_saved)}/{len(needed_ave)}, Flickr={len(flk_saved)}/{len(needed_flk)}")


if __name__ == "__main__":
    main()
