"""Reproduce Table 1 (Main Results) and Table 2 (Ablation) for ZeroBridge.

Uses cached embeddings from LAION-CLAP (clap-htsat-unfused) and CLIP ViT-B/32
on the 48-family anchor corpus (N = 2,400), Flickr-SoundNet (5,000 pairs),
and AVE (4,097 clips). Plain cosine scoring, k = 128.

Usage:
    python scripts/reproduce_tables.py \
        --anchors-npz outputs/experiments/exp06_family_saturation/exp06_family_saturation_embeddings.npz \
        --flickr-npz outputs/embeddings/flickr_embeddings.npz \
        --ave-npz outputs/embeddings/ave_embeddings.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zerobridge.bridge import fit_full_op, fit_pca_op, fit_reg_cca, fit_xcov, l2_normalize
from zerobridge.metrics import eval_retrieval


def _eval_bridge(
    model: dict,
    benchmarks: dict[str, tuple[np.ndarray, np.ndarray]],
    center: bool,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for bname, (a_raw, v_raw) in benchmarks.items():
        a = a_raw - a_raw.mean(axis=0, keepdims=True) if center else a_raw
        v = v_raw - v_raw.mean(axis=0, keepdims=True) if center else v_raw
        sim = l2_normalize(a @ model["W_x"]) @ l2_normalize(v @ model["W_y"]).T
        m = eval_retrieval(sim)
        tag = "flickr" if bname == "Flickr-5k" else "ave"
        for key in ("r1_a2i", "r5_a2i", "map_a2i", "r1_i2a", "r5_i2a", "map_i2a"):
            out[f"{tag}_{key}"] = round(m[key], 2)
    out["avg_map"] = round(
        0.25 * (out["flickr_map_a2i"] + out["flickr_map_i2a"] + out["ave_map_a2i"] + out["ave_map_i2a"]),
        2,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce ZeroBridge Table 1 and Table 2.")
    parser.add_argument(
        "--anchors-npz",
        type=Path,
        default=ROOT / "outputs/experiments/exp06_family_saturation/exp06_family_saturation_embeddings.npz",
    )
    parser.add_argument("--flickr-npz", type=Path, default=ROOT / "outputs/embeddings/flickr_embeddings.npz")
    parser.add_argument("--ave-npz", type=Path, default=ROOT / "outputs/embeddings/ave_embeddings.npz")
    parser.add_argument("--k", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    anc = np.load(args.anchors_npz)
    X, Y = anc["X_clap"].astype(np.float32), anc["Y_clip"].astype(np.float32)
    Xc, Yc = X - X.mean(axis=0, keepdims=True), Y - Y.mean(axis=0, keepdims=True)

    fl, av = np.load(args.flickr_npz), np.load(args.ave_npz)
    benchmarks = {
        "Flickr-5k": (fl["X_audio"].astype(np.float32), fl["Y_image"].astype(np.float32)),
        "AVE": (av["X_audio_full"].astype(np.float32), av["Y_image_mean5"].astype(np.float32)),
    }

    table1_specs = [
        ("Naive OP (uncentered)", False, fit_full_op(X, Y)),
        ("Full-OP (centered)", True, fit_full_op(Xc, Yc)),
        ("PCA-128 OP", True, fit_pca_op(Xc, Yc, k=args.k)),
        ("Reg-CCA-128", True, fit_reg_cca(Xc, Yc, k=args.k)),
        ("ZeroBridge (centering + xcov-128)", True, fit_xcov(Xc, Yc, k=args.k)),
    ]
    t1_rows = [{"Method": name, **_eval_bridge(model, benchmarks, cen)} for name, cen, model in table1_specs]
    t1_df = pd.DataFrame(t1_rows)

    table2_specs = [
        ("Naive OP", False, fit_full_op(X, Y)),
        ("Centering only", True, fit_full_op(Xc, Yc)),
        ("xcov-128 only", False, fit_xcov(X, Y, k=args.k)),
        ("ZeroBridge (centering + xcov-128)", True, fit_xcov(Xc, Yc, k=args.k)),
    ]
    t2_rows = [{"Configuration": name, **_eval_bridge(model, benchmarks, cen)} for name, cen, model in table2_specs]
    t2_df = pd.DataFrame(t2_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t1_df.to_csv(args.out_dir / "table1_main_results.csv", index=False)
    t2_df.to_csv(args.out_dir / "table2_ablation.csv", index=False)

    pd.set_option("display.width", 180)
    pd.set_option("display.max_columns", 20)
    print("=== Table 1: Main Results (Training-Free, Plain Cosine, %) ===")
    print(t1_df.to_string(index=False))
    print("\n=== Table 2: Component Ablation (%) ===")
    print(t2_df.to_string(index=False))


if __name__ == "__main__":
    main()
