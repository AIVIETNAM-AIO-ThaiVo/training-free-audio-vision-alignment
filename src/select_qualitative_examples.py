from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.procrustes_ablation import fit_orthogonal_procrustes, l2_normalize_rows

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "outputs" / "embeddings"
OUT_DIR = ROOT / "outputs" / "paper_metrics"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    a = np.load(EMB_DIR / "anchor_embeddings.npz")
    f = np.load(EMB_DIR / "flickr_embeddings.npz")
    X_text, Y_text = a["X_text"].astype(np.float32), a["Y_text"].astype(np.float32)
    X_audio, Y_image = f["X_audio"].astype(np.float32), f["Y_image"].astype(np.float32)

    am = pd.read_csv(EMB_DIR / "anchors_meta.csv")
    fm = pd.read_csv(EMB_DIR / "flickr_pairs_meta.csv")

    # Fit PCA-128 Orthogonal Procrustes (Modality Mean, zero-centered)
    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    mu_Xa = X_audio.mean(axis=0, keepdims=True)
    mu_Yi = Y_image.mean(axis=0, keepdims=True)

    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt
    Xa_c = X_audio - mu_Xa
    Yi_c = Y_image - mu_Yi

    _, _, Vxt = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, _, Vyt = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx = Vxt[:128].T.astype(np.float32)
    Vy = Vyt[:128].T.astype(np.float32)

    W_op = fit_orthogonal_procrustes(Xt_c @ Vx, Yt_c @ Vy)

    A_mapped = l2_normalize_rows(Xa_c @ Vx @ W_op)
    I_target = l2_normalize_rows(Yi_c @ Vy)

    # Full 5000 x 5000 cosine similarity matrix (A2I)
    sims = A_mapped @ I_target.T
    diag = np.diag(sims)
    ranks = np.sum(sims > diag[:, None], axis=1) + 1

    top1_idx = np.where(ranks == 1)[0]
    top3_idx = np.where(ranks <= 3)[0]
    print(f"Total Rank-1 A2I hits: {len(top1_idx)} | Total Rank<=3 A2I hits: {len(top3_idx)}")

    # Zero-shot label each Top-3 hit using BOTH CLAP Audio->Text and CLIP Image->Text
    Xt_n = l2_normalize_rows(X_text)
    Yt_n = l2_normalize_rows(Y_text)
    Xa_n = l2_normalize_rows(X_audio)
    Yi_n = l2_normalize_rows(Y_image)

    rows = []
    for idx in top3_idx:
        sim_at = Xa_n[idx] @ Xt_n.T
        sim_it = Yi_n[idx] @ Yt_n.T
        best_a = int(np.argmax(sim_at))
        best_i = int(np.argmax(sim_it))
        # Joint audio+image text match
        joint = sim_at + sim_it
        best_j = int(np.argmax(joint))

        top5_img_idx = np.argsort(-sims[idx])[:5]
        top5_pids = [str(fm.iloc[j]["pair_id"]) for j in top5_img_idx]
        top5_scores = [round(float(sims[idx, j]), 4) for j in top5_img_idx]
        top5_labels = [str(am.iloc[int(np.argmax(Yi_n[j] @ Yt_n.T))]["text_en"]) for j in top5_img_idx]

        rows.append({
            "idx": int(idx),
            "pair_id": str(fm.iloc[idx]["pair_id"]),
            "rank": int(ranks[idx]),
            "diag_cos": round(float(diag[idx]), 4),
            "margin_top1_top2": round(float(top5_scores[0] - top5_scores[1]), 4),
            "family_joint": str(am.iloc[best_j]["semantic_family"]),
            "label_joint": str(am.iloc[best_j]["text_en"]),
            "label_audio": str(am.iloc[best_a]["text_en"]),
            "label_image": str(am.iloc[best_i]["text_en"]),
            "top5_idx": [int(j) for j in top5_img_idx],
            "top5_pair_ids": top5_pids,
            "top5_scores": top5_scores,
            "top5_img_labels": top5_labels,
        })

    df = pd.DataFrame(rows).sort_values(["rank", "diag_cos"], ascending=[True, False])
    df.to_csv(OUT_DIR / "qualitative_candidates_top3.csv", index=False)

    print("\n=== TOP CANDIDATES BY SEMANTIC FAMILY (Rank <= 2) ===")
    for fam, grp in df[df["rank"] <= 2].groupby("family_joint"):
        print(f"\n--- {fam} ({len(grp)} hits) ---")
        for _, r in grp.head(3).iterrows():
            print(
                f"  idx={r['idx']:4d} pid={r['pair_id']} rank={r['rank']} cos={r['diag_cos']:.3f} "
                f"| J: {r['label_joint']} | A: {r['label_audio']} | I: {r['label_image']}"
            )


if __name__ == "__main__":
    main()
