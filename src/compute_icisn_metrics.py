from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.procrustes_ablation import fit_orthogonal_procrustes, l2_normalize_rows
from src.umap_modality_gap import compute_cone_stats

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "outputs" / "embeddings"
OUT_DIR = ROOT / "outputs" / "paper_metrics" / "icisn2027"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_ranks_and_ap(
    audio_mapped: np.ndarray,
    image_target: np.ndarray,
    use_csls: bool = True,
    k_csls: int = 10,
    audio_cal_mapped: np.ndarray | None = None,
    image_cal_target: np.ndarray | None = None,
) -> dict[str, Any]:
    A = l2_normalize_rows(audio_mapped)
    I = l2_normalize_rows(image_target)
    S = A @ I.T
    n = len(A)

    if use_csls:
        if image_cal_target is not None:
            I_ref = l2_normalize_rows(image_cal_target)
            S_a_ref = A @ I_ref.T
            ki = min(k_csls, len(I_ref))
            r_I = np.mean(np.partition(S_a_ref, -ki, axis=1)[:, -ki:], axis=1)
        else:
            ki = min(k_csls, n)
            r_I = np.mean(np.partition(S, -ki, axis=1)[:, -ki:], axis=1)

        if audio_cal_mapped is not None:
            A_ref = l2_normalize_rows(audio_cal_mapped)
            S_i_ref = I @ A_ref.T
            ka = min(k_csls, len(A_ref))
            r_A = np.mean(np.partition(S_i_ref, -ka, axis=1)[:, -ka:], axis=1)
        else:
            ka = min(k_csls, n)
            r_A = np.mean(np.partition(S.T, -ka, axis=1)[:, -ka:], axis=1)
        M = 2.0 * S - r_I[:, None] - r_A[None, :]
    else:
        M = S

    diag = np.diag(M)
    ranks_a2i = np.sum(M > diag[:, None], axis=1) + 1
    ranks_i2a = np.sum(M.T > diag[:, None], axis=1) + 1
    ap_a2i = 1.0 / ranks_a2i.astype(np.float64)
    ap_i2a = 1.0 / ranks_i2a.astype(np.float64)

    kk = min(10, n)
    top_a2i = np.argpartition(M, -kk, axis=1)[:, -kk:]
    cnt_a2i = np.bincount(top_a2i.ravel(), minlength=n).astype(np.float64)
    skew_a2i = float(np.mean(((cnt_a2i - cnt_a2i.mean()) / (cnt_a2i.std() + 1e-12)) ** 3))
    maxhub_a2i = int(cnt_a2i.max())

    top_i2a = np.argpartition(M.T, -kk, axis=1)[:, -kk:]
    cnt_i2a = np.bincount(top_i2a.ravel(), minlength=n).astype(np.float64)
    skew_i2a = float(np.mean(((cnt_i2a - cnt_i2a.mean()) / (cnt_i2a.std() + 1e-12)) ** 3))
    maxhub_i2a = int(cnt_i2a.max())

    return {
        "a2i_r1": float(np.mean(ranks_a2i <= 1)) * 100.0,
        "a2i_r5": float(np.mean(ranks_a2i <= 5)) * 100.0,
        "a2i_map": float(np.mean(ap_a2i)) * 100.0,
        "i2a_r1": float(np.mean(ranks_i2a <= 1)) * 100.0,
        "i2a_r5": float(np.mean(ranks_i2a <= 5)) * 100.0,
        "i2a_map": float(np.mean(ap_i2a)) * 100.0,
        "hub_skew_a2i": skew_a2i,
        "max_hub_a2i": maxhub_a2i,
        "hub_skew_i2a": skew_i2a,
        "max_hub_i2a": maxhub_i2a,
        "ap_a2i": ap_a2i,
        "ap_i2a": ap_i2a,
    }


def paired_signflip_pvalue(ap_base: np.ndarray, ap_var: np.ndarray, n_perm: int = 10000, seed: int = 42) -> float:
    diff = ap_base - ap_var
    obs = abs(float(np.mean(diff)))
    if obs < 1e-15:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    perm_means = np.abs(np.mean(signs * diff[None, :], axis=1))
    return float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))


def wilcoxon_pvalue(ap_base: np.ndarray, ap_var: np.ndarray) -> float:
    diff = ap_base - ap_var
    if np.allclose(diff, 0.0):
        return 1.0
    _, p = wilcoxon(diff, alternative="two-sided")
    return float(p)


def get_cpu_info() -> dict[str, Any]:
    cpu_name = platform.processor()
    ram_gb: float | None = None
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
            timeout=10,
        ).strip()
        if out:
            cpu_name = out
    except Exception:
        pass
    try:
        mem_out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
            text=True,
            timeout=10,
        ).strip()
        if mem_out:
            ram_gb = round(int(mem_out) / (1024 ** 3), 2)
    except Exception:
        pass
    return {"cpu_name": cpu_name, "ram_gb": ram_gb, "python": platform.python_version(), "platform": platform.platform()}


def main() -> None:
    print("[ICISN Metrics] Loading cached embeddings...")
    anc = np.load(EMB_DIR / "anchor_embeddings.npz")
    flk = np.load(EMB_DIR / "flickr_embeddings.npz")
    ave = np.load(EMB_DIR / "ave_embeddings.npz")
    ave_meta = pd.read_csv(EMB_DIR / "ave_meta.csv")

    Xt = anc["X_text"]
    Yt = anc["Y_text"]
    Xa_flk = flk["X_audio"]
    Yi_flk = flk["Y_image"]
    Xa_ave = ave["X_audio_full"]
    Yi_ave = ave["Y_image_mean5"]

    mu_Xt = Xt.mean(axis=0, keepdims=True)
    mu_Yt = Yt.mean(axis=0, keepdims=True)
    Xt_c = Xt - mu_Xt
    Yt_c = Yt - mu_Yt

    _, s_xt, Vxt_c = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, s_yt, Vyt_c = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx_c = Vxt_c.T.astype(np.float32)
    Vy_c = Vyt_c.T.astype(np.float32)

    _, _, Vxt_u = np.linalg.svd(Xt.astype(np.float64), full_matrices=False)
    _, _, Vyt_u = np.linalg.svd(Yt.astype(np.float64), full_matrices=False)
    Vx_u = Vxt_u.T.astype(np.float32)
    Vy_u = Vyt_u.T.astype(np.float32)

    W_unc_512 = fit_orthogonal_procrustes(Xt, Yt)
    W_cen_512 = fit_orthogonal_procrustes(Xt_c, Yt_c)

    ks_all = [16, 32, 64, 96, 128, 192, 256, 384, 512]
    op_maps_c: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    op_maps_u: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in ks_all:
        if k == 512:
            op_maps_c[512] = (np.eye(512, dtype=np.float32), np.eye(512, dtype=np.float32), W_cen_512)
            op_maps_u[512] = (np.eye(512, dtype=np.float32), np.eye(512, dtype=np.float32), W_unc_512)
        else:
            vx, vy = Vx_c[:, :k], Vy_c[:, :k]
            op_maps_c[k] = (vx, vy, fit_orthogonal_procrustes(Xt_c @ vx, Yt_c @ vy))
            vxu, vyu = Vx_u[:, :k], Vy_u[:, :k]
            op_maps_u[k] = (vxu, vyu, fit_orthogonal_procrustes(Xt @ vxu, Yt @ vyu))

    # 0. CPU Runtime & Hardware Benchmark
    fit_192_times, fit_512_times, inf_csls_times = [], [], []
    for _ in range(10):
        t0 = time.perf_counter()
        mu_x = Xt.mean(axis=0, keepdims=True)
        mu_y = Yt.mean(axis=0, keepdims=True)
        xc, yc = Xt - mu_x, Yt - mu_y
        _, _, vt_x = np.linalg.svd(xc.astype(np.float64), full_matrices=False)
        _, _, vt_y = np.linalg.svd(yc.astype(np.float64), full_matrices=False)
        vx192, vy192 = vt_x[:192].T.astype(np.float32), vt_y[:192].T.astype(np.float32)
        _ = fit_orthogonal_procrustes(xc @ vx192, yc @ vy192)
        fit_192_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        mu_x = Xt.mean(axis=0, keepdims=True)
        mu_y = Yt.mean(axis=0, keepdims=True)
        _ = fit_orthogonal_procrustes(Xt - mu_x, Yt - mu_y)
        fit_512_times.append((time.perf_counter() - t1) * 1000.0)

        t2 = time.perf_counter()
        xa_c = Xa_flk - Xa_flk.mean(axis=0, keepdims=True)
        yi_c = Yi_flk - Yi_flk.mean(axis=0, keepdims=True)
        a_m = l2_normalize_rows(xa_c @ op_maps_c[192][0] @ op_maps_c[192][2])
        i_m = l2_normalize_rows(yi_c @ op_maps_c[192][1])
        s_m = a_m @ i_m.T
        ri = np.mean(np.partition(s_m, -10, axis=1)[:, -10:], axis=1)
        ra = np.mean(np.partition(s_m.T, -10, axis=1)[:, -10:], axis=1)
        _ = 2.0 * s_m - ri[:, None] - ra[None, :]
        inf_csls_times.append((time.perf_counter() - t2) * 1000.0)

    hw_info = get_cpu_info()
    hw_info.update({
        "fit_pca192_op_ms_mean": float(np.mean(fit_192_times)),
        "fit_pca192_op_ms_std": float(np.std(fit_192_times)),
        "fit_512d_op_ms_mean": float(np.mean(fit_512_times)),
        "fit_512d_op_ms_std": float(np.std(fit_512_times)),
        "infer_5k_csls_ms_mean": float(np.mean(inf_csls_times)),
        "infer_5k_csls_ms_std": float(np.std(inf_csls_times)),
        "kaggle_flickr_anchor_gpu": "NVIDIA Tesla T4 (16 GB VRAM)",
        "kaggle_ave_gpu": "CPU / NVIDIA Tesla P100",
    })
    (OUT_DIR / "runtime_hardware_stats.json").write_text(json.dumps(hw_info, indent=2), encoding="utf-8")

    def eval_config(
        Xa: np.ndarray,
        Yi: np.ndarray,
        k_a2i: int,
        k_i2a: int,
        centering: str,
        use_csls: bool,
        k_csls: int = 10,
    ) -> dict[str, Any]:
        mu_xa = Xa.mean(axis=0, keepdims=True)
        mu_yi = Yi.mean(axis=0, keepdims=True)

        def map_pair(k: int) -> tuple[np.ndarray, np.ndarray]:
            if centering == "uncentered":
                vx, vy, w = op_maps_u[k]
                return Xa @ vx @ w, Yi @ vy
            elif centering == "anchor_mean":
                vx, vy, w = op_maps_c[k]
                if k == 512:
                    return (Xa - mu_Xt) @ w + mu_Yt, Yi
                return (Xa - mu_Xt) @ vx @ w + (mu_Yt @ vy), Yi @ vy
            elif centering == "modality_readd":
                vx, vy, w = op_maps_c[k]
                if k == 512:
                    return (Xa - mu_xa) @ w + mu_yi, Yi
                return (Xa - mu_xa) @ vx @ w + (mu_yi @ vy), Yi @ vy
            elif centering == "modality_zero":
                vx, vy, w = op_maps_c[k]
                if k == 512:
                    return (Xa - mu_xa) @ w, (Yi - mu_yi)
                return (Xa - mu_xa) @ vx @ w, (Yi - mu_yi) @ vy
            else:
                raise ValueError(centering)

        am_a2i, it_a2i = map_pair(k_a2i)
        r_a2i = compute_ranks_and_ap(am_a2i, it_a2i, use_csls=use_csls, k_csls=k_csls)
        if k_i2a == k_a2i:
            r_i2a = r_a2i
        else:
            am_i2a, it_i2a = map_pair(k_i2a)
            r_i2a = compute_ranks_and_ap(am_i2a, it_i2a, use_csls=use_csls, k_csls=k_csls)

        return {
            "a2i_r1": r_a2i["a2i_r1"],
            "a2i_r5": r_a2i["a2i_r5"],
            "a2i_map": r_a2i["a2i_map"],
            "i2a_r1": r_i2a["i2a_r1"],
            "i2a_r5": r_i2a["i2a_r5"],
            "i2a_map": r_i2a["i2a_map"],
            "hub_skew_a2i": r_a2i["hub_skew_a2i"],
            "max_hub_a2i": r_a2i["max_hub_a2i"],
            "hub_skew_i2a": r_i2a["hub_skew_i2a"],
            "max_hub_i2a": r_i2a["max_hub_i2a"],
            "ap_a2i": r_a2i["ap_a2i"],
            "ap_i2a": r_i2a["ap_i2a"],
        }

    # 1. Main Results & SOTA Comparison Table (verified C-MCR Table 1, wang2023connecting)
    sota_rows: list[dict[str, Any]] = [
        {"method": "Random Baseline", "params": "0", "train_data": "None", "copied": True,
         "flk_a2i_r1": 0.02, "flk_a2i_r5": 0.06, "flk_a2i_map": 0.17, "flk_i2a_r1": 0.02, "flk_i2a_r5": 0.06, "flk_i2a_map": 0.17,
         "ave_a2i_r1": 0.02, "ave_a2i_r5": 0.12, "ave_a2i_map": 0.25, "ave_i2a_r1": 0.02, "ave_i2a_r5": 0.12, "ave_i2a_map": 0.25},
        {"method": "Wav2CLIP", "params": "11.7M", "train_data": "Paired A-V (200k VGGSound)", "copied": True,
         "flk_a2i_r1": 0.58, "flk_a2i_r5": 3.16, "flk_a2i_map": 2.52, "flk_i2a_r1": 1.12, "flk_i2a_r5": 4.34, "flk_i2a_map": 3.47,
         "ave_a2i_r1": 0.76, "ave_a2i_r5": 3.08, "ave_a2i_map": 2.80, "ave_i2a_r1": 1.14, "ave_i2a_r5": 4.42, "ave_i2a_map": 4.01},
        {"method": "AudioCLIP", "params": "134.1M", "train_data": "Paired A-V-T (1.8M AudioSet)", "copied": True,
         "flk_a2i_r1": 1.00, "flk_a2i_r5": 4.02, "flk_a2i_map": 3.10, "flk_i2a_r1": 1.58, "flk_i2a_r5": 5.92, "flk_i2a_map": 4.43,
         "ave_a2i_r1": 0.22, "ave_a2i_r5": 0.85, "ave_a2i_map": 0.98, "ave_i2a_r1": 1.00, "ave_i2a_r5": 2.83, "ave_i2a_map": 2.50},
        {"method": "C-MCR", "params": "2.1M", "train_data": "Text-bridged MLP (2.33M txt)", "copied": True,
         "flk_a2i_r1": 1.38, "flk_a2i_r5": 5.40, "flk_a2i_map": 4.57, "flk_i2a_r1": 1.58, "flk_i2a_r5": 5.98, "flk_i2a_map": 4.92,
         "ave_a2i_r1": 1.25, "ave_a2i_r5": 4.54, "ave_a2i_map": 4.11, "ave_i2a_r1": 1.25, "ave_i2a_r5": 4.44, "ave_i2a_map": 4.13},
    ]

    repro_specs = [
        ("Naive OP (Uncentered, 512-d, Cosine)", 512, 512, "uncentered", False),
        ("OP (Mod. Zero, 512-d, Cosine)", 512, 512, "modality_zero", False),
        ("OP (Mod. Zero, PCA-192, Cosine)", 192, 192, "modality_zero", False),
        ("OP (Mod. Zero, PCA-128, CSLS)", 128, 128, "modality_zero", True),
        ("OP (Mod. Zero, PCA-192, CSLS)", 192, 192, "modality_zero", True),
        ("OP (Mod. Zero, 512-d, CSLS)", 512, 512, "modality_zero", True),
        ("Ours (Directional OP + Mod. Zero + CSLS)", 192, 512, "modality_zero", True),
    ]

    for label, ka, ki, cen, csls in repro_specs:
        rf = eval_config(Xa_flk, Yi_flk, ka, ki, cen, csls)
        ra = eval_config(Xa_ave, Yi_ave, ka, ki, cen, csls)
        sota_rows.append({
            "method": label,
            "params": "0 (closed-form)",
            "train_data": "10.2k Text Phrases",
            "copied": False,
            "flk_a2i_r1": round(rf["a2i_r1"], 2),
            "flk_a2i_r5": round(rf["a2i_r5"], 2),
            "flk_a2i_map": round(rf["a2i_map"], 2),
            "flk_i2a_r1": round(rf["i2a_r1"], 2),
            "flk_i2a_r5": round(rf["i2a_r5"], 2),
            "flk_i2a_map": round(rf["i2a_map"], 2),
            "ave_a2i_r1": round(ra["a2i_r1"], 2),
            "ave_a2i_r5": round(ra["a2i_r5"], 2),
            "ave_a2i_map": round(ra["a2i_map"], 2),
            "ave_i2a_r1": round(ra["i2a_r1"], 2),
            "ave_i2a_r5": round(ra["i2a_r5"], 2),
            "ave_i2a_map": round(ra["i2a_map"], 2),
        })
    try:
        pd.DataFrame(sota_rows).to_csv(OUT_DIR / "main_results_sota.csv", index=False)
    except PermissionError:
        alt_path = OUT_DIR / "main_results_sota_verified.csv"
        pd.DataFrame(sota_rows).to_csv(alt_path, index=False)
        print(f"[WARN] main_results_sota.csv is locked (open in Excel); wrote verified copy to {alt_path}")

    # 1B. AVE Extraction Variants (full+mean5, full+mid, event+event_mid)
    ave_var_rows: list[dict[str, Any]] = []
    ave_variants = [
        ("full+mean5", ave["X_audio_full"], ave["Y_image_mean5"]),
        ("full+mid", ave["X_audio_full"], ave["Y_image_mid"]),
        ("event+event_mid", ave["X_audio_event"], ave["Y_image_event_mid"]),
    ]
    for var_name, xa_v, yi_v in ave_variants:
        for label, ka, ki, cen, csls in repro_specs:
            rv = eval_config(xa_v, yi_v, ka, ki, cen, csls)
            ave_var_rows.append({
                "variant": var_name,
                "method": label,
                "k_a2i": ka,
                "k_i2a": ki,
                "centering": cen,
                "csls": csls,
                "a2i_r1": round(rv["a2i_r1"], 2),
                "a2i_r5": round(rv["a2i_r5"], 2),
                "a2i_map": round(rv["a2i_map"], 2),
                "i2a_r1": round(rv["i2a_r1"], 2),
                "i2a_r5": round(rv["i2a_r5"], 2),
                "i2a_map": round(rv["i2a_map"], 2),
            })
    pd.DataFrame(ave_var_rows).to_csv(OUT_DIR / "ave_variants_csls.csv", index=False)

    # 2. Strict One-Factor-at-a-Time Ablation Table with Paired Permutation & Wilcoxon p-values
    full_flk = eval_config(Xa_flk, Yi_flk, 192, 512, "modality_zero", True)
    full_ave = eval_config(Xa_ave, Yi_ave, 192, 512, "modality_zero", True)

    ablation_specs = [
        ("Full Model (Mod. Zero + Dir. PCA-192/512 + CSLS)", 192, 512, "modality_zero", True, "reference"),
        ("w/o Modality-Mean Centering (Uncentered)", 192, 512, "uncentered", True, "one_factor_centering"),
        ("w/o Modality-Mean Centering (Anchor-Mean)", 192, 512, "anchor_mean", True, "one_factor_centering"),
        ("w/o Zero-Mean Origin (Re-add Target Centroid)", 192, 512, "modality_readd", True, "one_factor_centering"),
        ("w/o Subspace Truncation on A2I (Fixed 512-d)", 512, 512, "modality_zero", True, "one_factor_subspace"),
        ("w/o Full-Rank Tail on I2A (Fixed PCA-192)", 192, 192, "modality_zero", True, "one_factor_subspace"),
        ("Fixed PCA-128 Both Directions", 128, 128, "modality_zero", True, "one_factor_subspace"),
        ("w/o CSLS (Standard Cosine Similarity)", 192, 512, "modality_zero", False, "one_factor_similarity"),
        ("Naive OP Baseline (Uncentered + 512-d + Cosine)", 512, 512, "uncentered", False, "all_disabled"),
    ]

    abl_rows: list[dict[str, Any]] = []
    for name, ka, ki, cen, csls, group in ablation_specs:
        for ds_name, Xa, Yi, ref in [("Flickr-5000", Xa_flk, Yi_flk, full_flk), ("AVE-4097", Xa_ave, Yi_ave, full_ave)]:
            cur = eval_config(Xa, Yi, ka, ki, cen, csls)
            p_perm_a2i = paired_signflip_pvalue(ref["ap_a2i"], cur["ap_a2i"])
            p_perm_i2a = paired_signflip_pvalue(ref["ap_i2a"], cur["ap_i2a"])
            p_wil_a2i = wilcoxon_pvalue(ref["ap_a2i"], cur["ap_a2i"])
            p_wil_i2a = wilcoxon_pvalue(ref["ap_i2a"], cur["ap_i2a"])
            abl_rows.append({
                "dataset": ds_name,
                "variant": name,
                "group": group,
                "k_a2i": ka,
                "k_i2a": ki,
                "centering": cen,
                "csls": csls,
                "a2i_r1": round(cur["a2i_r1"], 2),
                "d_a2i_r1_pp": round(cur["a2i_r1"] - ref["a2i_r1"], 2),
                "a2i_r5": round(cur["a2i_r5"], 2),
                "d_a2i_r5_pp": round(cur["a2i_r5"] - ref["a2i_r5"], 2),
                "a2i_map": round(cur["a2i_map"], 2),
                "d_a2i_map_pp": round(cur["a2i_map"] - ref["a2i_map"], 2),
                "p_perm_a2i": p_perm_a2i,
                "p_wilcoxon_a2i": p_wil_a2i,
                "i2a_r1": round(cur["i2a_r1"], 2),
                "d_i2a_r1_pp": round(cur["i2a_r1"] - ref["i2a_r1"], 2),
                "i2a_r5": round(cur["i2a_r5"], 2),
                "d_i2a_r5_pp": round(cur["i2a_r5"] - ref["i2a_r5"], 2),
                "i2a_map": round(cur["i2a_map"], 2),
                "d_i2a_map_pp": round(cur["i2a_map"] - ref["i2a_map"], 2),
                "p_perm_i2a": p_perm_i2a,
                "p_wilcoxon_i2a": p_wil_i2a,
                "hub_skew_a2i": round(cur["hub_skew_a2i"], 2),
                "hub_skew_i2a": round(cur["hub_skew_i2a"], 2),
            })
    pd.DataFrame(abl_rows).to_csv(OUT_DIR / "ablation_one_factor.csv", index=False)

    # 3. H1: Modality Gap Stats & Strict Inductive Calibration Split
    rng_cone = np.random.default_rng(42)

    def gap_stats(A: np.ndarray, B: np.ndarray) -> dict[str, float]:
        An = l2_normalize_rows(A)
        Bn = l2_normalize_rows(B)
        mu_a = An.mean(axis=0)
        mu_b = Bn.mean(axis=0)
        l2_d = float(np.linalg.norm(mu_a - mu_b))
        sp_a = float(np.mean(np.linalg.norm(An - mu_a, axis=1)))
        sp_b = float(np.mean(np.linalg.norm(Bn - mu_b, axis=1)))
        return {
            "centroid_l2": l2_d,
            "gap_to_radius": l2_d / (0.5 * (sp_a + sp_b) + 1e-12),
        }

    cone_summary = {
        "clap_text_anchors": compute_cone_stats(Xt, rng_cone),
        "clap_audio_flickr": compute_cone_stats(Xa_flk, rng_cone),
        "clap_audio_ave": compute_cone_stats(Xa_ave, rng_cone),
        "clip_text_anchors": compute_cone_stats(Yt, rng_cone),
        "clip_image_flickr": compute_cone_stats(Yi_flk, rng_cone),
        "clip_image_ave": compute_cone_stats(Yi_ave, rng_cone),
        "flickr_uncentered_512_gap": gap_stats(Xa_flk @ W_unc_512, Yi_flk),
        "flickr_anchor_512_gap": gap_stats((Xa_flk - mu_Xt) @ W_cen_512 + mu_Yt, Yi_flk),
        "flickr_modzero_512_gap": gap_stats((Xa_flk - Xa_flk.mean(0, keepdims=True)) @ W_cen_512, Yi_flk - Yi_flk.mean(0, keepdims=True)),
        "ave_uncentered_512_gap": gap_stats(Xa_ave @ W_unc_512, Yi_ave),
        "ave_modzero_512_gap": gap_stats((Xa_ave - Xa_ave.mean(0, keepdims=True)) @ W_cen_512, Yi_ave - Yi_ave.mean(0, keepdims=True)),
    }
    (OUT_DIR / "h1_cone_and_pr_stats.json").write_text(json.dumps(cone_summary, indent=2), encoding="utf-8")

    seeds = [42, 123, 2026, 7, 99]
    cal_sizes = [25, 50, 100, 250, 500, 1000]
    cal_rows: list[dict[str, Any]] = []
    vx192, vy192, w192 = op_maps_c[192]

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(Xa_flk))
        cal_pool = perm[:1000]
        test_idx = perm[1000:]
        Xa_te, Yi_te = Xa_flk[test_idx], Yi_flk[test_idx]

        mu_xa_or = Xa_te.mean(axis=0, keepdims=True)
        mu_yi_or = Yi_te.mean(axis=0, keepdims=True)
        or_a2i = compute_ranks_and_ap((Xa_te - mu_xa_or) @ vx192 @ w192, (Yi_te - mu_yi_or) @ vy192, use_csls=True)
        or_i2a = compute_ranks_and_ap((Xa_te - mu_xa_or) @ W_cen_512, Yi_te - mu_yi_or, use_csls=True)
        cal_rows.append({
            "dataset": "Flickr-4000-Test",
            "regime": "Transductive_Oracle",
            "n_cal": 4000,
            "seed": seed,
            "a2i_r1": or_a2i["a2i_r1"], "a2i_r5": or_a2i["a2i_r5"], "a2i_map": or_a2i["a2i_map"],
            "i2a_r1": or_i2a["i2a_r1"], "i2a_r5": or_i2a["i2a_r5"], "i2a_map": or_i2a["i2a_map"],
        })

        un_a2i = compute_ranks_and_ap(Xa_te @ op_maps_u[192][0] @ op_maps_u[192][2], Yi_te @ op_maps_u[192][1], use_csls=True)
        un_i2a = compute_ranks_and_ap(Xa_te @ W_unc_512, Yi_te, use_csls=True)
        cal_rows.append({
            "dataset": "Flickr-4000-Test",
            "regime": "Uncentered_CSLS",
            "n_cal": 0,
            "seed": seed,
            "a2i_r1": un_a2i["a2i_r1"], "a2i_r5": un_a2i["a2i_r5"], "a2i_map": un_a2i["a2i_map"],
            "i2a_r1": un_i2a["i2a_r1"], "i2a_r5": un_i2a["i2a_r5"], "i2a_map": un_i2a["i2a_map"],
        })

        for n_cal in cal_sizes:
            sub = cal_pool[:n_cal]
            Xa_cal, Yi_cal = Xa_flk[sub], Yi_flk[sub]
            mu_xa_c = Xa_cal.mean(axis=0, keepdims=True)
            mu_yi_c = Yi_cal.mean(axis=0, keepdims=True)

            in_a2i = compute_ranks_and_ap(
                (Xa_te - mu_xa_c) @ vx192 @ w192,
                (Yi_te - mu_yi_c) @ vy192,
                use_csls=True,
                audio_cal_mapped=(Xa_cal - mu_xa_c) @ vx192 @ w192,
                image_cal_target=None,
            )
            in_i2a = compute_ranks_and_ap(
                (Xa_te - mu_xa_c) @ W_cen_512,
                Yi_te - mu_yi_c,
                use_csls=True,
                audio_cal_mapped=None,
                image_cal_target=Yi_cal - mu_yi_c,
            )
            cal_rows.append({
                "dataset": "Flickr-4000-Test",
                "regime": "Inductive_Cal",
                "n_cal": n_cal,
                "seed": seed,
                "a2i_r1": in_a2i["a2i_r1"], "a2i_r5": in_a2i["a2i_r5"], "a2i_map": in_a2i["a2i_map"],
                "i2a_r1": in_i2a["i2a_r1"], "i2a_r5": in_i2a["i2a_r5"], "i2a_map": in_i2a["i2a_map"],
            })

    tr_mask = ave_meta["split"].to_numpy() == "train"
    te_mask = ave_meta["split"].to_numpy() == "test"
    Xa_ave_tr, Yi_ave_tr = Xa_ave[tr_mask], Yi_ave[tr_mask]
    Xa_ave_te, Yi_ave_te = Xa_ave[te_mask], Yi_ave[te_mask]
    mu_xa_atr, mu_yi_atr = Xa_ave_tr.mean(0, keepdims=True), Yi_ave_tr.mean(0, keepdims=True)
    mu_xa_ate, mu_yi_ate = Xa_ave_te.mean(0, keepdims=True), Yi_ave_te.mean(0, keepdims=True)

    ave_ind_a2i = compute_ranks_and_ap(
        (Xa_ave_te - mu_xa_atr) @ vx192 @ w192,
        (Yi_ave_te - mu_yi_atr) @ vy192,
        use_csls=True,
        audio_cal_mapped=(Xa_ave_tr - mu_xa_atr) @ vx192 @ w192,
    )
    ave_ind_i2a = compute_ranks_and_ap(
        (Xa_ave_te - mu_xa_atr) @ W_cen_512,
        Yi_ave_te - mu_yi_atr,
        use_csls=True,
        image_cal_target=Yi_ave_tr - mu_yi_atr,
    )
    ave_orc_a2i = compute_ranks_and_ap((Xa_ave_te - mu_xa_ate) @ vx192 @ w192, (Yi_ave_te - mu_yi_ate) @ vy192, use_csls=True)
    ave_orc_i2a = compute_ranks_and_ap((Xa_ave_te - mu_xa_ate) @ W_cen_512, Yi_ave_te - mu_yi_ate, use_csls=True)
    cal_rows.extend([
        {"dataset": "AVE-394-OfficialTest", "regime": "Inductive_TrainCal_3312", "n_cal": int(tr_mask.sum()), "seed": 0,
         "a2i_r1": ave_ind_a2i["a2i_r1"], "a2i_r5": ave_ind_a2i["a2i_r5"], "a2i_map": ave_ind_a2i["a2i_map"],
         "i2a_r1": ave_ind_i2a["i2a_r1"], "i2a_r5": ave_ind_i2a["i2a_r5"], "i2a_map": ave_ind_i2a["i2a_map"]},
        {"dataset": "AVE-394-OfficialTest", "regime": "Transductive_Oracle_394", "n_cal": int(te_mask.sum()), "seed": 0,
         "a2i_r1": ave_orc_a2i["a2i_r1"], "a2i_r5": ave_orc_a2i["a2i_r5"], "a2i_map": ave_orc_a2i["a2i_map"],
         "i2a_r1": ave_orc_i2a["i2a_r1"], "i2a_r5": ave_orc_i2a["i2a_r5"], "i2a_map": ave_orc_i2a["i2a_map"]},
    ])
    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(OUT_DIR / "h1_calibration_raw.csv", index=False)

    df_cal_summary = (
        df_cal.groupby(["dataset", "regime", "n_cal"], as_index=False)
        .agg(
            a2i_r1_mean=("a2i_r1", "mean"), a2i_r1_std=("a2i_r1", "std"),
            a2i_map_mean=("a2i_map", "mean"), a2i_map_std=("a2i_map", "std"),
            i2a_r1_mean=("i2a_r1", "mean"), i2a_r1_std=("i2a_r1", "std"),
            i2a_map_mean=("i2a_map", "mean"), i2a_map_std=("i2a_map", "std"),
        )
    )
    df_cal_summary.to_csv(OUT_DIR / "h1_calibration_summary.csv", index=False)

    # 4. H2: PCA Subspace Dimensionality Sweep
    ev_x = np.cumsum(s_xt ** 2) / np.sum(s_xt ** 2)
    ev_y = np.cumsum(s_yt ** 2) / np.sum(s_yt ** 2)
    pca_rows: list[dict[str, Any]] = []
    for k in ks_all:
        for ds_name, Xa, Yi in [("Flickr-5000", Xa_flk, Yi_flk), ("AVE-4097", Xa_ave, Yi_ave)]:
            rcos = eval_config(Xa, Yi, k, k, "modality_zero", False)
            rcsls = eval_config(Xa, Yi, k, k, "modality_zero", True)
            pca_rows.append({
                "dataset": ds_name,
                "k": k,
                "ev_clap_txt": round(float(ev_x[k - 1]) * 100.0, 2),
                "ev_clip_txt": round(float(ev_y[k - 1]) * 100.0, 2),
                "cos_a2i_r1": round(rcos["a2i_r1"], 2),
                "cos_a2i_r5": round(rcos["a2i_r5"], 2),
                "cos_a2i_map": round(rcos["a2i_map"], 2),
                "cos_i2a_r1": round(rcos["i2a_r1"], 2),
                "cos_i2a_r5": round(rcos["i2a_r5"], 2),
                "cos_i2a_map": round(rcos["i2a_map"], 2),
                "csls_a2i_r1": round(rcsls["a2i_r1"], 2),
                "csls_a2i_r5": round(rcsls["a2i_r5"], 2),
                "csls_a2i_map": round(rcsls["a2i_map"], 2),
                "csls_i2a_r1": round(rcsls["i2a_r1"], 2),
                "csls_i2a_r5": round(rcsls["i2a_r5"], 2),
                "csls_i2a_map": round(rcsls["i2a_map"], 2),
                "cos_hub_skew_a2i": round(rcos["hub_skew_a2i"], 2),
                "csls_hub_skew_a2i": round(rcsls["hub_skew_a2i"], 2),
                "cos_hub_skew_i2a": round(rcos["hub_skew_i2a"], 2),
                "csls_hub_skew_i2a": round(rcsls["hub_skew_i2a"], 2),
            })
    pd.DataFrame(pca_rows).to_csv(OUT_DIR / "h2_pca_sweep_csls.csv", index=False)

    # 5. H3: CSLS K-sensitivity + Anchor Sample Efficiency Curve (3 seeds)
    csls_k_rows: list[dict[str, Any]] = []
    for kc in [0, 5, 10, 20, 50]:
        for ds_name, Xa, Yi in [("Flickr-5000", Xa_flk, Yi_flk), ("AVE-4097", Xa_ave, Yi_ave)]:
            r = eval_config(Xa, Yi, 192, 512, "modality_zero", use_csls=(kc > 0), k_csls=max(kc, 1))
            csls_k_rows.append({
                "dataset": ds_name,
                "k_csls": kc,
                "a2i_r1": round(r["a2i_r1"], 2), "a2i_r5": round(r["a2i_r5"], 2), "a2i_map": round(r["a2i_map"], 2),
                "i2a_r1": round(r["i2a_r1"], 2), "i2a_r5": round(r["i2a_r5"], 2), "i2a_map": round(r["i2a_map"], 2),
                "hub_skew_a2i": round(r["hub_skew_a2i"], 2), "max_hub_a2i": r["max_hub_a2i"],
                "hub_skew_i2a": round(r["hub_skew_i2a"], 2), "max_hub_i2a": r["max_hub_i2a"],
            })
    pd.DataFrame(csls_k_rows).to_csv(OUT_DIR / "h3_csls_sensitivity.csv", index=False)

    anchor_sizes = [100, 250, 500, 1000, 2000, 4000, 6000, 8000, len(Xt)]
    anc_rows: list[dict[str, Any]] = []
    Xa_flk_c = Xa_flk - Xa_flk.mean(0, keepdims=True)
    Yi_flk_c = Yi_flk - Yi_flk.mean(0, keepdims=True)
    Xa_ave_c = Xa_ave - Xa_ave.mean(0, keepdims=True)
    Yi_ave_c = Yi_ave - Yi_ave.mean(0, keepdims=True)

    for n_anc in anchor_sizes:
        sub_seeds = [42] if n_anc == len(Xt) else [42, 123, 2026]
        for s in sub_seeds:
            rng = np.random.default_rng(s)
            idx = np.arange(len(Xt)) if n_anc == len(Xt) else rng.choice(len(Xt), size=n_anc, replace=False)
            xt_s = Xt[idx] - Xt[idx].mean(0, keepdims=True)
            yt_s = Yt[idx] - Yt[idx].mean(0, keepdims=True)
            _, _, vtx = np.linalg.svd(xt_s.astype(np.float64), full_matrices=False)
            _, _, vty = np.linalg.svd(yt_s.astype(np.float64), full_matrices=False)
            kk = min(192, vtx.shape[0])
            vx_s, vy_s = vtx[:kk].T.astype(np.float32), vty[:kk].T.astype(np.float32)
            w192_s = fit_orthogonal_procrustes(xt_s @ vx_s, yt_s @ vy_s)
            w512_s = fit_orthogonal_procrustes(xt_s, yt_s)

            for ds_name, xac, yic in [("Flickr-5000", Xa_flk_c, Yi_flk_c), ("AVE-4097", Xa_ave_c, Yi_ave_c)]:
                ra2i = compute_ranks_and_ap(xac @ vx_s @ w192_s, yic @ vy_s, use_csls=True)
                ri2a = compute_ranks_and_ap(xac @ w512_s, yic, use_csls=True)
                anc_rows.append({
                    "dataset": ds_name,
                    "n_anchors": n_anc,
                    "seed": s,
                    "a2i_map": ra2i["a2i_map"],
                    "i2a_map": ri2a["i2a_map"],
                    "a2i_r1": ra2i["a2i_r1"],
                    "i2a_r1": ri2a["i2a_r1"],
                })
    df_anc = pd.DataFrame(anc_rows)
    df_anc_sum = (
        df_anc.groupby(["dataset", "n_anchors"], as_index=False)
        .agg(
            a2i_map_mean=("a2i_map", "mean"), a2i_map_std=("a2i_map", "std"),
            i2a_map_mean=("i2a_map", "mean"), i2a_map_std=("i2a_map", "std"),
            a2i_r1_mean=("a2i_r1", "mean"), i2a_r1_mean=("i2a_r1", "mean"),
        )
    )
    df_anc_sum.to_csv(OUT_DIR / "h3_anchor_sample_efficiency.csv", index=False)
    print("[ICISN Metrics] Done! All CSV/JSON files written to", OUT_DIR)


if __name__ == "__main__":
    main()
