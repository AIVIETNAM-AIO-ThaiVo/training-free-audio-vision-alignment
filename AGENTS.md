# Project 1 — Audio-Image Alignment (CLAP -> CLIP Zero-Shot Procrustes)

## Mục tiêu
Căn chỉnh không gian embedding âm thanh (`laion/clap-htsat-unfused`, 512-d) sang ảnh (`openai/clip-vit-base-patch32`, 512-d) không cần cặp Audio-Image huấn luyện, dùng cầu nối văn bản (10.192 basic text anchors) + Orthogonal Procrustes / PCA subspace + khử modality gap.

## Cấu trúc thư mục
- `src/embed_extract.py`: Trích xuất L2-normalized embeddings (CLAP/CLIP) từ Kaggle datasets.
- `src/procrustes_ablation.py`: Ablation centering, Whitening/CORAL, PCA-k, số lượng anchor N.
- `src/umap_modality_gap.py`: Đo modality gap (centroid L2, effective rank PR, spectra) và UMAP 2D.
- `src/run_experiment.py`: Entrypoint Kaggle chính cho bộ ablation đầy đủ.
- `src/calibration_split_test.py`: Calibration Split Test (1.000 Cal / 4.000 Test, multi-seed + N_cal sweep) kiểm chứng tính inductive.
- `src/run_bidirectional_benchmark.py` & `src/compute_paper_metrics.py`: Benchmark 2 chiều (A2I & I2A: R@1, R@5, mAP), OLS vs. Orthogonal Procrustes, và cận Maystre et al. (2025).
- `scripts/generate_report_figures.py`: Vẽ bộ 8 figure chuẩn Anthropic editorial (chữ đen `#000000`, 300 DPI + vector PDF) vào `report/figures/`.
- `report/`: Mini-research report LaTeX (`audio_image_alignment_report.tex`, `references.bib`) và bản biên dịch `audio_image_alignment_report.pdf` (dùng `.tools/tectonic/tectonic.exe`).
- `data/`: CSV anchor sentences (`anchor_sentences_basic.csv`, `anchor_sentences.csv`).
- `figures/`: Biểu đồ kết quả (300 DPI).
- `.krun/jobs/<job-id>/output/krun_outputs/outputs/`: Artifacts tải về từ Kaggle.

## Lệnh chạy & Kaggle (`krun`)
- Môi trường local: dùng `py` (Python 3.13), `py -m krun` (KRun 0.2.1, auth `vhunhqucthilhp`).
- Chạy job Kaggle GPU T4:
  ```powershell
  py -m krun run -m src.<module> --project . --gpu T4 --internet --dataset vhunhqucthilhp/flickr-soundnet-annotated --dataset vhunhqucthilhp/anchor-sentence
  ```
- Theo dõi / tải output: `py -m krun status <JOB_ID> --project .`, `py -m krun wait <JOB_ID> --project .`, `py -m krun logs <JOB_ID> --project .`.
- Nếu đã có cache `outputs/embeddings/` local (`anchor_embeddings.npz`, `flickr_embeddings.npz`), các script ablation ưu tiên đọc local để chạy trong vài giây thay vì re-extract trên Kaggle.

## Quy ước & Phát hiện chính
- Baseline trước đó (Job `20261202-045715-57703d`, 5.000 cặp Flickr): Uncentered MRR 1.89% -> Anchor Mean 2.05% -> Modality Mean 512-d 2.84% -> **PCA-128 Modality Mean 3.11% (R@10 6.74%)**.
- Full-dim Whitening/CORAL làm giảm mạnh retrieval do khuếch đại nhiễu ở đuôi phổ thấp của CLAP (PR=12.1–24.3).
- Khi so sánh Inductive Calibration Split (4.000 test) với Transductive, **BẮT BUỘC** so trên cùng gallery size 4.000 để tránh sai lệch độ khó theo kích thước gallery.
- Luôn giữ `.krunignore` loại trừ `outputs/`, `figures/`, `*.npz`, `.krun/` để gói upload KRun nhẹ.
