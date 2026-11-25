# Experiments Log — ROGII Wellbore Curves Recognition

Every number must carry its evaluation tag (`[b12-oof]`, `[cv-5fold]`, `[in-sample]`, `[synthetic-sim]`), source file, and metric key.

| Date | Experiment | Config / Script | Split & Tag | File & Key | Curve-PQ | Notes |
|---|---|---|---|---|---|---|
| 2026-11-25 | Official Baseline (host ref) | `rogii-baseline-unet-2gpu-local` | `b12` (60 wells) `[b12-oof]` | `train_curves_b12.csv` / `curve_pq` | `0.4323` | Host reference: b01 only, 256x256, 1.56M UNet (~0.42 Public LB) |
| 2026-11-25 | Real Oracle — GT Identity | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oof]` | `train_curves_b12.csv` / `curve_pq` | `1.0000` | Official `metric.py` on Kaggle CPU (0 GPU quota); 173 GT curves |
| 2026-11-25 | Real Oracle — Break `null` gaps | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oof]` | `train_curves_b12.csv` / `curve_pq` | `0.8661` | Delta `-0.1339`; 21/30 wells have `null`, 32.6% parts < 50 px |
| 2026-11-25 | Real Oracle — Break jumping lines | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oof]` | `train_curves_b12.csv` / `curve_pq` | `0.8671` | Delta `-0.1329`; 2529 jumps joined without `null` vs 4 across `null` |
| 2026-11-25 | Real Oracle — Isolated baseline w=1 | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oof]` | `train_curves_b12.csv` / `curve_pq` | `0.9579` | Delta `-0.0421` (pure raster+skeleton loss without crossings) |
| 2026-11-25 | Real Oracle — Combined baseline w=1 | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oof]` | `train_curves_b12.csv` / `curve_pq` | `0.6915` | Pure junction-merge loss `-0.2664` vs isolated `0.9579` |
| 2026-11-25 | Real Oracle — Combined baseline w=5 | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oof]` | `train_curves_b12.csv` / `curve_pq` | `0.6055` | Thick 5px mask loses extra `-0.0860` vs w=1 (`0.6915`) |
| 2026-11-25 | Real Oracle — Official PNG baseline (white) | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oof]` | `train_curves_b12.csv` / `curve_pq` | `0.6769` | Actual `train_masks_b12/*.png` (median stroke width 2.74x w=1) |
| 2026-11-25 | Real Oracle — Official PNG baseline (RGB) | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oof]` | `train_curves_b12.csv` / `curve_pq` | `0.6765` | Real RGB image gives 0 gain when crossings are merged first |
