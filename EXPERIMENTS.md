# Experiments Log — ROGII Wellbore Curves Recognition

Tags follow `SOLAR_KNOWHOW.md`:
- `[b12-oracle]`: GT-mask / GT-annotation diagnostic on `b12` (no trained model; extraction upper bound only).
- `[in-sample]`: evaluated on data used to fit weights or thresholds.
- `[nested]` / `[b12-oof]`: model and all thresholds selected strictly outside `b12`, evaluated once on held-out `b12`.

| Date | Experiment | Config / Script | Split & Tag | File & Key | Curve-PQ | Notes |
|---|---|---|---|---|---|---|
| 2026-11-25 | Official Baseline (host ref) | `rogii-baseline-unet-2gpu-local` | `b12` (60 wells) `[b12-oof]` | `train_curves_b12.csv` / `curve_pq` | `0.4323` | Host reference: b01 only, 256x256, 1.56M UNet (~0.42 Public LB) |
| 2026-11-25 | Real Oracle — GT Identity | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `1.0000` | Official `metric.py` on Kaggle CPU; 173 GT curves |
| 2026-11-25 | Real Oracle — Break `null` gaps (v0) | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.8661` | Caveat: `[:300]` cap truncated dense gapped wells (fixed in v1) |
| 2026-11-25 | Real Oracle — Break jumps (v0) | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.8671` | Caveat: `|dx|>=150` + `[:300]` cap confounded with v0 null split |
| 2026-11-25 | Real Oracle — Isolated baseline w=1 | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.9579` | Delta `-0.0421` (pure raster+skeleton loss without crossings) |
| 2026-11-25 | Real Oracle — Combined baseline w=1 | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.6915` | Pure junction-merge loss `-0.2664` vs isolated `0.9579` |
| 2026-11-25 | Real Oracle — Combined baseline w=5 | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.6055` | Thick 5px mask loses extra `-0.0860` vs w=1 (`0.6915`) |
| 2026-11-25 | Real Oracle — Official PNG baseline (white) | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.6769` | Actual `train_masks_b12/*.png` (median stroke width 2.74x w=1) |
| 2026-11-25 | Real Oracle — Official PNG baseline (RGB) | `scripts/kaggle_b12_oracle.py` | `b12` (30 wells) `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.6765` | Real RGB image gives 0 gain when crossings are merged first |
