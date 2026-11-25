# Experiments Log — ROGII Wellbore Curves Recognition

Every number must carry its evaluation tag (`[b12-oof]`, `[cv-5fold]`, `[in-sample]`, `[synthetic-sim]`), source file, and metric key.

| Date | Experiment | Config / Script | Split & Tag | File & Key | Curve-PQ | Pairs / Missed / Spurious | Notes |
|---|---|---|---|---|---|---|---|
| 2026-11-25 | Official Baseline (host ref) | `rogii-baseline-unet-2gpu-local` | `b12` (60 wells) `[b12-oof]` | `train_curves_b12.csv` / `curve_pq` | `0.4323` | — | Host reference: b01 only, 256x256, 1.56M UNet (~0.42 Public LB) |
| 2026-11-25 | Synth Oracle — Baseline w=1 | `scripts/synthetic_benchmark.py` | 12 wells `[synthetic-sim]` | `synthetic_b12.csv` / `curve_pq` | `0.3423` | `2.35 / 2.81 / 1.85` | Combined GT mask (w=1): -0.4351 pure junction-merge loss vs isolated (0.7774) |
| 2026-11-25 | Synth Oracle — Baseline w=5 | `scripts/synthetic_benchmark.py` | 12 wells `[synthetic-sim]` | `synthetic_b12.csv` / `curve_pq` | `0.3332` | `2.25 / 2.92 / 1.77` | Combined GT mask (w=5): -0.4476 pure junction-merge loss vs isolated (0.7807) |
| 2026-11-25 | Synth Oracle — Tracker v2 w=1 | `src/tracker.py` | 12 wells `[synthetic-sim]` | `synthetic_b12.csv` / `curve_pq` | `0.8075` | `5.17 / 0.00 / 1.85` | +0.4652 over baseline on identical GT mask (`v2_gray` = 0.7744) |
| 2026-11-25 | Synth Oracle — Tracker v2 w=5 | `src/tracker.py` | 12 wells `[synthetic-sim]` | `synthetic_b12.csv` / `curve_pq` | `0.7429` | `5.15 / 0.02 / 2.52` | +0.4098 over baseline on identical GT mask (`v2_gray` = 0.6639) |
