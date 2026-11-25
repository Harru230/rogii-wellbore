# ROGII Wellbore Curves Recognition (`rogii-2-wellbore-curve-tracing`)

End-to-end codebase for tracing continuous polylines on scanned well-log rasters, evaluated with **Curve-PQ** (`TAU = 4.0 px`, `STEP = 1.0 px`, `MIN_LEN = 50 px`, `PAIR_F_MIN = 0.5`, `WINDOW = 1600 rows`).

## Repository Layout

```text
rogii/
├── oracle.py                   # CPU GT-Mask Oracle & isolated Curve-PQ error decomposition (Step 0)
├── crosscheck.py               # Exact numerical parity check vs official metric.py
├── EXPERIMENTS.md              # Experiment log ([b12-oof], source file, metric key)
├── PROMPT_PRO_AGENTA.md        # Ready-to-run agent prompt for WSL2 / GCP execution
├── requirements.txt            # Commercial-safe open-source dependencies (Apache-2.0 / MIT / BSD)
├── scripts/
│   ├── build_native.sh         # Compiles official src/metric_native.rs -> .dylib / .so
│   ├── download_b12.sh         # Downloads ONLY tools + train_curves_b12.csv for fast local CPU Oracle
│   ├── setup_gcp_spot.sh       # Provisioning & cleanup guide for GCP Spot L4/A100 ($300 Blaze credits)
│   └── synthetic_benchmark.py  # Local multi-track synthetic well benchmark (crossings + gaps + jumps)
├── src/
│   ├── metric_native.rs        # Official Kaggle Rust kernel for Curve-PQ
│   ├── curve_pq.py             # Curve-PQ evaluator (compiled Rust kernel + pure-Python fallback)
│   ├── baseline_post.py        # Verbatim baseline `curves_from_mask` + GT polyline rasterizer
│   ├── tracker.py              # `curves_from_mask_v2`: Hungarian junction splitting + tangent/jump linking
│   ├── dataset.py              # Zone-masked crop sampler + 4-ch targets (curve, junction, cos2t, sin2t)
│   ├── model.py                # `ResUNetMultiHead` & `TimmUNetMultiHead` (resnet34d / convnext_small)
│   ├── losses.py               # `ZoneMultiTaskLoss` (zero gradient outside annotated `zone`)
│   ├── train.py                # Multi-batch trainer (`b01..b11`) with Spot preemption checkpoint resume
│   └── infer.py                # Multi-GPU tiled inference, `[b12-oof]` scorer & submission validator
└── tests/
    ├── test_curve_pq.py        # Python vs Rust parity, windowing, MIN_LEN=50, merge math, limits
    └── test_tracker.py         # Baseline merge failure vs Tracker v2 crossing separation
```

## Quickstart (Step 0: Local / WSL2 CPU Oracle & Error Decomposition)

```bash
bash scripts/build_native.sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v

# Download lightweight tools + b12 annotations (~450 MB) and verify metric parity:
bash scripts/download_b12.sh

# Run full GT-Mask Oracle & isolated loss decomposition at 2 line widths (1 px and 5 px):
python oracle.py --csv data/train_curves_b12.csv --widths 1,5 --limit 60 --out work/oracle_b12_60.csv
```

## Training & Submission Pipeline (`b01..b11` train, `b12` held-out `[b12-oof]`)

```bash
# Train zone-masked multi-head model (supports --resume work/checkpoints/last.pt on Spot VMs):
python -m src.train --batches b01,b02,b03,b04,b05,b06,b07,b08,b09,b10,b11 \
    --arch resnet34d --crop-size 512 --epochs 20 --batch-size 16

# Validate on b12 and write validated submission.csv.zip:
python -m src.infer --weights work/checkpoints/resnet34d_final.pt --mode both --val-limit 0 --out submission.csv.zip
```

## Competition Rules & Reproducibility Guardrails
- **Validation hygiene:** Never include `b12` in `--batches` (enforced by runtime check in `src/train.py`).
- **License safety (Rule B.5 / C.6.c):** Only OSI commercial-compatible libraries/weights (PyTorch BSD, `timm` Apache-2.0, SciPy/scikit-image BSD). Avoid GPL or CC-BY-NC external models.
- **Data license:** Non-commercial competition/research use only; keep `data/` out of Git.
