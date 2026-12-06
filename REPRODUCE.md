# Reproducibility Guide — ROGII Wellbore Curves Recognition

## 1. Environment, Seeds & Commercial-Clean Licenses
- **Deterministic Seed:** `SEED = 2026` across data splits (`b12` `seen80` / `fresh200` / `holdout135`, `b11` `GroupKFold`), model training, and `10,000x` paired well-level bootstrap.
- **Approved Commercial-Clean Licenses (Rule B.5 / C.6.c — see `LICENSES.md`):**
  - Pretrained Encoders: `resnet34d.ra2_in1k` (**Apache-2.0**), `convnext_tiny.fb_in1k` (**MIT**). Zero `*.in22k*` / non-commercial checkpoints.
  - Core Libraries: Python `>=3.10` (**PSF**), PyTorch (**BSD-3-Clause**), `timm` / OpenCV / OR-Tools (**Apache-2.0**), `LightGBM` (**MIT**), NumPy / SciPy (`HiGHS`) / pandas / scikit-learn (**BSD-3-Clause**).
- **Metric Integrity:** Official `metric.py` (with optional `rustc` compilation of `metric_native.rs` -> `libmetric_native.so`) is never modified and is verified via `python crosscheck.py` (`SHODA`).

## 2. Strict Data Split Isolation (Zero Leakage)
1. **`b01..b10` (`4,987` wells):** Neural segmentation / multi-head training ONLY (`v1` and `v2`).
2. **`b11` (`n=160–180` wells):** Strict out-of-fold (`5`-fold well-grouped `GroupKFold`) training & threshold selection for `Phase 4b` (`EdgeLinkerGBDT`, `tau_edge`, `WindowRanker2Round` R1/R2 + `(tau_first, tau_win, alpha_pq)`). Stage winner among `CAND_SIMPLICITY_ORDER` is selected strictly by the `1-SE` parsimony rule (simplest stage within 1 paired bootstrap SE of best on `b11` OOF PQ).
3. **`b12 dev280` (`seen80 + fresh200`):** Validation & paired-bootstrap gate vs `D4` (`P4B_1_d4_ens_ref`, requiring `delta_vs_d4 >= +0.0030` and `P > 0.95`).
4. **`b12 holdout135` (`135` wells):** Strictly locked until final pre-freeze evaluation (`2026-12-18`).

## 3. Verified Model Checkpoints (`SHA-256`)
- **`v1 resnet34d` (`6` epochs `b01..b10` EMA, `4` ch):**
  - File: `resnet34d_b01_b10_ema.pt`
  - `sha256`: `87af2f3f89ad2cfe2e487aab21ce228d64d0c0bd510554f3b19dd551c656ce8e`
- **`v2 convnext_tiny` (`6` epochs `b01..b10` EMA, `10` ch):**
  - File: `convnext_tiny_v2_b01_b10_ema.pt`
  - `sha256`: `c4987bd4...` (full hash verified against dataset `adamppal/rogii-v2-weights` & recorded in `SUBMISSION_MANIFEST.json`)

## 4. Exact Execution Order & Verification Commands
1. **Local Unit Tests & Smoke Checks:**
   ```bash
   .venv/bin/pytest -q
   .venv/bin/python scripts/kaggle_phase4b_b11_dev280.py --smoke-synthetic
   .venv/bin/python scripts/kaggle_sub_phase4b.py --smoke-synthetic
   ```
2. **Phase 4b-1 (`b11` OOF training + `b12-dev280` validation -> `phase4b_trained_models.pkl`):**
   ```bash
   python -u scripts/kaggle_phase4b_b11_dev280.py \
     --data-root <DATA_ROOT> --out-dir <RUN_DIR> \
     --v1-weights <V1_PT> --v2-weights <V2_PT>
   ```
3. **Phase 4b-2 (`1,000` test wells -> `submission.csv.zip`, gated vs `D4`):**
   ```bash
   python -u scripts/kaggle_sub_phase4b.py \
     --data-root <DATA_ROOT> --v1-weights <V1_PT> --v2-weights <V2_PT> \
     --models-pkl <RUN_DIR>/phase4b_trained_models.pkl --stage <WINNING_STAGE> \
     --out-zip <RUN_DIR>/submission.csv.zip
   ```
   Or unified Colab orchestrator: `python -u scripts/colab_run_phase4b_eval_and_submit.py --stage run-all` (logs `git_commit`, package versions, `SEED`, weights/model/zip SHA-256 hashes into `SUBMISSION_MANIFEST.json`).
