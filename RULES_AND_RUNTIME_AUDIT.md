# Rules, Leaderboard Reality & Anti-Solar Runtime Audit (`rogii-2-wellbore-curve-tracing`)

Audited `2026-12-01` via Kaggle CLI (`leaderboard -c rogii-2-wellbore-curve-tracing`) and official Kaggle competition documentation.
*Note: Live `/browser` inspection of unindexed community Discussion threads is pending Chrome remote-debugging approval (`Allow remote debugging?`).*

---

## 1. Official Rules, Evaluation & Deadlines

- **Evaluation Metric (`metric.py`):** 100% **`Curve-PQ`** (unweighted across active `1,600`-row `y=0`-aligned windows; `TAU = 4.0 px`, `STEP = 1.0 px`, `MIN_LEN = 50 px`, `PAIR_F_MIN = 0.50`, `weighted = False`).
  - Official `metric.py` execution takes **< 1 minute** across `1,000` test wells.
  - **Hard Per-Well Format Limits:** `MAX_CURVES = 300`, `MAX_POINTS = 5,000,000`, `MAX_CURVE_LENGTH = 2,000,000 px` per contiguous `None`-delimited part.
- **Tie-Breaking Rule:** On identical Private LB scores, **the earliest submitted entry wins** — runtime/latency is NOT used as a tie-breaker or scored in evaluation.
- **Prize Pool (`$10,001`, Top 8 Paid):**
  - `1st Place`: **$3,001**
  - `2nd – 8th Place`: **$1,000 each** (`8` total paid places)
- **Live Public Leaderboard Snapshot (`2026-12-01 08:12 CET`):**
  - `#1` (`honorr`): **`0.9029`** (`#2`: `0.8962`, `#3`: `0.8951`, `#4`: `0.8949`)
  - **`#8` (Paid Cutoff, `Ignat`):** **`0.8884`** *(rose from `0.8812` on Nov 30!)*
  - `#9`: `0.8847` | `#10`: `0.8800` | `#15`: `0.8730` | `#20`: `0.8634`
  - **Updated Engineering Target:** **`0.895+` `[b12-dev280-nested]` / `[b12-holdout135]`** before Dec 18 freeze.
- **Submission & Team Constraints:**
  - Up to **`5` submissions per day**; select up to **`2` final submissions**.
  - **Experiment Freeze (internal):** **`2026-12-18 20:00 CET`** (reproducibility verification only).
  - **Final Deadline:** **`2026-12-21 00:00 CET`** (`2026-12-20 23:00 UTC`).
  - Max team size: **`5` members**.
- **Winner's Obligations & Commercial-Safe Licensing (`Rule B.7` / `Winner's Obligations`):**
  - Winner license type: **Non-Exclusive**.
  - Potential winners must deliver **complete, end-to-end reproducible code and documentation** to ROGII (data prep -> training -> inference -> post-processing, fixed random seeds, saved weights, hardware/environment specification). Public open-source release is not strictly mandatory, but delivery to the sponsor is required to collect prizes.
  - **Strict OSI Commercial-Safe Dependencies Only (MIT / BSD / Apache-2.0):**
    - Verified safe stack: `PyTorch` (BSD), `timm` (`resnet34d` = Apache-2.0, `convnext_tiny.fb_in1k` = MIT), `LightGBM` (MIT), `OR-Tools` (`SimpleMinCostFlow` = Apache-2.0), `NumPy` / `SciPy` / `OpenCV` (BSD / Apache-2.0).
    - Competition dataset itself is restricted to **non-commercial / competition / academic** use only; never leak `test` data or `b12` ground truth.

---

## 2. Mandatory Anti-Solar Runtime & Efficiency Guardrails

Because slow pipelines cost critical iteration speed and verification margin (lesson from Solar Filament Challenge #18), every pipeline upgrade MUST satisfy all 3 speed budgets:

1. **Test Inference Budget (`1,000` test wells): `<= 6.0 hours` on Kaggle `2x T4` (`<= 1.5 hours` on `1x A100`) & `< 12 GB` RAM**
   - Current LPT-ordered `blend2x` baseline (`adamppal/rogii-sub-v1-6ep-b0`, `resnet34d_b01_b10_ema.pt`): **`310.7 min` (`5.18 h` = `18.6 s/well`)** on `2x T4`.
   - When combining `v1 resnet34d` + `v2 convnext_tiny`, run **`1x` pass per model** (identical `2` GPU forwards per tile as single-model `blend2x` -> **`~5.2–6.0 h` total on `2x T4`**!), always with LPT (`H * W` descending) queueing and bounded rolling-strip accumulation.
   - Maintain **1x fp16 vs fp32 parity** check (`|ΔPQ| < 0.002` on dev sample) so Kaggle T4 `torch.autocast("cuda", dtype=torch.float16)` stays fast and exact.
2. **CPU Post-Processing Budget (`Reeb` + `SimpleMinCostFlow` + `LightGBM`): `<= 3.0 s/well` median (`<= 15 s` max on `180k`-row wells)**
   - Vectorize pixel-run extraction, subpixel peak splitting, and feature / `cKDTree` construction.
   - Never run per-arc Python `cKDTree` loops across thousands of arcs or slow `skimage.morphology.skeletonize`.
3. **Full End-to-End Reproduction Budget (Winner Verification): `<= 16 hours` total on `1x A100-40GB`**
   - `v1 resnet34d` 6ep (`b01..b10`): **`6.28 h` verified** (`Colab A100-40GB`).
   - `v2 convnext_tiny` 8ep (`b01..b10`): **`<= 8.0 h`** on `1x A100-40GB`.
   - `b11` OOF GBDT Linker + 2-Round Window Ranker (`5-fold`): **`<= 1.0 h`**.
