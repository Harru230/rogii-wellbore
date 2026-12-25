# Experiments Log — ROGII Wellbore Curves Recognition

Tags follow `SOLAR_KNOWHOW.md`:
- `[b12-oracle]`: GT-mask / GT-annotation diagnostic on `b12` (no trained model; extraction upper bound only).
- `[b12-oracle-unseen355]`: frozen extractor evaluated once on the `355` `b12` wells never used during Reeb development.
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
| 2026-11-30 | Phase 2c Slot Recycling (`y=1600*k` + `None` perm) | `scripts/kaggle_phase2c_png_oracle_audit.py` | `b12` (415 wells) `[b12-oracle-415]` | `train_curves_b12.csv` / `curve_pq` | `0.999993` | `max_slots = 26 << MAX_CURVES=300` (med `4.0`, p95 `22.0`) |
| 2026-11-30 | Phase 2c DP Simplification (`dp=1.0px`) | `scripts/kaggle_phase2c_png_oracle_audit.py` | `b12` (415 wells) `[b12-oracle-415]` | `train_curves_b12.csv` / `curve_pq` | `0.999960` | `-41.5%` total points (`21.1M -> 12.4M`); `dp=0.5px = 0.999995` |
| 2026-11-30 | Phase 2c PNG `OL1` Zone Crossing Oracle (`dev60` / `unseen150`) | `scripts/kaggle_phase2c_png_oracle_audit.py` | `b12` `[b12-oracle]` / `[b12-oracle-unseen150]` | `train_curves_b12.csv` / `curve_pq` | `0.8821` / `0.8862` | `+0.0332` / `+0.0232` (`P=1.0000`) vs Reeb v7 (`0.8489` / `0.8630`) |
| 2026-11-30 | Phase 2b Full 6ep `resnet34d` Ablation (`B0_v7_ref` winner) | `scripts/kaggle_phase2b_b12_ablation.py` | `dev280` `[b12-dev280-nested]` | `train_curves_b12.csv` / `curve_pq` | **`0.7030`** | `B0 (0.65,0.42)@0.74` beats `B1_upper` (`0.7016`), `B2_ridge2d` (`0.6605`), `B3_v8` (`0.6895`) |
| 2026-12-01 | Phase 2a 6ep `resnet34d` Public LB Calibration (`B0_v7_ref`) | `scripts/kaggle_sub_v1_6ep_b0.py` | `Public LB` (`1,000` test wells) | `submission.csv.zip` / `curve_pq` | **`0.7040`** | `310.7 min` (`2x T4`, LPT), `999/1000` non-empty, tight CV/LB parity vs `0.7030` (`+0.0010`) |
| 2026-12-01 | Phase 3a `prob2x` Exact Diagnostic & Oracle Ceilings (`O_both_mult` / `O_mask`) | `scripts/kaggle_phase3a_prob2x_oracles.py` | `dev280` `[b12-dev280-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.8694` / `0.9657` | `I4` stem dup `+0.0513` (`O_linker_mult=0.7985 [oracle]`, `O_ranker_win=0.7937`); `max_diff=0.000000` |
| 2026-12-01 | Phase 3c `prob2x` Valley + Graft + Slot Pack (`C4b_full_mod`) | `scripts/kaggle_phase3c_reeb_v9_dev280.py` | `dev280` `[b12-dev280-nested]` | `train_curves_b12.csv` / `curve_pq` | **`0.7110`** | `+0.0080` vs `C0` (`P=0.9995`), `med_nc: 21->8` |
| 2026-12-03 | Phase 3d `v2 convnext_tiny` `center_10` (`D2_v2_c10_c4b`) | `scripts/kaggle_phase3d_v2_ensemble_dev280.py` | `dev280` `[b12-dev280-nested]` | `train_curves_b12.csv` / `curve_pq` | **`0.7313`** | **`+0.0202` vs `D0` (`P=1.0000`)**, `pairs/w 3.15->3.27`, `missed/w 1.40->1.27` |
| 2026-12-03 | Phase 3d `D2_v2_c10_c4b` Public LB Submission | `scripts/kaggle_sub_phase3d_v1v2_c4b.py` | `Public LB` (`1,000` test wells) | `submission.csv.zip` / `curve_pq` | **`0.7146`** | **`+0.0106` vs `0.7040`** (`SubmissionStatus.COMPLETE` `22:01 UTC`, L4 resume); `-0.0167` vs `0.7313` CV reflects single-head `conf=0.68` edge sensitivity (`0.7313 -> 0.7079 @0.74`) |
| 2026-12-03 | Phase 4a v2 PNG (`P4_3_mcf_k2_rank2r` / `P4_0_s5_ref`) | `scripts/kaggle_phase4a_b11_lgbm_mcf_png.py` | `dev60` `[b12-oracle]` / `unseen150` `[b12-oracle-unseen150]` | `train_curves_b12.csv` / `curve_pq` | `0.8470` / `0.8466` | `b11` (`n=160`) 5-fold OOF `LightGBM` (`AUC=0.9517`); `k=2` dup `+0.0146`/`+0.0060` (`P=1.0`); 2R Ranker `+0.0522`/`+0.0473` (`P=1.0`, `spur/w->0.18`); found MCF break-even offset bug |
| 2026-12-04 | Phase 4a.2 PNG (`P4_4_union_rank2r` / `P4_3_s5_rank2r`) | `scripts/kaggle_phase4a_b11_lgbm_mcf_png.py` | `dev60` `[b12-oracle]` / `unseen150` `[b12-oracle-unseen150]` | `train_curves_b12.csv` / `curve_pq` | **`0.8750`** / **`0.8835`** | `Union(MCF_k2, S5) + 2R Ranker` **`+0.0243` / `+0.0193`** vs `S5` (`P=1.0000`) & **`+0.0072` (`P=0.9891`) / `+0.0041` (`P=0.9787`)** vs `P4_3_s5_rank2r` (`0.8678` / `0.8795`) |
| 2026-12-06 | Phase 4b-1 `prob2x` (`P4B_4_dual` `1-SE` / `P4B_5_union`) | `scripts/kaggle_phase4b_b11_dev280.py` | `dev280` `[b12-dev280-nested]` | `train_curves_b12.csv` / `curve_pq` | **`0.7909`** / **`0.7960`** | **`+0.0605` / `+0.0657` vs `D4` (`0.7304`, `P=1.0000`)**; `Union vs Dual +0.0051 (P=1.0000)`, `spur/w 1.47->0.43`, `missed/w 1.36->0.95` (`fresh200=0.7986`) |


## Real `[b12-oracle]` Day 1-2 Audit (`n=60` wells of `415`, `train_curves_b12.csv`)

Run: `adamppal/rogii-b12-audit-v4` (`2535.0s`, Kaggle CPU, unmodified official `metric.py`, `10,000x` well-level bootstrap, seed=`2026`). Source log: `work/kaggle_out/b12_audit_summary.txt`.

- **Canvas geometry (`n=60`):** `H` median=`65,016`, max=`180,632` | `W` median=`1,654`, max=`3,647`.
- **Wrap-around jump steps (`|dx| >= 150, |dy| <= 30`):** `joined_no_null = 7,149` | `across_null = 27`.
  - Official PNG mask has ink at jump midpoint: **`7,149 / 7,149 (100.0%)`**.
  - Raw `.tif` scan has dark/colored ink (`min(R,G,B) < 180`) at jump midpoint: **`6,272 / 7,149 (87.7%)`**.
- **Critical submission discovery:** GT on `well fb39fad0` has a wiggly continuous curve exceeding `MAX_CURVE_LENGTH = 2,000,000 px`, triggering `ParticipantVisibleError: curve 2 is too long` even on `0_gt_identity` until guarded by `cap_part_length(..., 1_500_000.0)`.

| Stage | Tag | Source & Key | Curve-PQ | Boot SE | 95% CI | Notes |
|---|---|---|---|---|---|---|
| `0_gt_identity` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `1.0000` | `0.0000` | `[1.0000, 1.0000]` | With `cap_part_length` (`1.5M` split) |
| `1_break_null_gaps_sorted` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.9132` | `0.0174` | `[0.8767, 0.9450]` | Length-sorted before `[:300]`; `-0.0868` vs GT |
| `2a_jumps_replaced_by_null` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.9843` | `0.0033` | `[0.9773, 0.9901]` | Only `-0.0157` if jumps emit `null` |
| `2b_jumps_split_sorted` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.8085` | `0.0276` | `[0.7520, 0.8604]` | Splitting jumps into separate curves loses `-0.1915` |
| `4_comb_baseline_w1` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.6530` | `0.0353` | `[0.5831, 0.7204]` | Pure junction merging on 1px GT mask |
| `5_comb_tracker_v2_rgb_w1` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.3931` | `0.0385` | `[0.3191, 0.4698]` | FAILED (`delta = -0.2599`, `P=0.0000`) |
| `6_comb_baseline_w5` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.5514` | `0.0353` | `[0.4827, 0.6204]` | Thick 5px baseline reference |
| `7_comb_tracker_v2_rgb_w5` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.2821` | `0.0323` | `[0.2210, 0.3463]` | FAILED (`delta = -0.2693`, `P=0.0000`) |
| `8_official_png_baseline_rgb` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.6365` | `0.0348` | `[0.5676, 0.7042]` | Official baseline on `train_masks_b12/*.png` + RGB |
| `9_official_png_tracker_v2_gray` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.3704` | `0.0372` | `[0.2990, 0.4441]` | `tracker_v2` gray on PNG |
| `10_official_png_tracker_v2_rgb` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.3669` | `0.0366` | `[0.2970, 0.4399]` | `delta = -0.2696` vs `8_official_png_baseline_rgb` (`SE=0.0397`, `P=0.0000`) |
| `11_official_png_tracker_v2_rgb_nojump` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.3655` | `0.0365` | `[0.2956, 0.4385]` | Jump links `ON` vs `OFF`: `+0.0014` (`P=0.9999`) |

### Path B `zone` Predictability Verdict (`b12`, `n=60`)
- `n_zones` per well ranges `1..12` (`{2: 15, 1: 12, 4: 11, 6: 11, 3: 9, 12: 1, 8: 1}`).
- `zone` width coverage `< 0.70` in `25/60` wells (`min = 0.227`); height coverage `< 0.85` in `14/60` wells (`min = 0.466`).
- Curve-like ink **outside vs inside `zone`** in the same `y`-band: **`median_ratio = 0.672`**, with `43/60` (`71.7%`) wells having `ratio > 0.40`.
- Verified in `src/metric_native.rs` (`cut_window`) that `metric.py` clips predictions to `zone` before scoring `spurious`, so predictions outside `zone` incur zero penalty. **Decision:** Retire Path B (`zone` cropping at test time); keep `zone`-masked training loss under Path A.

### Root Cause of `tracker_v2` Regression (`0.6365 -> 0.3669`)
1. `if both_junc and len(ordered) <= 65: continue` deleted real 15–65 px inter-crossing segments in densely woven log curves.
2. `junc_radius = 3` + 24px tangent chord (`_fit_outward_tangent`) failed on high-frequency oscillating curves (`dx/dy >> 1`), while downward-only Stage-1 `p_end -> p_start` matching rejected horizontal/upward crossings.
- **Fix:** Replace `tracker_v2` with Directed Depth-Sweep Horizontal-Run Reeb Graph + Bounded Flow-Multiplicity Shared-Stem Contraction (`src/tracker_reeb.py`, `curves_from_mask_reeb`).


## Real `[b12-oracle]` Reeb Graph v4 Benchmark (`n=60` wells of `415`, `train_curves_b12.csv`)

Run: `adamppal/rogii-b12-reeb-v4` (`978.8s`, Kaggle CPU, unmodified official `metric.py`, `10,000x` well-level bootstrap, seed=`2026`). Source log: `work/kaggle_out/rogii-b12-reeb-v4/b12_reeb_summary.txt`.

| Stage | Tag | Source & Key | Curve-PQ | Boot SE | 95% CI | Notes |
|---|---|---|---|---|---|---|
| `0_png_baseline_rgb` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.6365` | `0.0348` | `[0.5676, 0.7042]` | Official baseline (`mean=7.04s`, `median=5.29s/well`) |
| `1_png_reeb_gray` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.7840` | `0.0322` | `[0.7199, 0.8453]` | `delta = +0.1474` vs baseline (`P=1.0000`) |
| `2_png_reeb_rgb_stem0` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.7851` | `0.0338` | `[0.7171, 0.8491]` | `delta = +0.1486` vs baseline (`P=1.0000`) |
| `3_png_reeb_rgb_stem80` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.8126` | `0.0309` | `[0.7505, 0.8696]` | `+0.1761` vs baseline (`P=1.0000`), `median=1.94s/well` (`2.7x` faster) |
| `4_png_reeb_rgb_stem200` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.8213` | `0.0297` | `[0.7613, 0.8764]` | **`+0.1848` vs baseline (`P=1.0000`)**; `stem200 vs stem80: +0.0087` (`P=1.0000`) |
| `5_w1_reeb_rgb_stem80` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.8574` | `0.0249` | `[0.8070, 0.9037]` | `+0.2044` vs `w=1` baseline (`0.6530`) |
| `6_w5_reeb_rgb_stem80` | `[b12-oracle]` | `train_curves_b12.csv` / `curve_pq` | `0.7621` | `0.0340` | `[0.6936, 0.8270]` | `+0.2107` vs `w=5` baseline (`0.5514`) |

- **Paired bootstrap highlights:** `stem80 vs stem0` (`+0.0275, SE=0.0049, P=1.0000`), `stem200 vs stem80` (`+0.0087, SE=0.0021, P=1.0000`), `stem80_rgb vs gray` (`+0.0287, SE=0.0095, P=0.9996`).
- **Error analysis (`3_png_reeb_rgb_stem80` vs baseline):** Only **3 of 60** wells regressed (`fecd1620`: `0.5230 -> 0.3406`, `n_gt=9, n_reeb=55`; `fde67e61`: `0.7048 -> 0.6175`, `n_gt=6, n_reeb=21`; `fe2dbcbc`: `0.8260 -> 0.7679`, `n_gt=1, n_reeb=29`) — all 3 due to over-fragmentation, whereas top gains reached `+0.8008` (`f0c0bbef`), `+0.6582` (`f7056751`), and `+0.5726` (`fbad7388`).


## Real `[b12-oracle]` Reeb Graph v5 Ablation + Forensics (`n=60` wells of `415`, `train_curves_b12.csv`)

Run: `adamppal/rogii-b12-reeb-v5` (`900.2s`, Kaggle CPU, unmodified official `metric.py`, `10,000x` well-level bootstrap, seed=`2026`). Source log: `work/kaggle_out/rogii-b12-reeb-v5/b12_reeb_v5_summary.txt`.

| Stage | Tag | Curve-PQ | Boot SE | 95% CI | Pairs/well | Missed/well | Spurious/well | Notes |
|---|---|---:|---:|---|---:|---:|---:|---|
| `0_png_reeb_v5_stem200_nocap` | `[b12-oracle]` | `0.8246` | `0.0290` | `[0.7662, 0.8783]` | `3.21` | `1.05` | `1.36` | Wedge-skip RGB + anti-sawtooth gain over v4 (`0.8213`) |
| `1_png_reeb_stem400_nocap` | `[b12-oracle]` | `0.8310` | `0.0278` | `[0.7744, 0.8827]` | `3.27` | `0.99` | `1.28` | `delta = +0.0063` vs stem200 (`P=1.0000`) |
| `2_png_reeb_stem800_nocap` | `[b12-oracle]` | **`0.8335`** | `0.0277` | `[0.7776, 0.8853]` | `3.29` | `0.96` | `1.29` | **`+0.0089` vs stem200 (`P=0.9987`), `+0.1970` vs baseline `0.6365`** |
| `3_png_reeb_stem400_caps` | `[b12-oracle]` | `0.8312` | `0.0278` | `[0.7748, 0.8828]` | `3.27` | `0.99` | `1.26` | Residual caps vs nocap (`+0.0002`, `P=0.9923`) |
| `4_png_reeb_stem400_caps_min120` | `[b12-oracle]` | `0.8327` | `0.0276` | `[0.7770, 0.8839]` | `3.27` | `0.99` | `1.22` | `min_track_len=120` (`+0.0016` over stem400_caps, `P=1.0000`) |
| `5_png_reeb_stem400_caps_widegap` | `[b12-oracle]` | `0.8320` | `0.0276` | `[0.7759, 0.8835]` | `3.27` | `0.99` | `1.24` | Wider dashed gap tolerance (`+0.0008`, `P=0.8091`) |
| `6_w1_reeb_stem400_caps` | `[b12-oracle]` | `0.8697` | `0.0228` | `[0.8238, 0.9120]` | `3.74` | `0.51` | `1.22` | 1px rasterized GT reference (`2.01s` median on `stem800`) |

- **Forensic breakthroughs:**
  1. `fde67e61` jumped from `0.6549` (`stem200`) to **`0.8194`** (`stem800`, `missed 0.5 -> 0.0`, `n_pred 19 -> 12`).
  2. `fe2dbcbc` has **`n_zones: 0`** (pure 96 dashed/gapped collinear arcs; `widegap` raised `0.7679 -> 0.7876`).
  3. `fecd1620` exposed a **172-cycle backward-matching bug** (`n_arcs=1133, n_matched=1104`, yet `n_sc_after_stitch=201`) caused by `dy = max(1.0, pb[1] - pa[1])` clamping negative `pb[1] - pa[1]` inside tall super-zones to `dy = +1.0`. Fixed via `if a == b or pb[1] - pa[1] < -2.0: continue`.


## Real `[b12-oracle]` Reeb Graph v6 Verification (`n=60` wells of `415`, `train_curves_b12.csv`)

Run: `adamppal/rogii-b12-reeb-v6` (`622.8s`, Kaggle CPU, unmodified official `metric.py`, `10,000x` well-level bootstrap, seed=`2026`). Source log: `work/kaggle_out/rogii-b12-reeb-v6/b12_reeb_v6_summary.txt`.

| Stage | Tag | Curve-PQ | Boot SE | 95% CI | Pairs/well | Missed/well | Spurious/well | Notes |
|---|---|---:|---:|---|---:|---:|---:|---|
| `0_png_reeb_v6_stem400_min120` | `[b12-oracle]` | `0.8441` | `0.0263` | `[0.7911, 0.8933]` | `3.29` | `0.97` | `0.96` | `dy_raw >= -2.0` fix eliminates cycles |
| `1_png_reeb_v6_stem800_min120` | `[b12-oracle]` | `0.8464` | `0.0262` | `[0.7935, 0.8954]` | `3.31` | `0.95` | `0.97` | `mean=3.27s`, `median=1.84s`, `max=12.94s/well` (`2.88x` faster than baseline) |
| `2_png_reeb_v6_stem1200_min120` | `[b12-oracle]` | **`0.8476`** | `0.0259` | `[0.7954, 0.8959]` | `3.36` | `0.89` | `1.00` | **`+0.2111` vs official baseline `0.6365`**; `mean=3.35s`, `median=1.87s`, `max=13.19s/well` |
| `3_png_reeb_v6_stem800_min120_widegap` | `[b12-oracle]` | `0.8475` | `0.0261` | `[0.7947, 0.8963]` | `3.31` | `0.95` | `0.95` | Dashed gap tolerance (`P=0.8810` vs stem800) |
| `4_w1_reeb_v6_stem800_min120` | `[b12-oracle]` | **`0.8867`** | `0.0205` | `[0.8444, 0.9250]` | `3.81` | `0.45` | `0.86` | 1px rasterized GT reference (`+0.0391` headroom over PNG `0.8476`) |

- **Zero backward cycles:** `Total backward cycles across all 60 wells (stem800): 0`.
- **10,000x paired well-level bootstrap (`[b12-oracle]`):**
  - `stem800 vs stem400`: `0.8441 -> 0.8464` (`delta=+0.0024, SE=0.0022, CI=[-0.0011, +0.0072], P=0.8728`)
  - `stem1200 vs stem800`: `0.8464 -> 0.8476` (`delta=+0.0012, SE=0.0016, CI=[-0.0018, +0.0043], P=0.7825`)
  - `widegap vs stem800`: `0.8464 -> 0.8475` (`delta=+0.0011, SE=0.0009, CI=[-0.0008, +0.0028], P=0.8810`)
- **Forensic recovery of all 3 formerly losing wells:**
  1. `fecd1620` (`32309x909, n_gt=9`): `0.3406` (`v4`) -> `0.4600` (`v5`) -> **`0.6279`** (`stem1200`, beating baseline `0.5230` by `+0.1049`; `n_cycles=0`, `n_sc=29`, `n_pred=13`).
  2. `fde67e61` (`15439x1720, n_gt=6`): `0.6175` (`v4`) -> **`0.8358`** (`stem1200`, beating baseline `0.7048`; `missed=0.0`, `n_pred=11`).
  3. `fe2dbcbc` (`71996x1275, n_gt=1`): `0.7679` -> **`0.7876`** (`widegap`, `n_zones=0`, `missed=0.0`).


## Real `[b12-oracle]` Reeb Graph v7 Pre-Thinning Experiment (`n=60` wells of `415`, `train_curves_b12.csv`)

Run: `adamppal/rogii-b12-reeb-v7-thin` (`590.4s`, Kaggle CPU, unmodified official `metric.py`, `10,000x` well-level bootstrap, seed=`2026`). Source log: `work/kaggle_out/rogii-b12-reeb-v7-thin/b12_reeb_v7_summary.txt`.

| Stage | Tag | Curve-PQ | Boot SE | 95% CI | Pairs/well | Missed/well | Spurious/well | Notes |
|---|---|---:|---:|---|---:|---:|---:|---|
| `0_png_v6_stem1200_wg` | `[b12-oracle]` | **`0.8488`** | `0.0257` | `[0.7971, 0.8968]` | `3.36` | `0.89` | `0.97` | **New all-time PNG best**, `+0.2123` vs official baseline `0.6365`, `mean=2.31s`, `median=1.33s/well`, `0` cycles |
| `1_png_skel_stem1200_wg_s3` | `[b12-oracle]` | `0.8340` | `0.0226` | `[0.7889, 0.8762]` | `3.56` | `0.70` | `1.03` | `delta=-0.0148` (`SE=0.0095`, `CI=[-0.0340, +0.0030]`, `P=0.0517`) vs raw |
| `2_png_skel_stem1200_wg_s6` | `[b12-oracle]` | `0.8377` | `0.0223` | `[0.7927, 0.8790]` | `3.55` | `0.70` | `0.97` | `delta=-0.0112` (`SE=0.0077`, `CI=[-0.0265, +0.0036]`, `P=0.0725`) vs raw |
| `3_w5_raw_stem1200_wg` | `[b12-oracle]` | `0.7845` | `0.0318` | `[0.7219, 0.8456]` | `2.82` | `1.43` | `1.12` | `+0.0224` over `v4` `w=5` (`0.7621`) |
| `4_w5_skel_stem1200_wg_s3` | `[b12-oracle]` | `0.6484` | `0.0350` | `[0.5775, 0.7151]` | `2.98` | `1.28` | `3.33` | `delta=-0.1361` (`SE=0.0361`, `CI=[-0.2111, -0.0693]`, `P=0.0000`) vs raw `w=5` |
| `5_w5_skel_stem1200_wg_s6` | `[b12-oracle]` | `0.7070` | `0.0313` | `[0.6422, 0.7653]` | `3.05` | `1.21` | `1.84` | `delta=-0.0774` (`SE=0.0292`, `CI=[-0.1386, -0.0248]`, `P=0.0017`) vs raw `w=5` |

- **Root cause & decision:**
  - Zhang-Suen / Lee `skeletonize` injects dense corner spurs and staircase branch points on quantized/thick turns (`fe2dbcbc` jumped `0 -> 235` zones; a synthetic single `w=5` jittered curve shattered into `141` endpoints / `5` fragments vs `1` clean track on raw Reeb) AND strips stroke width (`rw=0`), disabling `_runs_to_polyline_and_meta` wedge-skipping RGB protection.
  - **Decision:** Adopt `stem1200 + widegap` (`0.8488` PNG, `0` cycles, `median=1.33s/well`) as default; drop `pre_thin=True` from CNN inference/val sweeps and control stroke thickness directly via higher raw probability thresholds (`0.50`–`0.70`) on continuous `sigma=1.5` probability maps.


## Phase 1 Training Forensics: `rogii-train-v1-resnet34d` Timeout & 29x Target Speedup

- `adamppal/rogii-train-v1-resnet34d` (`2x T4`) trained Epochs 1–3 (`loss: 0.4718 -> 0.3379 -> 0.3364`) at `~12,000s` (`~3.3h`) per epoch and hit Kaggle's 12h timeout (`CANCEL_ACKNOWLEDGED`, `files: []`) during Epoch 4.
- **Root cause:** Inside `build_crop_targets_f16`, allocating/clearing a full `768x1792` `seg_canvas` and scanning 4 full-frame arrays per curve segment without clipping full-well polylines took `3,097 ms/crop` locally (`>90%` GPU idle time).
- **Fix (applied to `scripts/kaggle_train_v1_reeb.py` and `scripts/kaggle_train_v2_convnext.py`):**
  1. Pre-split curves once per well + vectorized bbox pre-filter + Liang-Barsky float clipping into crop bounds + direct clipped `cv2.line` rendering into `c2`/`s2` (`106 ms/crop` locally = **`29.1x` speedup** with exact `cm`/`jm` parity and `0.992` orientation correlation).
  2. 4-thread async chunk prefetching (`prefetch_exec` overlapping CPU sampling with GPU training) + `CROPS_PER_WELL=6` + `EMA(0.998)` + wall-clock safety guard (`MAX_TRAIN_S`).


## Phase 1 Training Run: `rogii-train-v1-reeb` (3 Epochs EMA Saved, Eval OOM Diagnosis)

- `adamppal/rogii-train-v1-reeb` (`2x T4`) trained 3 full epochs (`1,000` wells/ep x `6` crops = `18,000` crops, `EMA(0.998)`, V-flip/H-flip/RGB-perm augmentations) with `>99.5%` GPU utilization (`wait=12.0–15.8s/ep` vs `gpu=4591–4624s/ep`, `~1.29h/ep` — down from `3.3h/ep`):
  - Epoch 1/6: `loss=0.5053` (`4618.8s`)
  - Epoch 2/6: `loss=0.3604` (`4643.4s`)
  - Epoch 3/6: `loss=0.3426` (`4651.8s`)
  - Clean budget stop at `3.89h` saved intact `200.9 MB` checkpoint `resnet34d_v1_ema.pt` (`testzip() == None`, backed up to private Kaggle dataset `adamppal/rogii-v1-weights`).
- `b12` 80-well GPU probability inference finished in `1989.8s` (`33.2 min`, `~24.9s/well` with `2x` V-flip TTA); then Linux OOM killer (`Killed`) terminated the 3-worker `spawn` Pool because training state (`train_jobs`, optimizer/model tensors) remained in parent RAM alongside 3 heavy TIFF tracing workers.
- **Fix:** Decouple inference into clean `adamppal/rogii-infer-v1-reeb` (`processes=2, maxtasksperchild=4`, worker-side JSON formatting, `TILE_BATCH=4`, lean 12-config nested grid, built-in real neural spurious breakdown, `1x` vs `2x` V-flip TTA audit on `b12`, fast `1x` test inference).


## Real `[b12-oracle-unseen355]` Frozen Reeb Graph v7 Generalization Check (`n=355` unseen wells of `415`, `train_curves_b12.csv`)

Run: `adamppal/rogii-b12-reeb-v7-unseen355` (`2136.4s`, Kaggle CPU, unmodified official `metric.py`, `10,000x` well-level bootstrap, seed=`2026`). Source log: `work/kaggle_out/rogii-b12-reeb-v7-unseen355/b12_reeb_v7_unseen355_summary.txt`.

| Stage | Tag | Curve-PQ | Boot SE | 95% CI | Pairs/well | Missed/well | Spurious/well | Notes |
|---|---|---:|---:|---|---:|---:|---:|---|
| `0_png_baseline_rgb` | `[b12-oracle-unseen355]` | `0.6056` | `0.0141` | `[0.5779, 0.6333]` | `1.94` | `2.49` | `0.34` | Official baseline (`mean=6.19s`, `median=4.50s`, `max=25.69s`) |
| `1_png_reeb_v7_frozen` | `[b12-oracle-unseen355]` | **`0.8518`** | `0.0103` | `[0.8313, 0.8719]` | `3.45` | `0.97` | `0.88` | Frozen `stem1200 + widegap` (`mean=3.05s`, `median=1.55s`, `max=15.53s`, `0` cycles) |

- **10,000x paired well-level bootstrap (`[b12-oracle-unseen355]`):** `0.6056 -> 0.8518`, **`delta = +0.2462`** (`SE = 0.0105`, `CI = [+0.2256, +0.2669]`, **`P = 1.0000`**), **`wins/ties/losses = 339 / 2 / 14`** (95.5% wins), **`0` backward cycles** across all 355 unseen wells.
- **Generalization verdict vs 60-well dev oracle:** On the 60-well dev split, frozen v7 scored `0.8488` (baseline `0.6365`, `+0.2123`); on the 355 completely unseen `b12` wells, frozen v7 scored **`0.8518`** (baseline `0.6056`, `+0.2462`). Zero overfitting on PNG oracle extraction — note this remains a `[b12-oracle-unseen355]` upper bound on clean masks; real neural `[nested]` `[b12-oof]` performance was subsequently measured in `adamppal/rogii-infer-v1-reeb`.


## Real Neural `[nested]` `[b12-oof]` Phase 0 Benchmark: `resnet34d` v1 (3ep EMA) + Reeb v7 (`n=80` wells, `train_curves_b12.csv`)

Run: `adamppal/rogii-infer-v1-reeb` (`305.4 min`, `2x T4`, weights `resnet34d_v1_ema.pt` from `adamppal/rogii-v1-weights`, `1,000/1,000` test wells inferred cleanly, unmodified official `metric.py`, `10,000x` paired well-level bootstrap, seed=`2026`). Source: `work/kaggle_out/rogii-infer-v1-reeb/infer_v1_reeb_report.txt` & `rogii-infer-v1-reeb.log`.

- **Baseline on `resnet34d` `1x` prob (`thr=0.32`) `[b12-oof-apriori]`:** `curve_pq = 0.4203` (`SE = 0.0263`, `95% CI = [0.3698, 0.4721]`, `pairs/win = 1.97`, `missed/win = 3.04`, `spurious/win = 2.10`).

### Lean 12-Config Reeb Grid on Held-Out `b12` (`n=80`, `1x` prob, `stem1200 + wg2500 + caps`)

| Config `(hi, lo, thin)` | `min_conf` | Tag | `curve_pq` | `pairs/win` | `missed/win` | `spurious/win` |
|---|---:|---|---:|---:|---:|---:|
| `(0.36, 0.20, raw)` | `0.36` | `[b12-in-sample]` | `0.5425` | `3.04` | `1.97` | `4.22` |
| `(0.36, 0.20, raw)` | `0.50` | `[b12-oof-apriori]` | `0.5600` | `3.04` | `1.98` | `3.74` |
| `(0.36, 0.20, raw)` | `0.64` | `[b12-in-sample]` | **`0.5753`** | `2.98` | `2.03` | `3.14` |
| `(0.50, None, raw)` | `0.36` | `[b12-in-sample]` | `0.5488` | `3.24` | `1.77` | `4.86` |
| `(0.50, None, raw)` | `0.50` | `[b12-in-sample]` | `0.5488` | `3.24` | `1.77` | `4.86` |
| `(0.50, None, raw)` | `0.64` | `[b12-in-sample]` | `0.5564` | `3.24` | `1.77` | `4.61` |
| `(0.60, None, raw)` | `0.36` | `[b12-in-sample]` | `0.5347` | `3.22` | `1.79` | `5.35` |
| `(0.60, None, raw)` | `0.50` | `[b12-in-sample]` | `0.5347` | `3.22` | `1.79` | `5.35` |
| `(0.60, None, raw)` | `0.64` | `[b12-in-sample]` | `0.5348` | `3.22` | `1.79` | `5.34` |
| `(0.70, None, raw)` | `0.36` | `[b12-in-sample]` | `0.5013` | `3.15` | `1.86` | `6.40` |
| `(0.70, None, raw)` | `0.50` | `[b12-in-sample]` | `0.5013` | `3.15` | `1.86` | `6.40` |
| `(0.70, None, raw)` | `0.64` | `[b12-in-sample]` | `0.5013` | `3.15` | `1.86` | `6.40` |

- **Strict `[nested]` `[b12-oof]` (`40 -> 40`):** **`0.5753`** (`SE = 0.0272`, `95% CI = [0.5219, 0.6287]`, `pairs = 2.98`, `missed = 2.03`, `spurious = 3.14`; `for_A = for_B = ((0.36, 0.20, False), 0.64)`).
- **Paired `Reeb v7 vs Baseline` (same `resnet34d_v1_ema` `1x` prob):** `0.4203 -> 0.5753`, **`delta = +0.1550`** (`SE = 0.0218`, `95% CI = [+0.1140, +0.1986]`, **`P = 1.0000`**). Already `+0.1430` above host official baseline (`0.4323`).
- **`2x V-flip TTA vs 1x` paired audit (`b12`, at `min_conf = 0.64`):**
  - `(0.50, None)`: `0.5564 -> 0.5624`, **`delta = +0.0061`** (`SE = 0.0023`, `CI = [+0.0017, +0.0109]`, **`P = 0.9971`**)
  - `(0.60, None)`: `0.5348 -> 0.5418`, **`delta = +0.0070`** (`SE = 0.0018`, `CI = [+0.0035, +0.0106]`, **`P = 1.0000`**)
- **Real neural spurious breakdown (`80` wells | `gt=668` | `pred_in_zone=3330` | `matched=249` | `spurious=3081`):**
  - `spurious_fragment`: **`2,447 (79.4%)`**
  - `spurious_unannotated_ink`: `548 (17.8%)`
  - `spurious_bg_noise`: `75 (2.4%)`
  - `spurious_grid_line`: `11 (0.4%)`
- **Worst `b12` wells & diagnostic findings:**
  - Fragmentation dominates (`79.4%` of all spurious curves; worst wells `fb4c2baf`: `1 GT -> 238 pred, pq=0.0000`; `fff8a87b`: `1 GT -> 300 pred, pq=0.1446`; `f36cd50e`: `12 GT -> 113 pred, spurious=16.2/win, pq=0.2366`).
  - Raising single threshold (`0.50..0.70`) without hysteresis (`lo=0.20`) improved `pairs/win` (`2.98 -> 3.24`) and reduced `missed/win` (`2.03 -> 1.77`), but shattered curves across neural probability dips (`spurious 3.14 -> 6.40`).
  - At `(0.36, 0.20)`, score was still monotonically rising at the upper edge `min_conf=0.64` (`0.5425 -> 0.5600 -> 0.5753`), motivating Phase 1 fragmentation fixes (tile logit blending + hysteresis `(hi>=0.50, lo=0.20)` + `min_conf`/`min_track_len` + orientation-perpendicular Continuous Ridge NMS) and `v2` before Curve-Level Ranker for the `17.8%` unannotated ink.
  - **Local `b12_v1_pred_curves.csv` seam & length forensics (`4,145` full-well curves):** `298 / 8,290` (`3.59%`) endpoints land within `4 px` of `y % 640` hard tile seams (`2.55x` random `1.41%`), confirming hard-crop seams sever curves; median predicted curve arc is `14,529.4 px` (median `y`-span `3,459 px`), and `fff8a87b` hit the `MAX_CURVES = 300` cap (`n_pred=300`).
- **First Submission (`submission.csv.zip`):** Validated `1,000/1,000` non-empty wells (`0` empty, `0` nulls, `min/med/max_curves = 1 / 31.0 / 300`, `304 MB`, `testzip: None`); **Public LB score: `0.5802`** (`SubmissionStatus.COMPLETE`, `+0.0049` / `0.18 SE` vs local `[nested]` `[b12-oof]` `0.5753` -> tight CV/LB parity; `+0.16` over host baseline `~0.42`).


## Real Neural `[nested]` `[b12-fresh200-oof]` Phase 1 Ablation: Tile Blending, 2x Logit TTA, Orientation & Window Spurious Audit (`n=200` fresh wells, `train_curves_b12.csv`)

Run: `adamppal/rogii-phase1-b12-ablation` (`9250.4s` / `154.2 min`, `2x T4`, weights `resnet34d_v1_ema.pt` from `adamppal/rogii-v1-weights`, `n=200` fresh unseen `b12` wells strictly disjoint from the `80` Phase 0 wells, unmodified official `metric.py`, `10,000x` well-level bootstrap, seed=`2026`). Source: `work/kaggle_out/rogii-phase1-b12-ablation/phase1_b12_ablation_report.txt` & `rogii-phase1-b12-ablation.log`.

### 1. Parameter-Free & `MAX_CURVES=300` Ranking Ablations (`(0.36, 0.20) @ min_conf=0.64`, `train_curves_b12.csv` / `curve_pq`)

| Stage | Tag | `curve_pq` | Boot SE | 95% CI | `pairs/win` | `missed/win` | `spurious/win` | `seam_y%640` | `over300` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `A0_hard1x` | `[b12-fresh200-oof]` | `0.6085` | `0.0181` | `[0.5732, 0.6440]` | `2.69` | `1.67` | `2.39` | `3.88%` | `1` |
| `A0_hard1x_linrank` | `[b12-fresh200-oof]` | `0.6085` | `0.0186` | `[0.5723, 0.6454]` | `2.69` | `1.67` | `2.40` | `same` | `1` |
| `A1_blend1x` | `[b12-fresh200-oof]` | `0.6094` | `0.0183` | `[0.5732, 0.6453]` | `2.68` | `1.68` | `2.37` | `3.70%` | `-` |
| `A2_blend2x` | `[b12-fresh200-oof]` | **`0.6164`** | `0.0186` | `[0.5797, 0.6522]` | `2.69` | `1.68` | `2.27` | `3.74%` | `1` |
| `A2_blend2x_linrank` | `[b12-fresh200-oof]` | `0.6164` | `0.0182` | `[0.5795, 0.6510]` | `2.69` | `1.68` | `2.27` | `same` | `1` |

- **10,000x paired well-level bootstrap (`[b12-fresh200-oof]`, `train_curves_b12.csv` / `curve_pq`):**
  - `A1_blend1x vs A0_hard1x` (tile logit blend): `0.6085 -> 0.6094`, `delta = +0.0008` (`SE = 0.0008`, `CI = [-0.0008, +0.0023]`, `P = 0.8502`) — below `+0.002` & `P > 0.95` gate on its own.
  - `A2_blend2x vs A1_blend1x` (2x active logit TTA): `0.6094 -> 0.6164`, **`delta = +0.0071`** (`SE = 0.0026`, `CI = [+0.0022, +0.0123]`, **`P = 0.9979`**) — accepted.
  - `A2_blend2x vs A0_hard1x` (blend + 2x logit TTA): `0.6085 -> 0.6164`, **`delta = +0.0079`** (`SE = 0.0025`, `CI = [+0.0031, +0.0130]`, **`P = 0.9997`**) — accepted.
  - `Linear rank (A0_lin vs A0_log)`: `0.6085 -> 0.6085`, `delta = -0.0000` (`SE = 0.0000`, `CI = [-0.0001, +0.0000]`, `P = 0.2999`).
  - `Linear rank (A2_lin vs A2_log)`: `0.6164 -> 0.6164`, `delta = -0.0000` (`SE = 0.0000`, `CI = [-0.0000, +0.0000]`, `P = 0.3219`).

### 2. GT Orientation Head `(cos 2*theta, sin 2*theta)` & Centerline Prob Audit (`[b12-fresh200-oof]`, `n=27,143,847` non-junction GT pixels)

- `ALL non-junc GT`: `mean = 12.17°`, `med = 4.23°`, `p75 = 13.72°`, `p90 = 36.11°`, `<15° = 76.7%`, `<30° = 87.2%`.
- `Near-vertical (<45°)`: `n = 11,130,141`, `mean = 19.06°`, `med = 9.98°`, `p75 = 26.84°`, `p90 = 51.59°`, `<15° = 61.2%`, `<30° = 77.4%`.
- `Near-horiz jumping (>45°)`: `n = 16,013,706`, `mean = 7.38°`, `med = 2.65°`, `p75 = 6.97°`, `p90 = 18.85°`, `<15° = 87.4%`, `<30° = 94.1%`.
- `GT centerline p1x prob`: `n = 27,143,847`, `p10 = 0.546`, `p25 = 0.735`, `med = 0.838`, `frac<0.20 = 3.7%`, `frac<0.36 = 5.3%`, `frac<0.50 = 8.3%`.

### 3. Window-Level (`1,600 px`) Spurious Breakdown (`[b12-fresh200-oof]`, `16,112` windows, `42,765` GT curves)

- **`A0_hard1x` (`pred = 42,761`, `matched = 24,427`, `spurious = 18,334`):**
  - `frag_of_matched_gt`: `6,591 (35.9%)`
  - `frag_of_unmatched_gt`: `6,630 (36.2%)` (total fragmentation: **`72.1%`**)
  - `unannotated_ink`: `3,689 (20.1%)`
  - `bg_noise`: `908 (5.0%)`
  - `grid_line`: `516 (2.8%)`
- **`A2_blend2x` (`pred = 42,407`, `matched = 24,397`, `spurious = 18,010`):**
  - `frag_of_matched_gt`: `6,584 (36.6%)`
  - `frag_of_unmatched_gt`: `6,472 (35.9%)` (total fragmentation: **`72.5%`**)
  - `unannotated_ink`: `3,688 (20.5%)`
  - `bg_noise`: `769 (4.3%)`
  - `grid_line`: `497 (2.8%)`

### 4. Lean 4x4 Hysteresis Grid on `A2_blend2x` (`conf*arc` rank, `train_curves_b12.csv` / `curve_pq`)

| `(hi, lo)` | `min_conf` | Tag | `curve_pq` | `pairs/win` | `missed/win` | `spurious/win` |
|---|---:|---|---:|---:|---:|---:|
| `(0.36, 0.20)` | `0.50` | `[b12-in-sample]` | `0.6043` | `2.75` | `1.61` | `2.76` |
| `(0.36, 0.20)` | `0.64` | `[b12-oof-apriori]` | `0.6164` | `2.69` | `1.68` | `2.27` |
| `(0.36, 0.20)` | `0.72` | `[b12-in-sample]` | `0.6202` | `2.57` | `1.79` | `1.78` |
| `(0.36, 0.20)` | `0.78` | `[b12-in-sample]` | `0.5683` | `2.18` | `2.19` | `1.08` |
| `(0.50, 0.20)` | `0.50` | `[b12-in-sample]` | `0.6043` | `2.76` | `1.61` | `2.79` |
| `(0.50, 0.20)` | `0.64` | `[b12-in-sample]` | `0.6158` | `2.69` | `1.67` | `2.29` |
| `(0.50, 0.20)` | `0.72` | `[b12-in-sample]` | `0.6212` | `2.57` | `1.79` | `1.76` |
| `(0.50, 0.20)` | `0.78` | `[b12-in-sample]` | `0.5677` | `2.17` | `2.19` | `1.08` |
| `(0.60, 0.20)` | `0.50` | `[b12-in-sample]` | `0.6039` | `2.76` | `1.61` | `2.80` |
| `(0.60, 0.20)` | `0.64` | `[b12-in-sample]` | `0.6160` | `2.69` | `1.67` | `2.30` |
| `(0.60, 0.20)` | `0.72` | `[b12-in-sample]` | `0.6207` | `2.57` | `1.79` | `1.76` |
| `(0.60, 0.20)` | `0.78` | `[b12-in-sample]` | `0.5691` | `2.17` | `2.19` | `1.08` |
| `(0.50, 0.30)` | `0.50` | `[b12-in-sample]` | `0.6044` | `2.84` | `1.52` | `3.26` |
| `(0.50, 0.30)` | `0.64` | `[b12-in-sample]` | `0.6229` | `2.79` | `1.58` | `2.65` |
| `(0.50, 0.30)` | `0.72` | `[b12-in-sample]` | **`0.6339`** | `2.72` | `1.65` | `2.12` |
| `(0.50, 0.30)` | `0.78` | `[b12-in-sample]` | `0.6189` | `2.44` | `1.92` | `1.41` |

- **Strict `[nested]` (`100 -> 100`) `[b12-fresh200-oof]` (`train_curves_b12.csv` / `curve_pq`):** **`0.6339`** (`SE = 0.0181`, `95% CI = [0.5991, 0.6692]`, `pairs/win = 2.72`, `missed/win = 1.65`, `spurious/win = 2.12`; both halves selected `((0.50, 0.30), 0.72)`).
  - `Nested Grid vs A0_hard1x` (`n=200`): `0.6085 -> 0.6339`, **`delta = +0.0253`** (`SE = 0.0043`, `CI = [+0.0171, +0.0341]`, **`P = 1.0000`**).
  - `Nested Grid vs A2_blend2x` (`n=200`): `0.6164 -> 0.6339`, **`delta = +0.0174`** (`SE = 0.0040`, `CI = [+0.0096, +0.0253]`, **`P = 1.0000`**).


## Real Neural `[nested]` `[b12-dev280-nested]` Phase 2a Full 6-Epoch `resnet34d` (`b01..b10`, `n=280` dev wells, `train_curves_b12.csv`)

Run: Google Colab `NVIDIA A100-SXM4-40GB` (`39.5 GB` VRAM), `6.28 h` training (`4,987` wells across `b01..b10`, `b11` & `b12` strictly excluded, `44,868` optimizer steps, `6` crops/well/epoch = `~179.5k` crops) + `55.6 min` `blend2x` + Reeb v7 evaluation (`seed=2026`, unmodified official `metric.py`, `holdout135` strictly untouched). Final EMA weights: `resnet34d_b01_b10_ema.pt` (`sha256=87af2f3f89ad2cfe2e487aab21ce228d64d0c0bd510554f3b19dd551c656ce8e`, `ema_vs_raw_max_diff=0.000475`). Sources: `work/colab_a100_resnet34d_full/eval_dev280_report.txt` & `work/colab_a100_resnet34d_full/train_summary.txt`.

### 1. 6-Epoch Training Progression (`b01..b10`, `OneCycleLR`)
- Epoch 1/6: `loss = 0.3968`, `lr = 7.89e-04`, `62.9 min`, `ema_vs_raw_max_diff = 0.143459`
- Epoch 2/6: `loss = 0.3293`, `lr = 6.75e-04`, `62.7 min`, `ema_vs_raw_max_diff = 0.118558`
- Epoch 3/6: `loss = 0.3153`, `lr = 4.70e-04`, `62.8 min`, `ema_vs_raw_max_diff = 0.164953`
- Epoch 4/6: `loss = 0.3046`, `lr = 2.42e-04`, `63.0 min`, `ema_vs_raw_max_diff = 0.037048`
- Epoch 5/6: `loss = 0.2952`, `lr = 6.60e-05`, `62.9 min`, `ema_vs_raw_max_diff = 0.007270`
- Epoch 6/6: `loss = 0.2910`, `lr = 3.55e-09`, `62.5 min`, `ema_vs_raw_max_diff = 0.000475`

### 2. GT Orientation Head `(cos 2*theta, sin 2*theta)` & Centerline Prob Audit (`[b12-dev280-nested]`, `n=40,153,156` non-junction GT pixels)
- `ALL non-junc GT`: `mean = 11.90°`, `med = 3.93°`, `p75 = 13.22°`, `p90 = 35.79°`, `<15° = 77.3%`, `<30° = 87.6%`.
- `Near-vertical (<45°)`: `n = 16,196,828`, `mean = 19.34°`, `med = 9.81°`, `p75 = 27.24°`, `p90 = 54.86°`, `<15° = 61.2%`, `<30° = 77.0%`. *(Unchanged vs 3ep v1 `19.06°` -> do NOT use orientation-head Ridge NMS on near-vertical curves.)*
- `Near-horiz jumping (>45°)`: `n = 23,956,328`, `mean = 6.87°`, `med = 2.34°`, `p75 = 6.65°`, `p90 = 17.65°`, `<15° = 88.2%`, `<30° = 94.7%`.
- `GT centerline p2x prob`: `p10 = 0.551`, `p25 = 0.753`, `med = 0.857`, `frac<0.20 = 3.3%`, `frac<0.36 = 5.2%`, `frac<0.50 = 8.3%`.

### 3. `7x5` Hysteresis Grid & Strict `[nested]` (`140 -> 140`, stratified `40/100`) on `blend2x` (`train_curves_b12.csv` / `curve_pq`)

| `(hi, lo)` | Best `min_conf` | Tag | `curve_pq` | `pairs/win` | `missed/win` | `spurious/win` | Notes |
|---|---:|---|---:|---:|---:|---:|---|
| `(0.36, 0.20)` | `0.60` | `[b12-in-sample]` | `0.6674` | `2.82` | `1.73` | `1.82` | `(0.36, 0.20)@0.68 = 0.6660` |
| `(0.45, 0.25)` | `0.68` | `[b12-in-sample]` | `0.6793` | `2.85` | `1.70` | `1.61` | |
| `(0.50, 0.30)` | `0.68` | `[b12-in-sample]` | `0.6883` | `2.93` | `1.62` | `1.69` | `(0.50, 0.30)@0.74 = 0.6874` |
| `(0.55, 0.35)` | `0.74` | `[b12-in-sample]` | `0.6945` | `2.94` | `1.61` | `1.51` | |
| `(0.60, 0.35)` | `0.74` | `[b12-in-sample]` | `0.6951` | `2.94` | `1.60` | `1.51` | |
| `(0.60, 0.42)` | `0.74` | `[b12-in-sample]` | `0.7008` | `3.03` | `1.52` | `1.65` | |
| **`(0.65, 0.42)`** | **`0.74`** | `[b12-in-sample]` | **`0.7030`** | `3.04` | `1.51` | `1.63` | Upper grid edge (`hi=0.65, lo=0.42`) |

- **Strict `[nested]` (`140 -> 140`, stratified `40/100`) `[b12-dev280-nested]` (`train_curves_b12.csv` / `curve_pq`):** **`0.7030`** (`SE = 0.0148`, `95% CI = [0.6733, 0.7318]`, `pairs = 3.04`, `missed = 1.51`, `spurious = 1.63`; `for_A = for_B = full = ((0.65, 0.42), 0.74)`).
  - `Nested vs (0.36, 0.20)@0.68` (`n=280`): `0.6660 -> 0.7030`, **`delta = +0.0370`** (`SE = 0.0050`, `CI = [+0.0273, +0.0469]`, **`P = 1.0000`**).
  - `Nested vs (0.50, 0.30)@0.74` (`n=280`): `0.6874 -> 0.7030`, **`delta = +0.0156`** (`SE = 0.0035`, `CI = [+0.0091, +0.0228]`, **`P = 1.0000`**).
  - **`EDGE_WARNING`:** `hi=0.65`, `lo=0.42` sit on the upper grid boundary (`min_conf=0.74` is strictly interior: `0.6898 -> 0.6970 -> 0.7030 -> 0.6925 -> 0.6039`). Sharper 6-epoch calibration warrants checking `hi >= 0.70, lo >= 0.48`.

### 4. [SUPERSEDED by Phase 3a exact y=0 audit] Window-Level (`1,600 px`) Spurious Breakdown at `((0.65, 0.42), 0.74)` (`[b12-dev280-nested]`, `23,269` windows, `61,870` GT curves, `57,201` pred, `38,192` matched, `19,009` spurious)
- *(Caveat: this helper stepped `wy0 = zy0` per zone rectangle rather than `ya = floor(zy0 / 1600) * 1600` globally across `zone`; official `curve_pq` scores above all used unmodified `metric.py`. Will be superseded by exact `y=0`-aligned neural `prob2x` forensics in Phase 3.)*
- `frag_of_matched_gt`: `7,828 (41.2%)`
- `frag_of_unmatched_gt`: `7,588 (39.9%)` (total fragmentation: **`81.1%`**)
- `unannotated_ink`: `2,834 (14.9%)` (down from `20.5%` on 3ep v1)
- `grid_line`: `521 (2.7%)`
- `bg_noise`: `238 (1.3%)`


## Phase 2c Metric Slot-Recycling Verification & PNG Oracle Forensics (`adamppal/rogii-phase2c-png-oracle-audit`)

Run: `adamppal/rogii-phase2c-png-oracle-audit` (`32.5 min`, Kaggle CPU, `0 GPU quota`, unmodified official `metric.py` compiled with `libmetric_native.so`, `10,000x` well-level bootstrap, `seed=2026`). Source log: `work/kaggle_out/rogii-phase2c-png-oracle-audit/phase2c_png_oracle_report.txt`.

### 1. Official `metric.py` Verification on All `415` Real `b12` GT Wells (`[b12-oracle-415]`, `train_curves_b12.csv` / `curve_pq`)
- Recycled GT slots across `y = 1600*k` boundaries (`perm_seed=2026`, random per-window ID permutation packed via `None`): **`min=1, median=4.0, p95=22.0, max=26`** (vs `MAX_CURVES=300`).
- `0_gt_identity` `[b12-oracle-415]`: `curve_pq=1.000000` | `total_pts=21,124,363` (`-0.0%`)
- `1_gt_slot_recycled_perm` `[b12-oracle-415]`: **`curve_pq=0.999993`** | `total_pts=21,247,407` (`+0.6%`)
- `2_gt_dp_0.3px` `[b12-oracle-415]`: **`curve_pq=0.999998`** | `total_pts=21,094,261` (`-0.1%`)
- `3_gt_dp_0.5px` `[b12-oracle-415]`: **`curve_pq=0.999995`** | `total_pts=20,942,059` (`-0.9%`)
- `4_gt_dp_1.0px` `[b12-oracle-415]`: **`curve_pq=0.999960`** | `total_pts=12,353,164` (**`-41.5%`**)

### 2A. Exact `y=0`-Aligned `1,600 px` Window Forensics on `P0_reeb_v7` PNG (`n=210` wells, `[b12-oracle-210]`, `train_curves_b12.csv`)
- Metric parity verified: `max |local_pq - official_metric_pq| = 0.000000` on both `dev60` and `unseen150`.
- `windows=7,267` | `pooled_gt=35,291 (4.86/win, per_well=4.32/win)` | `pred=33,153 (4.56/win)` | `matched=25,625 (3.53/win, per_well=3.38/win)` | `missed=9,666` | `spurious=7,528`.
- **Shared-stem prevalence:** `atomic_arcs=216,546` | **`shared_stems (>=2 GTs @ >=30% cov) = 82,314 (38.01%)`**.
- **Fragment endpoint GT slope:** `vert (|dx/dy|<=1) = 4,279 (73.5%)` | `horiz_or_osc (|dx/dy|>1) = 1,544 (26.5%)`.
- **Disjoint `missed` breakdown (`total=9,666`, `info_small_gt<150px=111`):**
  - **`1_stolen_in_assign`**: `5,197 (53.8%)` | `per_well=0.501/win` | `denom_cost=2,598` *(one pred achieves `F>=0.5` on `>=2` GTs / shared stems without cloning)*
  - `4a_merged_matched_gt`: `2,726 (28.2%)` | `per_well=0.271/win` | `denom_cost=1,363`
  - `4b_merged_unmatched`: `1,221 (12.6%)` | `per_well=0.121/win` | `denom_cost=610` *(total merged: `40.8%`)*
  - `5_lost_in_extractor`: `367 (3.8%)` | `per_well=0.032/win` | `denom_cost=184`
  - `2_frag_linkable`: `121 (1.3%)` | `3_frag_short`: `34 (0.4%)` | `6_offset_or_other`: `0 (0.0%)`
- **Disjoint `spurious` breakdown (`total=7,528`):**
  - **`mixed_multi_gt`**: `3,836 (51.0%)` | `per_well=0.361/win` | `denom_cost=1,918` *(crossing swaps / merged chimeras)*
  - `dup_of_matched_gt`: `2,058 (27.3%)` | `per_well=0.303/win` | `denom_cost=1,029`
  - `frag_of_unmatched_gt`: `1,597 (21.2%)` | `per_well=0.187/win` | `denom_cost=798`
  - `other_spurious`: `37 (0.5%)` | `per_well=0.014/win` | `denom_cost=18`

### 2B. PNG Stages & Oracle Ceilings (`dev60` `[b12-oracle]` & `unseen150` `[b12-oracle-unseen150]`, `train_curves_b12.csv` / `curve_pq`)

| Stage | `dev60` `[b12-oracle]` | `delta vs P0` (`dev60`) | `unseen150` `[b12-oracle-unseen150]` | `delta vs P0` (`unseen150`, `P`) | Notes |
|---|---:|---:|---:|---:|---|
| `P0_reeb_v7` | `0.8489` | ref | **`0.8630`** | ref | `pairs/w=3.39, missed/w=0.96, spur/w=0.83` (`unseen150`) |
| `P1_gentle_absorb` | `0.8395` | `-0.0094` (`P=0.0049`) | `0.8621` | `-0.0009` (`P=0.3034`) | `absorb=4, stub=1, min65` adds spurious stubs |
| `P2_stage2_v8_null` | `0.8442` | `-0.0047` (`P=0.0003`) | `0.8570` | `-0.0060` (`P=0.0000`) | Looser tangent/wrap gates without `prob` evidence hurt |
| `P3a_win_dedup_drop` | `0.8459` | `-0.0030` (`P=0.0441`) | `0.8572` | `-0.0058` (`P=0.0008`) | Unguarded `<=2.8px` drop deleted close parallel GTs (`missed 0.96->1.04`) |
| `P3b_win_dedup_merge` | `0.8460` | `-0.0029` (`P=0.0568`) | `0.8572` | `-0.0057` (`P=0.0016`) | Color-aware merge still suffered from missing `count_head < 1.5` guard |
| `P4_win_dedup_cont` | `0.8472` | `-0.0017` (`P=0.1938`) | `0.8579` | `-0.0051` (`P=0.0040`) | Intra-window cont slightly helped P3b (`+0.0007..0.0012`) |
| **`OL1_zone_oracle`** | **`0.8821`** | **`+0.0332`** (`P=1.0000`) | **`0.8862`** | **`+0.0232`** (`P=1.0000`) | Zone junction matching alone (`spur/w 0.83->0.52`, `missed 0.96->0.89`) |
| `OL12_win_link_oracle` *(proto bug)* | `0.8202` | `-0.0287` (`P=0.0202`) | `0.8278` | `-0.0351` (`P=0.0002`) | Prototype omitted `_zone_bridge_pts` & used `cov>=0.30` without `purity>=0.60` |
| **`R_win_oracle`** | **`0.8877`** | **`+0.0389`** (`P=1.0000`) | **`0.8954`** | **`+0.0325`** (`P=1.0000`) | Upper bound of `(curve, window)` selection (`spur/w -> 0.00`) |
| `OL12_plus_R_win` *(proto bug)* | `0.8532` | `+0.0043` (`P=0.6372`) | `0.8532` | `-0.0098` (`P=0.1361`) | Depressed by same prototype `OL12` purity/zone-bridge bug |


## Phase 2b Kaggle `2x T4` Ablation on `b12 dev280` (`adamppal/rogii-phase2b-b12-ablation`)

Run: `adamppal/rogii-phase2b-b12-ablation` (`336.6 min`, Kaggle `2x T4` GPU, 6-epoch EMA `resnet34d_b01_b10_ema.pt` `sha256=87af2f3f89ad...`, unmodified official `metric.py` compiled with `libmetric_native.so`, `10,000x` paired bootstrap, `seed=2026`, `holdout135` untouched). Source: `work/kaggle_out/rogii-phase2b-b12-ablation/phase2b_b12_ablation_report.txt`.

### 1. Stage Results (`dev280`, Strict `[nested]` `140 -> 140`, `train_curves_b12.csv` / `curve_pq`)

| Stage | Description | `[nested]` `curve_pq` | SE / 95% CI | `pairs/w` | `missed/w` | `spurious/w` | `for_A` / `for_B` / Grid Status | Verdict |
|---|---|---:|---|---:|---:|---:|---|---|
| **`B0_v7_ref`** | Reeb v7 at `(0.65,0.42)@0.74` (`[b12-oof-apriori]`) | **`0.7030`** | `0.0148` `[0.6732, 0.7318]` | `3.04` | `1.51` | `1.63` | `(0.65,0.42)@0.74` / same | **KEEP WINNER** |
| `B1_v7_upper` | Expanded grid `(0.60..0.82, 0.38..0.58)` | `0.7016` | `0.0147` `[0.6726, 0.7302]` | `3.07` | `1.47` | `1.72` | `A=(0.78,0.55)@0.78`, `B=(0.65,0.42)@0.74` (`GRID_INTERIOR_OK`) | Reject (`-0.0014`, `P=0.2417`; `(0.78,0.55)@0.78 = 0.7041` in-sample) |
| `B2_ridge2d_v7` | Hard 2D H/V ridge gate + Reeb v7 | `0.6605` | `0.0136` `[0.6337, 0.6872]` | `3.16` | `1.38` | `1.82` | `(0.78,0.48)@0.78` (`EDGE_WARNING`) | **Reject** (`-0.0411` vs `B1`, `P=0.0000`) |
| `B3_v8_linker` | Heuristic Linker v8 (prob-bridge + interp + loose wrap) | `0.6895` | `0.0146` `[0.6609, 0.7183]` | `3.05` | `1.50` | `1.84` | `A=(0.75,0.52)@0.78`, `B=(0.65,0.42)@0.74` (`GRID_INTERIOR_OK`) | **Reject** (`-0.0135` vs `B0`, `P=0.0000`; `0.6937` at `(0.65,0.42)@0.74`) |
| `B4_ridge2d_v8` | Hard 2D ridge + Linker v8 | `0.6519` | `0.0138` `[0.6251, 0.6797]` | `3.15` | `1.40` | `1.98` | `(0.78,0.48)@0.78` (`EDGE_WARNING`) | **Reject** (`-0.0497` vs `B1`, `P=0.0000`) |

### 2. [SUPERSEDED by Phase 3a exact y=0 audit] Window-Level Spurious Diagnostics (`23,269` windows, `61,870` GT) & Diagnostic Takeaways
- `B0 ((0.65,0.42), 0.74)`: `matched=38,200`, `spurious=18,987` (`frag_matched=7,843 [41.3%]`, `frag_unmatched=7,556 [39.8%]`, `unannot=2,830 [14.9%]`, `grid=522 [2.7%]`, `bg=236 [1.2%]`).
- `B1 ((0.78,0.55), 0.78)`: `matched=39,559` (`+1,359`), `spurious=20,735` (`frag_matched=8,897`, `frag_unmatched=8,355`, `unannot=2,894`) -> raising global thresholds thins parallel merges (`+pairs`) but fractures faint curves equally (`+spurious`), confirming binary thresholds hit a Pareto wall on `sigma_c=1.5`.
- `B2 ((0.78,0.48), 0.78)`: `matched=41,160` (`+2,960` vs `B0`!), **but** `spurious=22,698` (`frag_unmatched` surged `7,556 -> 10,681 [47.1%]`) because hard morphological zeroing breaks diagonal turns -> motivates continuous subpixel multi-peak splitting + smooth `v2` `inter_curve_valley` instead of hard ridge gating.
- `B3 ((0.65,0.42), 0.74)`: `matched=38,102`, `spurious=20,624` (`-0.0093` vs `B0`, `P=0.0000`) -> uncalibrated loose `mean_p>=0.14` bridge interpolation and greedy wrap links add chimeras/noise fragments (`+1,637` spurious). Keep `B0 (0.65, 0.42) @ 0.74` for 6-epoch Public LB verification.


## Phase 2a 6-Epoch `resnet34d` Public LB Calibration Submission (`adamppal/rogii-sub-v1-6ep-b0`)

Run: `adamppal/rogii-sub-v1-6ep-b0` (`310.7 min` / `5.18 h` = `18.6 s/well` on `2x T4`, LPT `H*W` descending queue, 6-epoch EMA `resnet34d_b01_b10_ema.pt` `sha256=87af2f3f89ad...`, frozen `B0_v7_ref` `(0.65, 0.42) @ 0.74` `blend2x`, `linear_rank=True`). Source log: `work/kaggle_out/rogii-sub-v1-6ep-b0/rogii-sub-v1-6ep-b0.log`.

- **Submission integrity:** `1,000/1,000` test rows (`999/1,000` non-empty, `min/med/max_curves = 0 / 20.0 / 300`, `301.8 MB`, `sha256 = 54b9c902530eed47dbf9d87df6b5e6c0d0987fb230751c2b9b8f671b271f2b49`, `testzip() == None`, `total_pts = 92,566,132`).
- **Live Public LB score (`SubmissionStatus.COMPLETE`):** **`0.7040`** vs **`0.7030`** `[b12-dev280-nested]` (`train_curves_b12.csv` / `curve_pq`) — **`+0.0010` (`0.07 SE`) CV/LB parity** and **`+0.1238`** over Phase 0 3-epoch submission (`0.5802`).


## Phase 3a Exact `prob2x` Neural Diagnostic & Clean Oracle Ceilings (`adamppal/rogii-phase3a-prob2x-oracles`)

Run: `adamppal/rogii-phase3a-prob2x-oracles` (`221.7 min`, `2x T4`, `n=280` `dev280`, `holdout135` strictly locked/untouched, 6-epoch EMA `resnet34d_b01_b10_ema.pt` `sha256=87af2f3f89ad...`, unmodified official `metric.py` compiled with `libmetric_native.so`, `10,000x` paired bootstrap, `seed=2026`). Source: `work/kaggle_out/rogii-phase3a-prob2x-oracles/phase3a_prob2x_oracles_report.txt`.
- **Metric Parity Assert:** `max |local_pq - official_metric_pq| = 0.000000` across all `280` wells (`y=0`-aligned `1600px` windows).

### 1. Clean Oracle Ladder & Gap Decomposition (`b12-dev280`, `train_curves_b12.csv` / `curve_pq`)

| Stage | Tag | `curve_pq` | Boot SE | 95% CI | `pairs/w` | `missed/w` | `spurious/w` | Notes |
|---|---|---:|---:|---|---:|---:|---:|---|
| `B0_1x` | `[b12-dev280-oof]` | `0.6954` | `0.0150` | `[0.6654, 0.7244]` | `3.03` | `1.52` | `1.69` | Single-pass `blend1x` |
| `B0_2x` | `[b12-dev280-nested]` | `0.7029` | `0.0147` | `[0.6739, 0.7317]` | `3.04` | `1.51` | `1.64` | `+0.0076` V-flip TTA (`P=0.9999`) |
| `O_r_win_B0` | `[b12-dev280-oracle]` | `0.7862` | `0.0131` | `[0.7601, 0.8113]` | `3.03` | `1.51` | `0.00` | Window selection on `B0_2x` (`+0.0833`) |
| `O_ranker_global_all` | `[b12-dev280-oracle]` | `0.7416` | `0.0138` | `[0.7145, 0.7681]` | `3.10` | `1.45` | `0.98` | Curve-level selection (`min_conf=0`) |
| `O_ranker_win_all` | `[b12-dev280-oracle]` | `0.7937` | `0.0128` | `[0.7683, 0.8192]` | `3.10` | `1.45` | `0.00` | `+0.0521` vs global ranker (`P=1.0000`) |
| `O_linker_1to1_042` | `[b12-dev280-oracle]` | `0.7436` | `0.0159` | `[0.7123, 0.7742]` | `3.04` | `1.50` | `1.78` | `+0.0407` vs `B0_2x` (GT edge identity oracle; only `min_conf=0.74` nested) |
| **`O_linker_mult_042`** | `[b12-dev280-oracle]` | **`0.7985`** | `0.0134` | `[0.7711, 0.8243]` | `3.76` | `0.79` | `1.58` | **`+0.0956` vs `B0_2x`**, **`+0.0549` from `I4`** (GT edge identity oracle; only `min_conf=0.74` nested) |
| `O_both_1to1_042` | `[b12-dev280-oracle]` | `0.8181` | `0.0130` | `[0.7921, 0.8431]` | `3.08` | `1.46` | `0.00` | Clean 1-to-1 Reeb arcs + window ranker |
| **`O_both_mult_042`** | `[b12-dev280-oracle]` | **`0.8694`** | `0.0106` | `[0.8478, 0.8893]` | `3.81` | `0.74` | `0.00` | **`+0.0513` from `I4` stem duplication (`P=1.0000`)** |
| `O_both_mult_025` | `[b12-dev280-oracle]` | `0.8391` | `0.0124` | `[0.8143, 0.8625]` | `3.37` | `1.18` | `0.00` | `-0.0302` vs `042` (`P=0.0000`, wider blobs merge close curves) |
| **`O_mask_hyst042`** | `[b12-dev280-oracle]` | **`0.9657`** | `0.0075` | `[0.9498, 0.9787]` | `4.46` | `0.09` | `0.03` | **`+0.0963` over `O_both_mult_042`** (mask recall headroom; binary blob merge loss) |
| `O_mask_p30` | `[b12-dev280-oracle]` | `0.9710` | `0.0073` | `[0.9554, 0.9838]` | `4.48` | `0.07` | `0.02` | `+0.0053` vs `O_mask_hyst042` (`P=1.0000`) |
| `O_mask_p20` | `[b12-dev280-oracle]` | `0.9742` | `0.0072` | `[0.9587, 0.9868]` | `4.49` | `0.06` | `0.02` | `+0.0031` vs `O_mask_p30` (`P=1.0000`) |

### 2. Exact `y=0` Window Forensics & GT Hole Census (`B0_2x`, `n=280`, `10,201` windows)
- **Window geometry:** `pooled_gt = 52,016 (5.10/w, per_well = 4.55/w)` | `pred = 48,653 (4.77/w)` | `matched = 33,357 (3.27/w)` | `missed = 18,659` | `spurious = 15,296`.
  - `single_GT_windows (n_g=1)`: `1,801 (17.7%)` | `mean_PQ = 0.8073` | `mean_spurious = 0.46/win`.
  - `multi_GT_windows (n_g>=2)`: `8,400 (82.3%)` | `mean_PQ = 0.6854` | `mean_spurious = 1.72/win`.
- **Shared stems (`>=2` GTs @ `purity >= 0.70`):** `109,996 / 498,394 (22.07%)` atomic arcs at `lo=0.42` (`14.92%` at `lo=0.25`).
- **Matched-pair quality (`n=33,357`):** `F1 mean = 0.9027` (`p10=0.6231, p25=0.8492, p50=0.9907, p75=1.0000`); `Prec mean = 0.9208`; `Rec mean = 0.8965`. Hypothetical `PQ_if_matched_F1=1.0`: `0.7029 -> 0.7570` (`+0.0541` numerator deficit).
- **Disjoint 7-bucket `missed` waterfall (`total = 18,659`, `info_short_gt<120px = 208`):**
  1. `1_neural_fn`: `363 (1.9%)` | `0.057/w` | `denom_cost=182`
  2. `2_hyst_thresh_fn`: `272 (1.5%)` | `0.028/w` | `denom_cost=136`
  3. `3_reeb_or_minlen_fn`: `302 (1.6%)` | `0.024/w` | `denom_cost=151`
  4. `4_ranker_filtered`: `427 (2.3%)` | `0.061/w` | `denom_cost=214`
  5. **`5_shared_stem_stolen`**: **`6,388 (34.2%)`** | `0.496/w` | `denom_cost=3,194`
  6. **`6_chimera_or_merged`**: **`7,810 (41.9%)`** | `0.587/w` | `denom_cost=3,905` [`6a_multi_gt=7,640`, `6b_non_gt=170`]
  7. `7_over_fragmented`: `3,097 (16.6%)` | `0.259/w` | `denom_cost=1,548` [`7a_linkable_B0=257`, `7b_other_frag=2,840`]
- **Disjoint 6-bucket `spurious` breakdown (`total = 15,296`):**
  1. `1_dup_of_matched_gt`: `4,009 (26.2%)` | `0.458/w` | `denom_cost=2,004`
  2. `2_frag_of_unmatched_gt`: `2,564 (16.8%)` | `0.301/w` | `denom_cost=1,282`
  3. **`3_mixed_multi_gt_chimera`**: **`5,584 (36.5%)`** | `0.457/w` | `denom_cost=2,792`
  4. `4_grid_line`: `399 (2.6%)` | `0.044/w` | `denom_cost=200`
  5. `5_unannotated_ink`: `2,509 (16.4%)` | `0.352/w` | `denom_cost=1,254`
  6. `6_bg_noise`: `231 (1.5%)` | `0.023/w` | `denom_cost=116`
- **GT Centerline Hole Census (`n = 150,901,172` pts, `lo = 0.42`):**
  - Pixel `<0.42` raw = `5.14%`, `3x3_max < 0.42` = `3.70%`, `3x3_max < 0.25` = `2.78%`.
  - Holes (`>=3 px` runs of `3x3_max < 0.42`): **`86,649` (`1.666/GT-win`)** — **`1.196/win`** on matched GTs vs **`2.506/win`** on missed GTs (`77.8%` of `(GT,win)` have `0` holes; `10.5%` have `>=3` holes). Length: `3..10 px = 44.0%`, `11..40 = 31.3%`, `41..150 = 14.9%`, `>150 = 9.8%`.
  - Disjoint contexts: **`2_at_horiz_or_wrap = 39,170 (45.2%)`**, **`4_faint_or_grid_ink = 23,664 (27.3%)`**, `3_dashed_white_gap = 13,400 (15.5%)`, `1_at_gt_crossing_or_close = 10,415 (12.0%)`.
- **Actionable Strategic Conclusion:** Neural recall is already **`0.9657`** (`neural_fn = 1.9%`), whereas single-midpoint extraction hits a hard **`0.8694`** ceiling (`0.7029 -> 0.8694` requires `I4` stem duplication `+0.0513`, crossing un-swapping, and window-level ranking; bridging `0.8694 -> 0.9657` requires separating close/merged curves via continuous **subpixel multi-peak valley splitting (`Reeb v9`)** + sharper **`v2 convnext_tiny`** `center_10` / `inter_curve_valley` / `count_head`).


## Phase 3b PNG Incremental `Reeb v9` Ablation & Integer Slot Audit (`adamppal/rogii-phase3b-reeb-v9-png`)

Run: `adamppal/rogii-phase3b-reeb-v9-png` (`30.4 min`, Kaggle CPU, `0 GPU quota`, unmodified official `metric.py` compiled with `libmetric_native.so`, `10,000x` paired bootstrap, `seed=2026`). Source log: [phase3b_reeb_v9_png_report.txt](file:///Users/adampipal/rogii/work/kaggle_out/rogii-phase3b-reeb-v9-png/phase3b_reeb_v9_png_report.txt).

### 1. Part 1 Integer Slot Recycling on All `415` `b12` GT Wells (`[b12-oracle-415]`, `train_curves_b12.csv` / `curve_pq`)
- `gt_identity [b12-oracle-415]`: `1.000000`
- `gt_int_slot_eps0.6 [b12-oracle-415]`: **`0.999938`** (`round_decimals=0`, whole-number `int` coords per `AGENTS.md`, `slots med/p95/max = 4.0 / 22.0 / 26`).

### 2. Part 2 Incremental `Reeb v9` PNG Ablation (`dev60` `[b12-oracle]` & `unseen150` `[b12-oracle-unseen150]`, `train_curves_b12.csv` / `curve_pq`)

| Stage | `dev60` `[b12-oracle]` | `delta vs P0` (`dev60`, `P`) | `unseen150` `[b12-oracle-unseen150]` | `delta vs P0` (`unseen150`, `P`) | `med_ms` (`u150`) | Verdict & Notes |
|---|---:|---|---:|---|---:|---|
| **`P0_v7_ref`** | **`0.8489`** | ref (`pairs=3.36, mis=0.89, sp=0.97`) | **`0.8630`** | ref (`pairs=3.39, mis=0.96, sp=0.83`) | `895.7 ms` | Exact parity with Phase 2c (`0.8489` / `0.8630`) |
| `V9a_midpoint_ols` | `0.8351` | `-0.0138` (`SE=0.0035, P=0.0000`) | `0.8567` | `-0.0063` (`SE=0.0015, P=0.0000`) | `868.3 ms` | **REJECT:** 36-row OLS + `ang_w=1.6` broke oscillating arcs at crossings (`spur/w: 0.97->1.25` dev60) |
| `V9b1_stem_bal` | `0.8376` | `-0.0113` (`P=0.0067`) | `0.8573` | `-0.0056` (`P=0.0382`) | `903.8 ms` | Non-destructive `2->1->2` cloning helped vs `V9a` (`+0.0025` dev60, `+0.0006` u150) |
| `V9b2_stem_full_I4` | `0.8376` | `-0.0112` (`P=0.0057`) | `0.8574` | `-0.0056` (`P=0.0379`) | `914.6 ms` | Pre-stitch single-arc `>=60`-row Y-merge guard rarely fired (`+0.0000`) |
| `V9c1_wrap_null` | `0.8380` | `-0.0109` (`P=0.0076`) | `0.8575` | `-0.0055` (`P=0.0466`) | `932.2 ms` | Sequential vs `V9b2`: `+0.0004` dev60 (`P=0.9944`), `+0.0002` u150 (`P=0.8953`) |
| **`V9c2_wrap_chord`** | `0.8380` | `-0.0109` (`P=0.0076`) | `0.8575` | `-0.0055` (`P=0.0421`) | `936.5 ms` | Sequential vs `V9b2`: **`+0.0004` dev60 (`P=0.9958`)**, `+0.0002` u150 (`P=0.8897`) |
| `V9d_slot_pack` | `0.8381` | `-0.0108` (`P=0.0079`) | `0.8575` | `-0.0054` (`P=0.0433`) | **`447.4 ms`** | Lossless vs `V9c2` (`+0.0000`, `P=1.0000`/`0.9849`), **`2.1x` faster** (`p95 10.9s -> 1.59s`), `med_nc: 6->5` |

- **Root-cause diagnosis:**
  1. **`V9a` caused 100% of the drop:** Unclamped `vel_win=36` / `ang_w=1.6` costs pushed curved well-log entries past `max_zone_cost=12.0` (`missed` up, `spurious` `0.97 -> 1.25`). Every downstream addition (`V9b1`, `V9c2`, `V9d`) was monotonically non-negative!
  2. **Why pre-stitch single-arc `V9b2` fired on `+0.0000`:** In dense logs (`216,546` atomic arcs across `210` wells), shared stems are crossed by other curves every `15–45` rows — so `len(chains_runs) >= 60` and `len(z_out) == 1` almost never holds on a single raw arc!
  3. **Action (`Phase 3b2`):** Drop `V9a` completely (`keep P0_v7_ref` `vel_win=8`, `dy_ext=min(dy, 6.0)` unmodified) and move `I4` shared-stem recovery **post-stitch** across multi-crossing full-chain hosts (`S2_host_bridge` + window-bounded zero-new-candidate `S3_win_graft` / `S4_rail_graft`).


## Phase 3b2 PNG Post-Stitch Host-Stem Bridge & Window-Bounded Graft (`adamppal/rogii-phase3b2-graft-png`)

Run: `adamppal/rogii-phase3b2-graft-png` (`16.5 min`, Kaggle CPU, `0 GPU quota`, unmodified `metric.py` compiled with `libmetric_native.so`, `10,000x` paired bootstrap, `seed=2026`). Built strictly on unmodified `P0_v7_ref` (zero `V9a`). Source log: [phase3b2_graft_png_report.txt](file:///Users/adampipal/rogii/work/kaggle_out/rogii-phase3b2-graft-png/phase3b2_graft_png_report.txt).

| Stage | `dev60` `[b12-oracle]` | `delta vs S0` (`dev60`, `P`) | `unseen150` `[b12-oracle-unseen150]` | `delta vs S0` (`unseen150`, `P`) | Seq. `delta` (`u150`, `P`) | Notes |
|---|---:|---|---:|---|---|---|
| `S0_v7_ref` | `0.8489` | ref | `0.8630` | ref | ref | Unmodified `P0_v7_ref` parity |
| `S1_v7_wrap_chord` | `0.8494` | `+0.0005` (`P=0.9547`) | `0.8631` | `+0.0001` (`P=0.7090`) | `+0.0001` (`P=0.7103`) | `#760111` wrap-around straight-chord linker |
| `S2_host_bridge` | `0.8496` | `+0.0007` (`P=1.0000`) | `0.8631` | `+0.0001` (`P=0.9495`) | `+0.0001` (`P=0.9969`) | Two-ended post-stitch host bridge (+ S2a internal Stage-2 gap fill) |
| **`S3_win_graft`** | **`0.8507`** | **`+0.0019`** (`P=1.0000`) | **`0.8643`** | **`+0.0013`** (`P=1.0000`) | **`+0.0011`** (`P=1.0000`) | Zero-new-candidate window-bounded Y-stem graft (`spur/w 0.83->0.81`, `missed 0.96->0.95`) |
| `S4_rail_graft` | `0.8502` | `+0.0014` (`P=0.9999`) | `0.8640` | `+0.0011` (`P=1.0000`) | `+0.0009` vs S2 | +1 extra window rail underperformed strict single-window `S3` |
| **`S5_slot_pack`** | **`0.8508`** | **`+0.0019`** (`P=1.0000`) | **`0.8643`** | **`+0.0013`** (`P=1.0000`) | `+0.0000` (`P=0.9467`) | Integer `eps_y=0.6` Slot Recycling (`med_nc: 5->4`) |

- **Key takeaways for `Phase 3c` (`prob2x`) & `v2`:**
  1. Every post-stitch stage (`S1 -> S2 -> S3 -> S5`) improved monotonically on both `dev60` (`+0.0019, P=1.0000`) and `unseen150` (`+0.0013, P=1.0000`), confirming zero regression and validating `#760111` wrap-chord + host-bridge + window-bounded `S3` + integer slot packing on PNGs.
  2. Unlike clean `1–3 px` PNG masks (`S3` gain `+0.0013`..`+0.0019`), `v1 prob2x` (`sigma_c = 1.5` at `lo = 0.42`) suffers far heavier merging of close parallel curves (`4–9 px` apart -> `+0.0963` gap `O_both_mult_042` vs `O_mask_hyst042`) and `45.2%` wrap/horizontal holes — motivating **`V9e` 1D bimodal horizontal valley sub-run splitting + `S1/S2/S3/S5` on `prob2x` (`Phase 3c`)** alongside **`v2 convnext_tiny`** (`center_10`, `valley_sep`, `mult2_prob`, `jump_prob`).


## Phase 3c `b12-dev280` `prob2x` Valley / Wrap-Chord / Post-Stitch Graft Ablation (`adamppal/rogii-phase3c-reeb-v9-dev280`)

Run: `adamppal/rogii-phase3c-reeb-v9-dev280` (`174.6 min`, Kaggle `2x T4` GPU, 6-epoch EMA `resnet34d_b01_b10_ema.pt` `sha256=87af2f3f89ad...`, unmodified `metric.py` compiled with `libmetric_native.so`, `10,000x` paired bootstrap, `seed=2026`, `holdout135` 100% locked). Source: [phase3c_reeb_v9_dev280_report.txt](file:///Users/adampipal/rogii/work/kaggle_out/rogii-phase3c-reeb-v9-dev280/phase3c_reeb_v9_dev280_report.txt).

| Stage | `[nested]` `curve_pq` | SE / 95% CI | `pairs/w` | `missed/w` | `spur/w` | `@0.74` | `delta vs C0` (`[nested]`, `P`) | `med_ms` | `med_nc` |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| `C0_b0_ref` | `0.7030` | `0.0148` `[0.6732, 0.7318]` | `3.04` | `1.51` | `1.63` | `0.7030` | ref (`0.74/0.74/0.74`) | `5,107.5` | `21.0` |
| `C1a_wrap_strict` | `0.7032` | `0.0147` `[0.6741, 0.7320]` | `3.04` | `1.51` | `1.63` | `0.7032` | `+0.0002` (`P=0.8272`) | `5,104.6` | `20.0` |
| `C1b_wrap_prob_chord` | `0.7044` | `0.0147` `[0.6756, 0.7327]` | `3.04` | `1.51` | `1.62` | `0.7044` | `+0.0014` (`P=1.0000`) | `5,140.6` | `20.0` |
| `C2_poststitch_graft` | `0.7055` | `0.0145` `[0.6773, 0.7336]` | `3.05` | `1.50` | `1.61` | `0.7055` | `+0.0025` (`P=1.0000`) | `6,172.4` | `20.0` |
| `C3a_valley_cons` | `0.7068` | `0.0148` `[0.6779, 0.7364]` | `3.12` | `1.43` | `1.63` | `0.7070` | `+0.0038` (`P=0.9601`) | `10,195.3` | `21.0` |
| `C3b_valley_mod` | `0.7081` | `0.0148` `[0.6785, 0.7370]` | `3.13` | `1.42` | `1.63` | `0.7082` | `+0.0051` (`P=0.9880`) | `9,768.9` | `21.0` |
| `C4a_noslot` | `0.7101` | `0.0147` `[0.6809, 0.7387]` | `3.14` | `1.41` | `1.60` | `0.7103` | `+0.0071` (`P=0.9986`) | `10,451.6` | `20.0` |
| `C4a_full_cons` | `0.7102` | `0.0148` `[0.6809, 0.7387]` | `3.14` | `1.41` | `1.60` | `0.7103` | `+0.0072` (`P=0.9987`) | `11,421.1` | `8.0` |
| `C4b_noslot` | `0.7110` | `0.0148` `[0.6817, 0.7396]` | `3.15` | `1.40` | `1.60` | `0.7111` | `+0.0080` (`P=0.9992`) | `10,124.6` | `20.0` |
| **`C4b_full_mod`** | **`0.7110`** | `0.0148` `[0.6814, 0.7393]` | **`3.15`** | **`1.40`** | **`1.60`** | **`0.7111`** | **`+0.0080`** (`SE=0.0021, CI=[+0.0036, +0.0119], P=0.9995`) | `10,995.0` | **`8.0`** |

- **Orthogonal step gains (`[b12-dev280-nested]`):**
  - `C1b_wrap_prob vs C1a_wrap`: `+0.0013` (`P=1.0000`, `prob2x`-supported horizontal step/wrap chord)
  - `C2_graft vs C1b_wrap_prob`: `+0.0011` (`P=1.0000`, `S2` + `S3` with intrinsic `orig_mean_conf` guard)
  - `C3b_valley_mod vs C0`: **`+0.0051`** (`P=0.9880`, `pairs/w 3.04 -> 3.13`, proving bimodal run splitting + Valley-Crossing DAG Guard works cleanly on real `prob2x`)
  - Combining `C3b` + `C1b` + `C2` + `S5` (**`C4b_full_mod`**) yields **`0.7110`** (`+0.0080` over `C0`, `P=0.9995`, clearing keep threshold `>= +0.0020 & P > 0.95` by `4x`; `med_nc` cut `21.0 -> 8.0`). *(Note: `med_ms` doubled `5.1s -> 10.1s` in Python run centroid loop -> vectorize/optimize before Phase 4 production.)*


## Phase 3d `b12-dev280` `v2 convnext_tiny` & `1x v1 + 1x v2` EMA Ablation (Colab `T4 High-RAM`)

Run: `scripts/kaggle_phase3d_v2_ensemble_dev280.py` via `notebooks/rogii_l4_colab_phase3d.ipynb` (`539.3 min` for `dev280`, `v1 resnet34d_b01_b10_ema.pt` `sha256=87af2f3f89ad` + `v2 convnext_tiny_v2_b01_b10_ema.pt` `sha256=c4987bd4a472`, unmodified `metric.py` compiled with `libmetric_native.so`, `10,000x` paired bootstrap `seed=2026`, `holdout135` 100% locked). Source: [phase3d_v2_ensemble_dev280_report.txt](file:///Users/adampipal/rogii/work/colab_phase3d_v2_ensemble/phase3d_v2_ensemble_dev280_report.txt).

### 1. `v2` Multi-Task Neural Head Diagnostics (`b12-dev280`)
- `center_10` on isolated GT (`n=668,482`): `mean=0.6930` (`p10=0.3943`, `p50=0.7561`, `p90=0.8933`)
- `center_15` on isolated GT (`n=668,482`): `mean=0.7923` (`p10=0.5782`, `p50=0.8532`, `p90=0.9335`)
- `valley_sep`: `mean=0.0127` (`p90=0.0069`) on isolated GT vs **`mean=0.4125`** (`p50=0.4132`, `p90=0.6422`, `n=346,788`) near `[1.5..6 px]`
- `mult2_prob`: `mean=0.0521` (`p50=0.0061`) on isolated GT vs **`mean=0.9282`** (`p10=0.8349`, **`p50=0.9801`**, `p90=0.9976`, `n=289,927`) on `<=2 px` overlap (ready for Phase 4 `(I4)` `SimpleMinCostFlow` `k=2` cloning!)
- `in_zone_prob`: **`mean=0.8839`** (`p50=0.9602`) inside zone vs **`mean=0.2477`** (`p50=0.0174`) outside zone
- `macro tangent err (deg)`: `mean=15.41°`, `p10=0.69°`, **`p50=6.46°`**, `p90=45.59°`

### 2. Nested `[140->140]` Ablation & Frozen `@0.74` Deltas (`CAND_CONFS = [0.68, 0.74, 0.78, 0.82]`)

| Stage | `[nested]` `curve_pq` | SE / 95% CI | `pairs/w` | `missed/w` | `spur/w` | `fixed_074` | `nested_delta vs D0` (`P`) | `med_ms` | `med_nc` | `confs(A/B/F)` |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| `D0_v1_c4b_ref` | `0.7111` | `0.0148` `[0.6814, 0.7400]` | `3.15` | `1.40` | `1.60` | `0.7113` | ref | `4,349.4` | `20.0` | `0.74/0.78/0.78` |
| `D1_v2_c15_c4b` | `0.7185` | `0.0144` `[0.6899, 0.7467]` | `3.14` | `1.41` | `1.51` | `0.7193` | `+0.0074` (`P=0.9944`/`0.9960`) | `4,358.5` | `19.0` | `0.78/0.74/0.78` |
| **`D2_v2_c10_c4b`** | **`0.7313`** | `0.0144` `[0.7030, 0.7590]` | **`3.27`** | **`1.27`** | `1.62` | `0.7079` | **`+0.0202`** (`SE=0.0029, CI=[+0.0146,+0.0260], P=1.0000`) | `4,156.0` | `13.0` | `0.68/0.68/0.68` |
| `D3_ens_c15_c4b` | `0.7257` | `0.0145` `[0.6973, 0.7540]` | `3.18` | `1.36` | `1.55` | `0.7257` | `+0.0146` (`P=1.0000`) | `4,269.8` | `17.0` | `0.74/0.74/0.74` |
| **`D4_ens_mix_c4b`** | **`0.7300`** | `0.0145` `[0.7017, 0.7588]` | `3.18` | `1.36` | **`1.47`** | **`0.7300`** | **`+0.0189`** (`P=1.0000`) | `4,137.4` | `17.0` | `0.74/0.74/0.74` |
| `D5_ens_c15_vsep` | `0.7258` | `0.0146` `[0.6969, 0.7543]` | `3.26` | `1.29` | `1.63` | `0.7266` | `+0.0147` (`P=1.0000`) | `4,478.0` | `19.0` | `0.74/0.78/0.74` |
| `D6_ens_c15_vsep_iz` | `0.7204` | `0.0143` `[0.6920, 0.7484]` | `3.28` | `1.27` | `1.82` | `0.7227` | `+0.0093` (`P=0.9981`) | `4,747.5` | `15.0` | `0.68/0.74/0.74` |
| `D7_ens_mix_vsep_iz` | `0.7258` | `0.0145` `[0.6970, 0.7536]` | `3.25` | `1.29` | `1.65` | `0.7258` | `+0.0147` (`P=1.0000`) | `4,598.4` | `14.0` | `0.74/0.74/0.74` |
| `D8_ens_mix_full_slot` | `0.7263` | `0.0143` `[0.6979, 0.7538]` | `3.25` | `1.29` | `1.65` | `0.7263` | `+0.0152` (`SE=0.0035, P=1.0000`) | `5,204.4` | **`7.0`** | `0.74/0.74/0.74` |

- **Key orthogonal step deltas (`[b12-dev280-nested]`):**
  - `D2_v2_c10 vs D0_v1`: **`+0.0202`** (`SE=0.0029, CI=[+0.0146, +0.0260], P=1.0000`, `pairs/w 3.15->3.27`, `missed/w 1.40->1.27`).
  - `D3_ens_c15 vs D1_v2_c15`: `+0.0071` (`P=0.9985`); `D4_ens_mix vs D3_ens_c15`: `+0.0043` (`P=0.9775`).
  - `D5_vsep vs D3`: `+0.0001` (`P=0.5383`); `D6_iz vs D5`: `-0.0053` (`P=0.0307`, hard pre-trace `in_zone` cut `spur/w` slightly worse at fixed thresholds — better left to Phase 4 GBDT Ranker!).
  - `D8_slot vs D7`: `+0.0004` (`P=1.0000`, `med_nc 14.0 -> 7.0`), triggering `upgraded_slot_pack=true` onto `D2_v2_c10_c4b`.
- **Winning submission selection ([WINNING_STAGE_SELECTION.json](file:///Users/adampipal/rogii/work/colab_phase3d_v2_ensemble/WINNING_STAGE_SELECTION.json)):** `best_stage=D2_v2_c10_c4b`, `blend_mode=v2_c10`, `sel_hi=0.60`, `sel_lo=0.36`, `sel_conf=0.68`, `use_valley_sep=0`, `use_in_zone=0`, `enable_slot_pack=1`.
- **Public LB Result (`SubmissionStatus.COMPLETE`, `2026-12-03 22:01:40 UTC` / `23:01:40 CET`, Colab `L4` fast resume):** **`0.7146`** (**`+0.0106`** over Phase 2a `0.7040`, **`+0.1344`** over Phase 0 `0.5802`).
  - **CV/LB Gap Diagnosis (`0.7313` nested -> `0.7146` Public LB, `-0.0167`):** `D2_v2_c10_c4b` dropped `-0.0234` on `b12-dev280` when moving `sel_conf` just `0.68 -> 0.74` (`0.7313 -> 0.7079`), whereas `D4_ens_mix_c4b` (`v1 + v2`) was completely stable at `0.7300` (`@0.74`). Slight probability calibration shift on `1,000` unseen test wells explains why single-head `conf=0.68` landed near the midpoint (`0.7146`) rather than `0.7313` — strong empirical validation for replacing brittle single-head global thresholds with **Phase 4b** (`v2` 10-channel + `v1` features + `LightGBM` Linker/Ranker)!


## Phase 4a v2 — `b11` 5-Fold OOF `LightGBM` Linker + `HiGHS` MCF (`k=2`) + 2-Round Window Ranker on PNGs (`adamppal/rogii-phase4a-b11-lgbm-mcf-png`)

Run: `adamppal/rogii-phase4a-b11-lgbm-mcf-png` v2 (`36.3 min`, Kaggle 4-vCPU CPU, `0 GPU quota`, `n_b11_train=160` 5-fold well-grouped `GroupKFold`, `gbdt_backend=lightgbm`, `mcf_backend=scipy.HiGHS`, `tau_edge_oof=0.35`, `tau_win_oof=0.28` selected strictly on `b11` OOF, unmodified official `metric.py` compiled with `libmetric_native.so`, `10,000x` paired bootstrap, `seed=2026`). Sources: [phase4a_b11_lgbm_mcf_png_report.txt](file:///Users/adampipal/rogii/work/kaggle_out/rogii-phase4a-b11-lgbm-mcf-png/phase4a_b11_lgbm_mcf_png_report.txt), [phase4a_b11_lgbm_mcf_png_summary.json](file:///Users/adampipal/rogii/work/kaggle_out/rogii-phase4a-b11-lgbm-mcf-png/phase4a_b11_lgbm_mcf_png_summary.json).

- **`b11` (`n=160`) 5-Fold OOF EdgeLinker ROC-AUC:** **`0.9517`** (`tau_edge_oof=0.35`, `tau_win_oof=0.28`).

| Stage | `dev60` `[b12-oracle]` (`95% CI`) | `pairs/m/s` (`dev60`) | `unseen150` `[b12-oracle-unseen150]` (`95% CI`) | `pairs/m/s` (`unseen150`) | Sequential Step Delta (`dev60` / `unseen150`) |
|---|---|---:|---|---:|---|
| `P4_0_s5_ref` | `0.8507` `[0.7985, 0.8991]` | `3.38 / 0.88 / 0.95` | `0.8642` `[0.8325, 0.8938]` | `3.40 / 0.95 / 0.81` | ref (`med_nc=4.0 / 4.0`, `med_ms=3258 / 2107`) |
| `P4_1_mcf_k1` | `0.7802` `[0.7078, 0.8498]` | `2.87 / 1.38 / 2.21` | `0.7933` `[0.7523, 0.8329]` | `2.98 / 1.37 / 1.84` | `-0.0705` (`P=0.0000`) / `-0.0709` (`P=0.0000`) |
| `P4_2_mcf_k2` | `0.7949` `[0.7248, 0.8594]` | `3.00 / 1.26 / 2.06` | `0.7993` `[0.7579, 0.8380]` | `3.05 / 1.30 / 1.92` | **`+0.0146`** (`P=1.0000`) / **`+0.0060`** (`P=1.0000`) vs `k=1` |
| `P4_3_mcf_k2_rank2r` | `0.8470` `[0.7926, 0.8979]` | `2.86 / 1.39 / 0.19` | `0.8466` `[0.8122, 0.8784]` | `2.93 / 1.42 / 0.18` | **`+0.0522`** (`P=1.0000`) / **`+0.0473`** (`P=1.0000`) vs `P4_2`; `delta vs S5 = -0.0037 (P=0.3192) / -0.0176 (P=0.0004)` |

- **Diagnostic Root-Cause Findings (motivating `Phase 4a.2`):**
  1. **Both core Phase 4 modules validated at `P = 1.0000`:** `k=2` shared-stem duplication adds `+0.0146` / `+0.0060` (`pairs/w: 2.87->3.00` & `2.98->3.05`), and the 2-Round Window Ranker adds `+0.0522` / `+0.0473` while cutting `spurious/w` `~10.7x` (`1.92 -> 0.18`, `4.5x` lower than `P4_0_s5_ref`'s `0.81`).
  2. **MCF transition break-even offset bug (`solve_dag_mcf_tracks`):** Setting `birth = +0.5*beta` and `death = +0.5*beta` (`die(i) + birth(j) = +beta`) alongside `c_f = beta * (1 - p / tau_edge)` made transitioning strictly cheaper than ending/starting all the way down to `p = 0.10 * tau_edge = 0.035`, causing MCF to stitch unrelated arcs with `p ~ 0.04` and steal junctions (`pairs/w` dropped `3.40 -> 2.98`).
  3. **Short inter-crossing bridge deletion & `same_side_caps` / `prev_tree` cleanup:** `extract_atomic_reeb_graph` filtered out `2..11 px` junction-connected bridge arcs (`min_arc_len=12`), sampled junction-widened RGB without insetting, omitted U-turn `same_side_caps`, and `_build_r2_features_for_window` added rejected fragments into `prev_tree`. Fixed in `Phase 4a.2`.


## Phase 4a.2 — Calibrated MCF (`k=2`) + `Union(MCF_k2, S5)` 2-Round Ranker on PNGs (`adamppal/rogii-phase4a-b11-lgbm-mcf-png` v4)

Run: `adamppal/rogii-phase4a-b11-lgbm-mcf-png` v4 (`87.0 min`, Kaggle CPU, `0 GPU quota`, `n_b11_train=160`, `gbdt_backend=lightgbm`, `mcf_backend=scipy.HiGHS`, `1,927,131` candidate edges / `465,721` positives, `edge_oof_auc=0.9359`, `tau_edge_oof=0.35`, `S5=(0.18, 0.36, 0.00)` -> `b11 OOF PQ=0.8720`, `Union=(0.18, 0.36, 0.00)` -> **`b11 OOF PQ=0.8811`** [`+0.0091`], unmodified official `metric.py` compiled with `libmetric_native.so`, `10,000x` paired bootstrap, `seed=2026`). Sources: [phase4a_b11_lgbm_mcf_png_report.txt](file:///Users/adampipal/rogii/work/kaggle_out/rogii-phase4a-b11-lgbm-mcf-png/phase4a_b11_lgbm_mcf_png_report.txt), [phase4a_b11_lgbm_mcf_png_summary.json](file:///Users/adampipal/rogii/work/kaggle_out/rogii-phase4a-b11-lgbm-mcf-png/phase4a_b11_lgbm_mcf_png_summary.json), [rogii-phase4a-b11-lgbm-mcf-png.log](file:///Users/adampipal/rogii/work/kaggle_out/rogii-phase4a-b11-lgbm-mcf-png/rogii-phase4a-b11_lgbm_mcf_png.log).

| Stage | `dev60` `[b12-oracle]` (`95% CI`) | `pairs/m/s` (`dev60`) | `unseen150` `[b12-oracle-unseen150]` (`95% CI`) | `pairs/m/s` (`unseen150`) | Delta vs `P4_0_s5_ref` (`dev60` / `unseen150`, `P`) |
|---|---|---:|---|---:|---|
| `P4_0_s5_ref` | `0.8507` `[0.7985, 0.8991]` | `3.38 / 0.88 / 0.95` | `0.8642` `[0.8329, 0.8934]` | `3.40 / 0.95 / 0.81` | ref (`med_nc=4.0 / 4.0`, `med_ms=4082 / 3102`) |
| `P4_1_mcf_k1` | `0.7611` `[0.6856, 0.8331]` | `2.91 / 1.35 / 3.24` | `0.7704` `[0.7273, 0.8119]` | `2.98 / 1.37 / 2.82` | `-0.0897` (`P=0.0000`) / `-0.0938` (`P=0.0000`) |
| `P4_2_mcf_k2` | `0.7722` `[0.6975, 0.8419]` | `3.07 / 1.19 / 3.19` | `0.7803` `[0.7366, 0.8216]` | `3.11 / 1.24 / 2.82` | `+0.0111` (`P=1.0000`) / `+0.0099` (`P=1.0000`) vs `k=1` |
| `P4_3_s5_rank2r` | `0.8678` `[0.8200, 0.9129]` | `3.16 / 1.10 / 0.20` | `0.8795` `[0.8505, 0.9064]` | `3.23 / 1.12 / 0.16` | **`+0.0171`** (`P=1.0000`) / **`+0.0152`** (`P=1.0000`) |
| **`P4_4_union_rank2r`** | **`0.8750`** `[0.8305, 0.9168]` | **`3.21 / 1.05 / 0.20`** | **`0.8835`** `[0.8561, 0.9089]` | **`3.32 / 1.03 / 0.20`** | **`+0.0243`** (`P=1.0000`) / **`+0.0193`** (`P=1.0000`) |

- **Orthogonal `Union` vs `S5_Rank2R` (`P4_4_union_rank2r vs P4_3_s5_rank2r`):**
  - `dev60` `[b12-oracle]`: `0.8678 -> 0.8750`, **`delta = +0.0072`** (`SE=0.0032`, `CI=[+0.0011, +0.0136]`, **`P = 0.9891`**, `pairs/w: 3.16 -> 3.21`).
  - `unseen150` `[b12-oracle-unseen150]`: `0.8795 -> 0.8835`, **`delta = +0.0041`** (`SE=0.0020`, `CI=[+0.0001, +0.0080]`, **`P = 0.9787`**, `pairs/w: 3.23 -> 3.32`).
  - Clears keep threshold (`>= +0.0020 & P > 0.95`) on BOTH splits cleanly, cutting `spur/w` from `0.95 / 0.81` (`S5`) down to **`0.20 / 0.20`** while `Union` (`MCF_k2 + S5`) recovers `pairs/w` (`+0.05..+0.09` over `S5_Rank2R`) ready for **Phase 4b** on `prob2x` (`v2` 10-channel + `v1`)!


## Phase 4b — `v2` 10-Ch + `v1` `prob2x` Linker/MCF(`k=2`)/2R-Ranker (`git=a68db97cb005`)

Run: Google Colab `G4` (`NVIDIA RTX PRO 6000 Blackwell`, `95.0 GB VRAM`, `176.9 GiB RAM`), `n_b11_train=180` 5-fold well-grouped `GroupKFold`, `gbdt_backend=lightgbm`, `mcf_backend=scipy.HiGHS`, `edge_oof_auc=0.9337`, `tau_edge=0.35`, `holdout135` strictly locked/untouched, unmodified `metric.py` compiled with `libmetric_native.so`, `10,000x` paired bootstrap, `seed=2026`. Sources: [phase4b_dev280_report.txt](file:///Users/adampipal/rogii/work/colab_phase4b_results/phase4b_dev280_report.txt), [phase4b_dev280_summary.json](file:///Users/adampipal/rogii/work/colab_phase4b_results/phase4b_dev280_summary.json).

- **Selected stage (`1-SE` on `b11` OOF):** `P4B_4_c4b_dual_rank2r` | `dev280` `[b12-dev280-nested]`: **`0.7909`** | `delta_vs_d4`: **`+0.0605`** (`P=1.0000`)
- **Orthogonal `Union` vs `Dual` (`P4B_5_full_union_rank2r vs P4B_4_c4b_dual_rank2r`):**
  - `dev280` `[b12-dev280-nested]`: `0.7909 -> 0.7960`, **`delta = +0.0051`** (`SE=0.0013`, `CI=[+0.0026, +0.0076]`, **`P = 1.0000`**)
  - `seen80` `[b12-seen80-nested]`: `0.7806 -> 0.7895`, **`delta = +0.0089`** (`SE=0.0026`, `CI=[+0.0040, +0.0143]`, **`P = 1.0000`**)
  - `fresh200` `[b12-fresh200-nested]`: `0.7950 -> 0.7986`, **`delta = +0.0036`** (`SE=0.0014`, `CI=[+0.0008, +0.0064]`, **`P = 0.9945`**)
- **Decision rule outcome:** `Branch A` | `submit_gate_passed=True` | `jump_override=False`

### `b11` OOF `1-SE` Selection (`train_curves_b11.csv` / `curve_pq`)
| Stage | Rank | `b11_oof_pq` | `marg_se` | `diff_to_best` | `paired_se_vs_best` | `within_1se_paired` | Selected |
|---|---:|---:|---:|---:|---:|---|---|
| `P4B_2_mcf_k2` | `1` | `0.5926` | `0.0223` | `+0.2309` | `0.0134` | `False` |  |
| `P4B_3_c10_rank2r` | `2` | `0.8021` | `0.0152` | `+0.0215` | `0.0038` | `False` |  |
| `P4B_4_c4b_dual_rank2r` | `3` | `0.8215` | `0.0139` | `+0.0021` | `0.0021` | `True` | YES |
| `P4B_5_full_union_rank2r` | `4` | `0.8235` | `0.0135` | `+0.0000` | `0.0000` | `True` |  |

### Cohort `dev280` ([b12-dev280-nested], `train_curves_b12.csv` / `curve_pq`)
| Stage | Tag | Source & Key | `curve_pq` | SE / 95% CI | `pairs/w` | `missed/w` | `spur/w` | Delta vs `D4` (`P`) |
|---|---|---|---:|---|---:|---:|---:|---|
| `P4B_0_d2_c10_ref` | `[b12-dev280-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7310` | `0.0146` `[0.7016, 0.7589]` | `3.27` | `1.28` | `1.61` | `+0.0006` (`P=0.5836`) |
| `P4B_1_d4_ens_ref` | `[b12-dev280-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7304` | `0.0144` `[0.7018, 0.7582]` | `3.18` | `1.36` | `1.47` | ref |
| `P4B_2_mcf_k2` | `[b12-dev280-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.5388` | `0.0179` `[0.5038, 0.5740]` | `2.92` | `1.63` | `10.32` | `-0.1916` (`P=0.0000`) |
| `P4B_3_c10_rank2r` | `[b12-dev280-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7738` | `0.0129` `[0.7483, 0.7988]` | `3.14` | `1.40` | `0.43` | `+0.0434` (`P=1.0000`) |
| `P4B_4_c4b_dual_rank2r` | `[b12-dev280-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7909` | `0.0125` `[0.7663, 0.8158]` | `3.35` | `1.20` | `0.43` | `+0.0605` (`P=1.0000`) |
| `P4B_5_full_union_rank2r` | `[b12-dev280-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7960` | `0.0121` `[0.7715, 0.8195]` | `3.60` | `0.95` | `0.62` | `+0.0657` (`P=1.0000`) |

### Cohort `seen80` ([b12-seen80-nested], `train_curves_b12.csv` / `curve_pq`)
| Stage | Tag | Source & Key | `curve_pq` | SE / 95% CI | `pairs/w` | `missed/w` | `spur/w` | Delta vs `D4` (`P`) |
|---|---|---|---:|---|---:|---:|---:|---|
| `P4B_0_d2_c10_ref` | `[b12-seen80-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7092` | `0.0254` `[0.6594, 0.7579]` | `3.49` | `1.52` | `1.74` | `+0.0014` (`P=0.6122`) |
| `P4B_1_d4_ens_ref` | `[b12-seen80-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7078` | `0.0253` `[0.6574, 0.7577]` | `3.39` | `1.63` | `1.63` | ref |
| `P4B_2_mcf_k2` | `[b12-seen80-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.5238` | `0.0327` `[0.4599, 0.5884]` | `3.20` | `1.81` | `10.37` | `-0.1841` (`P=0.0000`) |
| `P4B_3_c10_rank2r` | `[b12-seen80-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7571` | `0.0238` `[0.7099, 0.8029]` | `3.32` | `1.69` | `0.41` | `+0.0493` (`P=1.0000`) |
| `P4B_4_c4b_dual_rank2r` | `[b12-seen80-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7806` | `0.0225` `[0.7353, 0.8226]` | `3.58` | `1.43` | `0.42` | `+0.0728` (`P=1.0000`) |
| `P4B_5_full_union_rank2r` | `[b12-seen80-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7895` | `0.0216` `[0.7463, 0.8302]` | `3.92` | `1.09` | `0.63` | `+0.0817` (`P=1.0000`) |

### Cohort `fresh200` ([b12-fresh200-nested], `train_curves_b12.csv` / `curve_pq`)
| Stage | Tag | Source & Key | `curve_pq` | SE / 95% CI | `pairs/w` | `missed/w` | `spur/w` | Delta vs `D4` (`P`) |
|---|---|---|---:|---|---:|---:|---:|---|
| `P4B_0_d2_c10_ref` | `[b12-fresh200-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7397` | `0.0174` `[0.7051, 0.7736]` | `3.19` | `1.18` | `1.56` | `+0.0003` (`P=0.5341`) |
| `P4B_1_d4_ens_ref` | `[b12-fresh200-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7394` | `0.0173` `[0.7046, 0.7724]` | `3.10` | `1.26` | `1.40` | ref |
| `P4B_2_mcf_k2` | `[b12-fresh200-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.5448` | `0.0217` `[0.5013, 0.5869]` | `2.81` | `1.55` | `10.30` | `-0.1946` (`P=0.0000`) |
| `P4B_3_c10_rank2r` | `[b12-fresh200-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7805` | `0.0158` `[0.7484, 0.8100]` | `3.07` | `1.29` | `0.44` | `+0.0411` (`P=1.0000`) |
| `P4B_4_c4b_dual_rank2r` | `[b12-fresh200-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7950` | `0.0148` `[0.7653, 0.8231]` | `3.25` | `1.11` | `0.44` | `+0.0556` (`P=1.0000`) |
| `P4B_5_full_union_rank2r` | `[b12-fresh200-nested]` | `train_curves_b12.csv` / `curve_pq` | `0.7986` | `0.0144` `[0.7695, 0.8262]` | `3.47` | `0.90` | `0.61` | `+0.0592` (`P=1.0000`) |

### Jumping-Lines Window Diagnostic (`dev280` `[b12-dev280-nested]`, `|dx|>=150, |dy|<=35`)
| Stage | `jump_wins` | `jump_win_mean_pq` | `no_jump_wins` | `no_jump_win_mean_pq` | Gap (`no_jump - jump`) | `jump_GT_recall` |
|---|---:|---:|---:|---:|---:|---:|
| `P4B_1_d4_ens_ref` | `3641` | `0.7741` | `6560` | `0.7904` | `+0.0164` | `83.1%` |
| `P4B_5_full_union_rank2r` | `3641` | `0.8472` | `6560` | `0.8722` | `+0.0250` | `82.7%` |

---

## `Phase 4b` 50-Well Eval-vs-Test Parity & 7-Bucket Missed / 6-Bucket Spurious Forensics (`2026-12-07`, `adamppal/rogii-phase4b-audit50`)
- **Run:** Kaggle `2x T4` (`212.2 min`), `50` stratified `dev280` wells (`14 seen80 + 36 fresh200`, `holdout135` 100% untouched), `1,936` scoring windows (`GT/win=4.24`). Source: `work/kaggle_out/rogii-phase4b-audit50/phase4b_parity_and_errors_summary.json` & `phase4b_parity_and_errors_report.txt`.
- **Parity (`eval` vs `kaggle_sub_phase4b._sub_p4b_worker`):** **`parity_pass = True`**, **`max_abs_pq_diff = 0.000000`**, **`exact_json_matches = 100/100`**, `max_local_vs_official_diff = 4.44e-16`.
  - Poznámka ke vzorku: průměr na této `n=50` podkohortě (`0.8646` / `0.8681`) leží `+2.7 SE` nad plným `[b12-dev280-nested]` (`0.7909` / `0.7960`), zatímco párový rozdíl `P4B_5 - P4B_4 = +0.0035` je konzistentní a shoda `eval == sub` je 100/100 bitově přesná.
- **Souhrn per-stage (`n=50`, `1,936` oken):**
  - `P4B_4_c4b_dual_rank2r`: `eval_pq=0.8646 | sub_pq=0.8646 | PQ_if_matched_F1=1.0: 0.9047 | pred/win=3.69 | matched/win=3.48 | matched_F mean=0.9266 (p50=0.9972)`
  - `P4B_5_full_union_rank2r`: `eval_pq=0.8681 | sub_pq=0.8681 | PQ_if_matched_F1=1.0: 0.9111 | pred/win=4.06 | matched/win=3.70 | matched_F mean=0.9161 (p50=0.9961)`

### 7-Bucket `MISSED` & 6-Bucket `SPURIOUS` Breakdown (`1,936` windows)
| Bucket | `P4B_4` Count (`Share`, `/win`) | `P4B_5` Count (`Share`, `/win`) | Implikace pro další vývoj |
|---|---:|---:|---|
| **MISSED total** | `1469` | `1039` | `P4B_5` snižuje `missed` o `29.3%` (`-430`) |
| `1_neural_fn` | `31` (`2.1%`, `0.016`) | `31` (`3.0%`, `0.016`) | Neural detekce je prakticky saturovaná |
| `2_hyst_thresh_fn` | `39` (`2.7%`, `0.020`) | `39` (`3.8%`, `0.020`) | Minimální ztráta na prahu hystereze |
| `3_reeb_or_minlen_fn` | `5` (`0.3%`, `0.003`) | `5` (`0.5%`, `0.003`) | Zanedbatelné |
| `4_ranker_filtered` | `343` (`23.3%`, `0.177`) | `244` (`23.5%`, `0.126`) | Ranker filtruje pravé dráhy |
| `5_shared_stem_stolen` | `655` (`44.6%`, `0.338`) | `457` (`44.0%`, `0.236`) | Největší missed bucket -> `v3-B` embedding + `split_runs_by_embedding` |
| `6_chimera_or_merged` | `318` (`21.6%`, `0.164`) | `198` (`19.1%`, `0.102`) | `[6a_multi_gt=194, 6b_non_gt=4]` -> `v3-B` rozdělení chimér |
| `7_over_fragmented` | `78` (`5.3%`, `0.040`) | `65` (`6.3%`, `0.034`) | `[7a_linkable=0]` -> zbývající fragmentace bez triviálního linku |
| **SPURIOUS total** | `413` | `699` | `P4B_5` přidává `+286` spurious (`+184` duplikátů!) |
| `1_dup_of_matched_gt` | `111` (`26.9%`, `0.057`) | `295` (`42.2%`, `0.152`) | Největší spurious bucket v `P4B_5` -> `Phase 4b+` R2 cluster fusion |
| `2_frag_of_unmatched_gt` | `19` (`4.6%`, `0.010`) | `29` (`4.1%`, `0.015`) | Malý podíl |
| `3_mixed_multi_gt_chimera` | `152` (`36.8%`, `0.079`) | `224` (`32.0%`, `0.116`) | Přímý cíl pro `v3-B` embedding + `split_runs_by_embedding` |
| `4_grid_line` | `13` (`3.1%`, `0.007`) | `12` (`1.7%`, `0.006`) | Prakticky vyřešeno |
| `5_unannotated_ink` | `118` (`28.6%`, `0.061`) | `139` (`19.9%`, `0.072`) | Neanotovaný inkoust mimo GT |
| `6_bg_noise` | `0` (`0.0%`, `0.000`) | `0` (`0.0%`, `0.000`) | Čisté pozadí |







---

## `Phase 4b-2` Live Public LB (`2026-12-07 18:23 UTC`)
- **Submise:** `P4B_4_c4b_dual_rank2r` (`1-SE` parsimonie winner, `SubmissionStatus.COMPLETE`, `2026-12-07 18:23:15 UTC`).
- **Live Public LB:** **`0.7828`** (**`+0.0682`** oproti `Phase 3d` `D2_v2_c10_c4b = 0.7146`, rozdíl vůči `[b12-dev280-nested] = 0.7909` činí `-0.0081`).
- **Validace souboru `submission.csv.zip` (`276.3 MB`):** `rows=1000`, `unique_ids=1000`, `valid_json=1000/1000`, `non_empty=1000/1000`, `total_curves=5706`, `min/med/max_curves=1/5.0/26`.
- **SHA-256:** `f9dfa9c19e96821a19f1753ef808a183d8c114fd65b760c5efbcfc643ebced65`.
- **Dvoufázový běh na Kaggle `2x T4`:** Part 1 (`adamppal/rogii-sub-phase4b-p4b4`, `428/1000` největších vrtů za `11.4h`) -> Part 2 (`adamppal/rogii-sub-phase4b-p4b4-part2`, zbývajících `572/1000` vrtů za `212.1 min` / `3.54h`).
- **Další spuštěný běh:** `Phase 4b+` 4-ramenná párová ablace (`adamppal/rogii-phase4b-plus-ablation`) na Kaggle `2x T4`.

## 2026-12-11 — Phase 5 pipeline (CPU-only build + mock verification)

No GPU run yet. Added and locally verified (`.venv`, Python 3.9, no torch):
- `src/phase5_infer.py` whole-well inference: 1600 px windows, ±64 context, V-flip TTA, seam stitching, identity slot packing. Mock end-to-end PQ `> 0.95` on a stem/jump/wrap curve.
- `src/phase5_streams.py`: four stream union (`query_instance`, `mcf_k2`, `c4b_c10`, `c4b_ens`) + 3 fusion features.
- `scripts/train_phase5_fusion_ranker.py --mock`: b11 OOF + nested thresholds + 10k paired bootstrap path (synthetic records).
- `scripts/phase5_selftrain.py --mock`: clean-window selection + 70/30 replay.
- `scripts/audit_phase5_eval_sub_parity.py --mock`: `max_abs_pq_diff = 0.0`, 100 % agreement.
- `scripts/kaggle_sub_phase5.py --smoke-synthetic`: resume, partial zip, all format limits.
- `scripts/run_pc_autopilot.sh`: one-command WSL2 gate (SHA checks, pytest, smoke, overfit > 0.90, optional full train + fusion).

Tests: `185 passed, 11 skipped` locally (`423 s`, macOS, no GPU) (`torch` paths skip on macOS).

## 2026-12-11 (later) — autopilot hardening + no second v2 pass

- `make_full_well_map_fn` reuses the frozen `p4b` uint8 maps (`v2_c10`, `valley_u8`, `mult2_u8`) for Phase 5 windows: slice-then-float (a full-well float32 triple would be ~840 MB) and `1/255` scaling. Fusion ranker and submission no longer run a second full-well `v2` model.
- `infer_well` now propagates `curve_objs` (mean query `p_obj` per stitched chain); fusion `query_p_obj` was previously a fake `1 - 0.01*i` ramp.
- `scripts/run_pc_autopilot.sh`: every hard abort writes `SUMMARY_FOR_AGENT.txt`; long steps (`train`, `fusion`, `parity`, `selftrain`, `submit`) record `STATUS_*` instead of killing the summary; submission is skipped when `sample_submission.csv` is absent.
- New CPU test: `make_full_well_map_fn` slice/scale/clamp.

## 2026-12-12 — A6000 first gate run: 48/51 passed, 3 torch failures fixed

`tests/test_window_query_segmenter_torch.py` on the RTX A6000 (5/8 passed). All three were harness/module bugs, not model bugs:
- `_focal_bce` used `torch.sigmoid` with only `torch.nn.functional` imported -> `NameError` inside `window_query_loss`. Added the lazy `import torch`.
- `test_multiscale_attention_shapes_and_memory_contract` ran `model(x)` under `torch.no_grad()` and then called `.backward()`. Forward is untouched (it does not detach `mem`); the test now builds the graph and wraps only the token-count encoder pass in `no_grad`.
- `test_padded_window_keeps_model_and_gt_masks_aligned` compared `(1, n_queries, 64, 80)` with `(1, k, 64, 80)`; it now asserts batch `[0]` and spatial `[-2:]` only.

New `tests/test_phase5_lazy_imports.py` walks the AST of every Phase 5 module and fails if a function uses `torch`/`timm`/`cv2`/`pd`/`ortools` without an import in its own or an enclosing scope. This class of bug is invisible on the CPU-only Mac, so it now fails locally. Autopilot step 4 runs it.

## 2026-12-12 — A6000 run 2: mask-loss plateau, WSL2 RAM blow-up, 49 h ETA

First live Phase 5 run (commit `3d263ad`, RTX A6000 46 GB, WSL2, Py 3.14). All 60 tests and the smoke passed, then the overfit run plateaued and WSL2 died at step ~100.

Measured: smoke `14.755 s/window`, `peak_vram 10.443 GB`, `est_full_run_hours 49.18`, attention `29 592` tokens at `(16,32)`. Overfit: `dice 0.992 -> 0.940` over 100 logged steps, `gt=24..34`, GPU-Util 22 %, VRAM 17.3 GB, then `vmmemWSL 36.7 GB` -> Windows Resource-Exhaustion-Detector.

### 1. `dice` plateau (root cause: focal dominated Dice + 37 optimizer updates)

`window_query_loss` summed an **un-normalised** focal term over the whole decoder grid. A curve band is ~0.2-0.5 % of the grid, so ~99.8 % of the focal mass was background: every logit was pushed to -inf in a few steps and the Dice term lost its sigmoid gradient (`dice` is reported as `1 - coefficient`, so `0.94-0.99` = coefficient 0.01-0.06).

Second, and equally important: the overfit gate ran with `grad_accum=8`, so 300 "steps" were **37 AdamW updates**.

Fixes:
- focal is now class-balanced: foreground cells are scaled by `n_neg / n_pos` (capped at 1000), i.e. the usual `BCEWithLogitsLoss(pos_weight=...)`. `parts["pos_weight"]` is logged.
- mask loss is computed in **fp32** (bf16 sums over ~4e5 cells/query are not trustworthy) and Dice is vectorised over all matched pairs (removed ~170 per-pair `.sum()` CPU syncs per step).
- `parts["dice_coef"]` is logged next to `dice`.
- gates (`smoke`, `overfit`) always use `grad_accum=1` (`effective_grad_accum()`); the long `train` keeps `--grad-accum`.
- overfit/smoke log `rss` so host-RAM growth is visible before it kills WSL.
- `window_query_loss` now warns once if a single window has more GT curves than queries. `gt=24..34` is **per window** (batch is always 1), not a batch sum; 34 < `N_QUERIES=36` so nothing was unmatched in this run.

### 2. WSL2 RAM blow-up

- `PYTORCH_CUDA_ALLOC_CONF` is no longer hard-coded to `expandable_segments:True`. `apply_alloc_conf()` keeps it on native Linux, forces `expandable_segments:False` on WSL (`platform.release()` contains `microsoft`/`wsl`), and strips an inherited `expandable_segments:True` (the documented `CUDA_ERROR_UNKNOWN` in `cuMemSetAccess`).
- Overfit caches windows as **float16** (16 x 169 MB -> 1.4 GB) and the prepared list keeps one tensor per window; `gc.collect()` after preparation.

### 3. Throughput (49.2 h -> target 10-14 h)

- `cudnn.benchmark=True` was tuning **every distinct well width/height**. Windows are now padded to fixed `(h, w)` buckets (`_bucket_hw`, 576-row / 256-col buckets -> 1728/1152/576 x ~3584) before the model, so autotuning happens a handful of times. Padded cells are already excluded by `valid`/`crop_hw`.
- train mode gets a uint8 `(v2 maps, RGB crop)` **LRU disk cache** (`V2DiskCache`, `--v2-cache-gb`, default 20 GB, autopilot passes 40 GB). `np.savez_compressed` keeps a 1728x3500 window at a few MB, so warm steps skip the TIFF decode and the tiled v2 forward. `--v2-cache-dir` still uses the float16 cache for smoke/overfit (accurate ridge for the snap).
- TF32 matmul/cudnn + `set_float32_matmul_precision("high")`.
- smoke now measures cold and warm passes separately and reports `data_seconds_per_window`, `step_seconds_per_window`, `est_full_run_hours_cold`; `est_full_run_hours` is the **warm** number (`estimate_basis: warm_cache`), which is what the 3-epoch budget must use.
- `_window_arrays` crops before `convert` (avoids a second full-image RGB copy; Pillow still decodes the whole TIFF, which is why the RGB cache matters).

### 4. Frozen-`v2` stacking shift

`augment_v2_channels()` jitters `[v2_c10, valley, mult2]` only: per-channel scale 0.85-1.15, ±0.02 shift, 0.02 noise, 10 % channel dropout (zeroing). It is called **only in `mode="train"`**; overfit, smoke, inference and the submission path never call it (`--no-augment` disables it). This stops Phase 5 from leaning on in-sample sharpness of the `b01..b10` v2 maps.

### Verification

- `tests/test_window_query_segmenter_torch.py::test_loss_recovers_sparse_masks_in_a_few_steps`: 1.3 % foreground, 6 queries, 120 Adam steps -> `dice_coef > 0.5` (the old loss sits at ~0.01). The file now runs locally too (separate `numpy<2` venv).
- New CPU tests: `_bucket_hw`, `effective_grad_accum`, `default_alloc_conf`/`apply_alloc_conf`, `V2DiskCache` roundtrip + LRU eviction, `augment_v2_channels` channel isolation/dropout.

## 2026-12-13 — A6000 run 3: `mean_pq = 0.0000` on the overfit gate

The overfit gate (16 windows, `gt=24..34`, 300 steps, `lr=2e-4`) returned `mean_pq = 0.0000` at 100/200/300 while `dice_coef` only moved `0.008 -> 0.124` (`pw = 454..1000`). Five independent causes, fixed in the order the brief required:

### 1. Oracle decode check (proved the decode path first)

`oracle_decode_pq()` in `scripts/train_phase5_query_inst.py` feeds the **GT** instance masks of exactly the overfit windows through the same `decode_masks_to_curves` + `score_window_pq` used by the eval. If GT masks cannot score `mean_pq > 0.95`, no model can pass the gate and the bug is in decode/coordinates/thresholds. It runs before the loop, is written to `phase5_overfit_report.json` (`oracle_check`), and hard-fails the run below `--oracle-threshold` (default `0.95`, `0` disables). A synthetic CPU regression test covers a fractional-slope curve (`tests/test_train_phase5_query_inst.py::test_oracle_decode_pq_recovers_synthetic_gt`).

### 2. Eval used the EMA, not the model

With `EMA_DECAY=0.9985`, the EMA after 300 steps is still ~initialisation. Overfit evaluation now runs the **raw `model`** (`evaluate_windows` restores the previous train/eval mode instead of forcing `train()`), and the final `phase5_overfit_model.pt` is saved next to the EMA.

### 3. `pos_weight = 454..1000` replaced by point-sampled BCE + Dice

A curve band is ~0.1 % of the decoder grid, so a whole-grid mean BCE is ~all background and the huge `pos_weight` destabilises the logits. `window_query_loss` now uses the Mask2Former recipe: `MASK_LOSS_NUM_POINTS=12544` point samples per matched mask, half stratified onto GT foreground and half uniform (`_stratified_point_coords`, `_grid_sample_points`), then a mean over the two strata (class-balanced without a large weight) plus the existing Dice and objectness focal. The objectness focal `alpha` defaults to the realised positive fraction `clamp(k/q, 0.1, 0.9)` so ~30 matched queries are not suppressed. This keeps our sigmoid-per-query architecture and the Hungarian matcher; no softmax over classes, no Meta COCO weights, `convnext_base.fb_in1k` [MIT] stays.

### 4. Representative gate set, 1200 steps, warmup + constant LR

- `_select_overfit_samples(..., stratify=True)` round-robins curve-count buckets (`1-2`, `3-4`, `>=5`) and takes the hardest window inside each, so the gate is not only the 24-34 curve extremes. `stratify=False` keeps hardest-first for smoke timing.
- Overfit defaults: `--overfit-windows 8 --overfit-steps 1200 --overfit-eval-every 200`.
- `_make_optimizer` puts the pretrained backbone in its own param group at `lr * --backbone-lr-mult` (default `0.15`); `_lr_lambda` does linear warmup (`--warmup-steps 100`) then **constant** LR for overfit (cosine only for the long train). The old cosine-to-`1e-6` dropped the LR before the random decoder could move.

### 5. Budget audit: fixed warm pool instead of 12 000 fresh windows

`est_full_run_hours` (2.77 h warm) assumed all `3 * 4000` windows were warm, but two 4k draws from ~194k windows overlap by ~80, so every epoch was cold (~38 h). `_select_train_pool` now draws **one** weighted pool (`--windows-per-epoch`), persists it to `phase5_train_pool.json`, warms the uint8 cache once, and reshuffles the same pool every epoch. The smoke estimate is now `pool*cold + epochs*pool*warm` (`estimate_basis: pool_once_then_warm_cache`, with `est_full_run_hours_cold` = the pessimistic `pool*epochs*cold`) and reports `train_plan.optimizer_steps`.

At the measured `11.45 s` cold / `0.831 s` warm on the A6000, autopilot defaults `5 epochs x 2400 pool, grad_accum 4`: cold 7.6 h + 5 warm epochs 2.8 h = **10.4 h**, `3000` optimizer steps. The pool is truncated at 90 % of `--v2-cache-gb` (40 GB holds ~2400 compressed windows).

### Diagnostics in every eval

Each overfit eval now logs `mean_pq`, `passed`, `pred/win`, `gt/win`, `sel/win`, `p_obj min/mean/max`, `mask_prob_max` and the LR, and the per-window rows (PQ, `n_pred_curves`, `n_gt_curves`, selected masks, `p_obj`, `mask_prob_max`) are stored in the report. A `0.0` is no longer uninformative: zero masks selected, zero decoded curves and wrong geometry look different.

## 2026-12-13 — Single-instance decoder + faster window/cache path

Follow-up on top of `d07d260`, driven by the per-window decode/listen path rather than the loss:

### Decoder: one query = one instance

`trace_mask_polylines(..., single_instance=True)` is now the default used by `decode_masks_to_curves`. A query mask is one instance, so it is traced as a single row-ordered path (`_trace_single_instance`) instead of the legacy multi-track tracker that was built for masks painting several crossing curves. Inside the path:

- a narrow run is followed on its **centre** (`0.5*(s+e)`), not clamped to the previous x, so a slanted band keeps its centreline;
- a run that is a local x-extremum (previous and next row on the same side) is emitted at its **outer end**, so a spike keeps its apex;
- a wide run (near-horizontal jump/wrap seam) is emitted as `(entry,y) -> (far,y)` so the transition stays inside one part (no `None`), and consecutive rows of the same thick seam are merged into one segment **centred on the merged rows** (`mid_y`). Without the centring a 3-px horizontal line covered mask rows 79/80/81 and the whole jump sat at full-res y=316 instead of y=320, exactly on the `TAU=4` boundary: the end-to-end infer fixture dropped to PQ `0.6777`. With centring it is back to `1.0`.

`single_instance=False` keeps the legacy multi-track tracer (the crossing test uses it explicitly). New CPU oracle regressions score GT-ish masks through the exact decode: short spikes 20-40 px, long spikes 60-200 px, slanted/steep curves and a wrap jump all hit `pq > 0.96` with one curve and no `None` gap.

### Cold/warm data path

- `_read_rgb_crop` reads only rows `[y0, y1)` with `tifffile` + `zarr`; any layout it cannot prove plain (missing libs, gray/palette/CMYK, width mismatch) falls back to Pillow. Old `Image.crop` decoded the whole tall TIFF per window. `tifffile` [BSD-3] and `zarr` [MIT] are optional deps; the fallback keeps results identical.
- `_warm_window` fills the uint8 train cache only (no 7ch float input, no GT targets), so the one-time pool warm pass is cheaper and warm epochs do not build what they immediately rebuild.
- Train mode never writes the unbudgeted float16 per-window `.npz` cache; only the budgeted `V2DiskCache` (uint8) touches disk.
- `V2DiskCache`: a hit refreshes the file mtime (real LRU), and overwriting a key subtracts the old size instead of double-counting bytes.
- `build_window_index` cache now records the sorted batch list and a digest of the well IDs, so an index built for `b01` is not reused for a same-sized `b02`/`max_wells` subset.

### GPU knobs

`cudnn.benchmark` stays `True` (the measured `0.831 s/warm` was taken with it and `_bucket_hw` limits autotuning to a few shapes); `set_per_process_memory_fraction(0.90)` leaves WSL/WDDM headroom (peak was 10.8 GB of 46 GB, so it never binds).

### Verification

CPU `214 passed, 13 skipped` (`test_claude_diagnostics` and `reeb_v9_fast` timing assertions flake under parallel load and pass alone); torch `9 passed`. End-to-end `infer_well` fixture back to `pq > 0.95` with TTA and seam clipping.
