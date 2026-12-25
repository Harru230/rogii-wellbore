# Strategy Synthesis & Roadmap to `0.885+` (Top 8)

Consolidated blueprint integrating **5 independent technical reviews** (`Claude #1`, `Claude Opus High`, `Fable 5.1 High`, `Carbon High`, `GLM-5.3 Max`) and our verified **Phase 2b & 2c empirical measurements** (`phase2b_b12_ablation_report.txt`, `phase2c_png_oracle_report.txt`), stored permanently on disk before `/compact`.

> [!IMPORTANT]
> **Epistemic Hygiene Rule (Treat All External LLM Proposals as Unverified Hypotheses):**
> Never accept unverified claims from external reviews blindly — especially older/noisier proposals from `GLM-5.3` (e.g., `ASPP` bottleneck bloat, `3px` emission stride without checking `TAU=4`, isotonic logit calibration before verifying OOF curves, or unguarded duplicate dropping). Always verify against `src/curve_pq.py` / `src/tracker_reeb.py` and keep changes **only** when proven by isolated `[nested]` `140 -> 140` paired bootstrap (`delta >= +0.002, P > 0.95`):
> - *Example caught:* GLM's `FM5` claim that zone interior pixels aren't emitted was factually false (`_zone_bridge_pts` in `tracker_reeb.py:642-676` already emits zone pixels!).
> - *Example caught empirically:* Phase 2c proved unguarded `cov>=0.60` window dedup (`P3a`) *hurt* PNG (`-0.0058`, `P=0.0008`), and Phase 2b proved both hard 2D ridge gating (`B2: -0.0411`) and heuristic `v8` interp/linking (`B3: -0.0135`) *hurt* on real `prob2x`.

**Deadlines & Completed Phase 2b Outcome:**
- **Dec 3 Gate (`0.65–0.70+`):** Cleared 4 days early (`resnet34d` 6ep `[b12-dev280-nested] = 0.7030`).
- **Dec 18, 20:00 CET:** Hard experiment freeze (reproducibility verification only, Rule B.7: MIT / BSD / Apache-2.0 only).
- **Dec 21, 00:00 CET:** Final submission deadline (Top 8 live threshold `0.8812`, Top 1 `0.9029`).
- **Completed Phase 2b (`adamppal/rogii-phase2b-b12-ablation`, `336.6 min` on `2x T4`):**
  - `B0_v7_ref (0.65,0.42)@0.74` remains `[nested]` winner at **`0.7030`** (`SE=0.0148`).
  - `B1_upper = 0.7016` (`-0.0014`, `P=0.2417`; `(0.78,0.55)@0.78` hits `0.7041` in-sample with `+1,359` matches but `+1,748` extra fragments).
  - `B2_ridge2d = 0.6605` (`-0.0411`, `P=0.0000`; thinning gained `+2,960` matches `[38,200->41,160]`, confirming un-merging potential, but hard binary zeroing broke turns `[frag_unmatched 7,556->10,681]`).
  - `B3_v8 = 0.6895` (`-0.0135`, `P=0.0000`; `mean_p>=0.14` interp & loose linking added `+1,637` spurious).
  - **Action immediately after `/compact`:** Push clean 6-epoch Public LB submission using frozen **`B0_v7_ref` `(0.65,0.42)@0.74`** (`resnet34d_b01_b10_ema.pt`), AND run the `prob2x` exact `missed` + oracle diagnostic (`O_mask`, `O_ranker_win`, `O_both_mult`, `O_linker`).

---

## 1. Six Exact Metric Invariants (`metric.py`, `I1–I6`)

Verified in `src/curve_pq.py`, `src/metric_native.rs`, and Phase 2c (`n=415` real `b12` GT wells):

1. **(I1) Bag-of-Parts Semantics Inside Each `1600 px` Window:** `_prepare_sampled` collects ALL `None`-separated segments of a predicted curve within window `zc` (`MIN_LEN = 50 px` per contiguous part inside the window) into a single `_Curve(pts)` point cloud. Piece order does not matter; `None` separators do not create interpolated penalty points (`2a_jumps_replaced_by_null = 0.9843` vs `2b_jumps_split_sorted = 0.8085`).
2. **(I2) Denominator Identity & `1/3` Recall Threshold:**
   - Because `missed = n_g - pairs` and `spurious = n_p - pairs`, the denominator satisfies:
     `pairs + 0.5 * missed + 0.5 * spurious ≡ 0.5 * (n_g + n_p)` (the matched pair count `p` cancels completely!).
   - Every predicted piece `>= 50 px` surviving inside an active window adds `+0.5` to `0.5 * (n_g + n_p)` whether matched or unmatched.
   - At `P = 1.0`, `F = 2R / (1 + R) >= 0.50  <=>  R >= 1/3` (a single GT curve split into `>= 3` fragments inside a `1600 px` window gives `1 missed + 3 spurious`!).
   - Since `metric.py` scores with `weighted=False` (confirmed in `src/curve_pq.py`), every active `1600 px` window has equal weight regardless of curve count — single-curve windows suffer harshly from spurious fragments or over-strict confidence pruning.
3. **(I3) Global `y = 1600*k` Anchoring Known at Test Time:**
   - `metric.py` loops `ya` from `math.floor(zone[:, 1].min() / 1600) * 1600` in steps of `1600` clipping all `zone` boxes together. Thus **all internal window boundaries `y = 1600, 3200, 4800, ...` are 100% known on test images without knowing `zone`!**
   - **Critical traps verified in unit tests & code:**
     - Horizontal segments sitting literally on `y = 1600*k` satisfy both `y <= ya+1600` (window `k-1`) and `y >= ya` (window `k`), so `slice_curves_by_window` must emit them to BOTH windows when `|y - 1600*k| <= 1e-4`.
     - Never insert an artificial `None` (including `cap_part_length`) within `60 px` of any `y = 1600*k` boundary (`y mod 1600 in [600, 1000]` only), or `_clip_window` will silently discard `< 50 px` end-stubs!
4. **(I4) Free Duplication of Shared Stems & Silent Merges (`38.01%` of PNG Reeb Arcs!):**
   - Phase 2c proved on 210 PNG wells (`7,267` windows): **`38.01%` (`82,314 / 216,546`)** of atomic Reeb arcs have `>= 2` GT curves within `TAU = 4.0 px` over `>= 30%` length, and **`53.8%` (`5,197 / 9,666`)** of all missed PNG GT curves are `1_stolen_in_assign`!
   - When 2 GT curves share a stem `S` (either `2->1->2` merge/split OR a `2–3 px` silent merge), duplicating `S` into **both** output curves `S + A'` and `S + B'` gives `P = 1.0, R = 1.0, F = 1.0` to **both** GTs instead of `1 pair + 1 missed = 0.667`.
   - Furthermore, on ambiguous X-crossings (`p_link in [0.30, 0.60]`), **bag hedging** (`pred1 = A_top U A_bot U B_bot`, `pred2 = B_top U A_bot U B_bot` via `None`) guarantees `P = 2/3, R = 1.0 => F = 0.80` for BOTH curves regardless of which branch was true (beating hard-assignment expected value whenever `p_correct < 0.60`)!
5. **(I5) Empirical Proof of Slot Recycling & DP Simplification (`[b12-oracle-415]`):**
   - Verified across all **415 real `b12` GT wells** using official `metric.py`:
     - `0_gt_identity`: `1.000000` (`21,124,363` pts)
     - `1_gt_slot_recycled_perm` (slicing at `y = 1600*k`, randomly permuting IDs in each window, packing via `None`): **`0.999993`**, needing **`median=4.0, p95=22.0, max=26` slots/well** (completely eliminates the `MAX_CURVES = 300` bottleneck against headers/legends!).
     - `3_gt_dp_0.5px`: **`0.999995`** (`-0.9%` pts); `4_gt_dp_1.0px`: **`0.999960`** (**`-41.5%` pts -> `12.35M`**), eliminating `MAX_POINTS = 5,000,000` risk.
6. **(I6) Optimal `(curve, window k)` Retention Criterion:**
   - Adding/keeping segment `s` in window `k` strictly improves `PQ_k` iff its expected marginal Hungarian gain `ΔM_k = E[F * I(match)] > 0.5 * PQ_k` (~`0.38–0.43` at `PQ ~ 0.76–0.86`). Window-level pruning (setting dropped windows to `None` while keeping good windows of the same curve) is 100% valid and directly optimizes `(I2)`.

---

## 2. Confirmed Root Causes in `src/tracker_reeb.py` (`v7`) & Empirical Lessons from Phase 2c

1. **Bug A — Truncated Zone Extrapolation (`dy_ext = min(dy, 6.0)` at `tracker_reeb.py:576`):** On shallow crossings (`50–80` rows tall), extrapolating only `6` rows stops on the input side of the crossing and swaps curves (`51.0%` `mixed_multi_gt` spurious on PNG!). Fix: smooth macro-slope fit over `32–48 px` + extrapolate across full `dy_ext = dy` (and replace angle head with `v2` arc-chords).
2. **Bug B — Destructive Pass-2 Shared-Stem Deletion (`is_junc[chains_runs[cid]] = True` at `tracker_reeb.py:476`):** Dissolving up to `1,200` rows of a shared stem deletes the stem geometry and fuses all crossing curves in that depth band into a huge blind super-zone (`ang_w -> 0`, `x_lin` chords drift `> 4 px`). Fix: **never delete shared stems into `is_junc`**; emit their exact pixels with multiplicity/capacity `k >= 2` in `SimpleMinCostFlow` so both/all curves keep exact centerline coordinates!
3. **Bug C — 1-to-1 Zone Matching Without Duplication:** Leaves unbalanced `2->1` / `1->2` shared stems as `53.8%` `1_stolen_in_assign` (`P0_reeb_v7` vs `OL1_zone_oracle` = `+0.0332` on `dev60` / `+0.0232` on `unseen150`, `P=1.0000`).
4. **Empirical Lesson from Phase 2c (`P3a` / `P3b` Failure on Unguarded Overlap Dedup):**
   - Unguarded window dedup dropping/merging shorter segments within `<= 2.8 px` (`>= 65%` overlap) **hurt** on PNG (`0.8630 -> 0.8572`, `P=0.0008`, `missed/w 0.96 -> 1.04`) because real distinct GT curves often run parallel `2–3 px` apart!
   - **Rule:** Never drop/merge overlapping parallel pieces without either (a) a `v2` **`count_head < 1.5`** guard (`GLM-5.3 / Opus`), OR (b) `prob`-gap/branch evidence showing it is genuinely a duplicate edge / broken piece of the *same* single curve (`cov >= 0.85` at `<= 1.8 px` with `len_i < 0.40 * len_j` validated strictly `[nested]`), OR when `count_head >= 1.5`, **intentionally emit it twice**!
5. **Subpixel Multi-Peak Extraction on Continuous `prob2x` (`v1` & `v2`):**
   - At `σ_c = 1.5 px` and `d = 3.0 px`, binary thresholding above `lo = 0.35–0.42` blurs both curves into one run (`GT label = 0.607` at midpoint!), yet the continuous probability profile still contains 2 peaks separated by a valley (`0.86 vs 0.55`).
   - Fix: binomial smooth `[0.25, 0.5, 0.25]` + gentle transverse deblur `P_sharp(y,x) = clip(P - 0.30*(P(x-1) - 2P(x) + P(x+1)), 0, 1)`, lower hysteresis `lo ≈ 0.22–0.28`, split wide runs (`w > 4`) at local minima (`prom >= 0.035`), parabolic subpixel peaks `x_hat = x + 0.5*(P[x-1]-P[x+1])/(P[x-1]-2P[x]+P[x+1])` (and column-wise `y_hat(x)` on near-horizontal segments/wrap bridges without multi-x valleys).

---

## 3. Immediate Next Step After Phase 2b: Neural `prob2x` Exact Diagnostic (`b12-dev280`)

Before building `b11` GBDTs, run ONE clean `prob2x` diagnostic on `b12-dev280` (`y=0`-aligned windows using exact `_PartsIndexed` / `metric.py` parity) measuring:
1. **Disjoint 7-bucket `missed` waterfall:** `edge_minlen (<120px info)`, `neural_fn (R_p20 < 0.35)`, `hyst_thresh_fn (R_hyst < 0.35)`, `reeb_absorbed_or_minlen (R_raw < 0.35)`, `ranker_filtered`, `shared_stem_stolen (F >= 0.5 but lost assign)`, `chimera_id_switch (Rec>=0.35, Prec<0.55)`, `over_fragmented` — plus **GT Hole Census** (`p < lo` runs `>= 3 px`) and **matched-pair `F` distribution (`p10 / p50 / p90`)**.
2. **Clean Non-Hallucinating `prob2x` Oracle Ceilings (with `purity >= 0.65` + `_zone_bridge_pts` intact!):**
   - `O_mask(lo ∈ {0.20, 0.30, 0.42})` (`2 * cov / (1 + cov)` with `prec = 1`),
   - `O_ranker_global` vs `O_ranker_win` (isolates window segment truncation + `unannotated_ink` ceiling),
   - `O_both_1to1` vs `O_both_mult` (`purity >= 0.70`, cloning shared stems `>= 2` GTs to measure exact `I4` ceiling vs silent pixel merges `O_mask - O_both_mult`),
   - `O_linker_mult` (oracle linking of clean arcs + standard Stage-2 on unannotated/noise + nested `min_conf` ranker).

---

## 4. Diverse Architecture `v2`: `convnext_tiny.fb_in1k` (Colab `A100`, `206.17` CU Ready -> Kaggle `2x T4`)

### Critical T4 Deployment Guards
- **Train strictly in `fp16` with `GradScaler`** (NEVER `bf16` — ConvNeXt activations can overflow T4's `65,504` fp16 max into `NaN`!).
- Keep `LayerNorm2d` inside ConvNeXt blocks in `fp32`; in full-res `stem_s1`/`stem_s2` branches (`768x1792`), use **fusable `BatchNorm2d`** (`batch_size >= 4`) instead of `GroupNorm` (`0 ms` inference overhead on T4).
- Flip aug rule: if `H-flip` or `V-flip` is used, swap/negate directional offset & wrap channels consistently.

### Multi-Task Output Heads (Full-Res, Minimal Inference Cost)
1. **`ch[0]` `center_10` (`σ_c = 0.90–1.00 px`):** Sharp peak separation (`d=3 px` valley drops `0.607 -> 0.249`); weighted BCE+Dice (`1 + 1.5 * 1[wrap] + 1.0 * 1[d1+d2 <= 6px]` + **`2–3x` hard-negative BCE weight** on `v1` `unannotated_ink` / grid FP regions inside `zone`).
2. **`ch[1]` `center_15` (`σ_c = 1.50 px`):** Directly blendable in fp32 logit space with `v1 resnet34d` for stable hysteresis recall!
3. **`ch[2]` `inter_curve_valley` (`separator`):** Saddle target `exp(-(d1-d2)^2/(2*0.8^2)) * exp(-max(0, d1+d2-2.0)^2/(2*3.5^2)) * 1[d1+d2 >= 1.8]` between two distinct GT curves -> subpixel thinning uses `P_eff = P_center * (1 - 0.85 * P_valley)`.
4. **`ch[3..5]` 3-Way `count_head {0, 1, >=2}` (or `shared_stem_mult2` + `crossing_junc`):** Number of distinct `>4 px`-separated GT curves within `3 px` -> drives free stem duplication `(I4)`, dedup guard (`count < 1.5`), and `SimpleMinCostFlow` edge capacity `k = 2`.
5. **`ch[6]` `in_zone_prob`:** Trained on ALL crops including **~20% unmasked header/legend/margin crops** (while curve heads remain `zone`-masked) -> cleanly suppresses out-of-zone headers at test time!
6. **`ch[7]` `jump_head` & `ch[8]` `bridge_head`:** Dedicated targets for horizontal wrap connectors (`150 <= |dx| <= 3200, |dy| <= 35`) and dashed-curve `null` gaps (`<= 300 px`).
7. **`ch[9..12]` Oriented Arc-Chords `(u_x+, u_y+, u_x-, u_y-)` at `Δs = ±12 px`:** Replaces noisy `(cos 2θ, sin 2θ)` (`19.3°` error on turns). Normalized vector to `s ± 12 px` along the curve: stays bounded in `[-1, 1]`, preserves direction across horizontal wrap jumps, avoids flipping to `90°` at sharp zig-zag apexes, and `||u+|| -> 0` detects true curve terminations!
- **Training setup:** `~50%` hard-crop oversampling centered on shared stems, crossings, wrap jumps, and dashed regions; `8 epochs` `OneCycleLR`, `EMA = 0.999`, optional `ASPP` lightweight dilation in bottleneck for wide horizontal wrap context.

---

## 5. Unified `b11` GBDT Linker + `SimpleMinCostFlow` + 2-Round Window Ranker

All meta-models train **exclusively on untouched `b11` (`~500` OOF wells)** using 5-fold CV grouped by well (`LightGBM`, MIT + isotonic calibration):
1. **GBDT Edge Linker (`P_edge ∈ [0,1]`, 3-class: no-link / interp-bridge / `None`-bridge):**
   - Candidate edges: `(in -> out)` zone pairs, vertical/diagonal gaps (`dy <= 600`), pass-through merge->split stem pairs, and bidirectional wrap jumps (`150 <= |dx| <= 3200`).
   - Positive label iff same GT covers `>= 75%` of both arcs in `s`-order with **zero intermediate detected arc of that GT in between**.
   - Key features: multi-scale kinematics (`4, 12, 30 px`), arc-chord agreement `<u+, dir>`, probability/valley/jump/`.tif`-ink integrals along bridge, `count_head` in zone, Lab `ΔE`, stroke width FWHM, dash-periodicity autocorrelation, and **competition rank & logit margin** vs 2nd-best candidate!
2. **Wrap-Around Physics Features:** Track boundary rails `[x_L, x_R]` from vertical `.tif` grid projection + endpoint histogram; **deterministic slope sign invariant** (`R->L` jump requires `dx/dy > 0` at both ends, `L->R` requires `dx/dy < 0` at both ends); cylindrical unwrapping `x_in + W_t`; **multi-wrap periodicity prior** `y3 + (y3 - y2)`; grid-subtracted 3-neighbor `.tif` Viterbi bridge (emit `None` unless clear track exists).
3. **Global Solver (`ortools.graph.python.min_cost_flow.SimpleMinCostFlow`, Apache-2.0):**
   - Split each arc `a_i` into `(i_in -> i_out)`; add a **2nd clone edge** (`cap=1`) wherever `mean(p_mult2) > 0.25` so shared stems duplicate without deleting coordinates; transition cost `-logit(p_ab) + tau_0`; birth/death cost `+0.5 * beta_split`; apply bag hedging (`I4`) on ambiguous `p ∈ [0.30, 0.60]` X-crossings.
4. **2-Round `(curve, window k)` LightGBM Ranker (Trained ONLY on 5-fold OOF Linker outputs on `b11`):**
   - Round 1 regresses standalone `F * I(F >= 0.5)` inside window `k`.
   - Round 2 orders window curves by Round-1 score and computes **sequential marginal Hungarian gain `u_{p,k}`** (`0.0` for duplicates & `unannotated_ink`, `~0.90` for second GT on shared stem, `~0.88` for faint dashed solo GTs!).
   - Filter per `(curve, window k)` using `(I6)` (`u_{p,k} > tau_win ≈ 0.38`), suppress out-of-`in_zone` headers, apply `dp=0.3–0.5 px`, `cap_part_length` strictly away from `1600*k ± 60 px`, and pack via Slot Recycling `(I5)`.

---

## 6. Kaggle `2x T4` `< 9h` Runtime Budget & Calendar to Dec 18 Freeze

- **Verified baseline runtime:** `rogii-infer-v1-reeb.log` ran `1,000` test wells at `1x` TTA on `2x T4` in **`3.39 h` (`12.2 s/well`)**!
- **Ensemble `v1 + v2` on `2x T4` (`< 9 h` budget):** Run `1x` pass per model (= exact same GPU forward count as `2x` TTA on one model -> `~4.5–6.0 h`), 2 independent GPU worker processes (`cuda:0`, `cuda:1`) pulling from an **LPT queue (`H * W` descending)**, streaming `6,400 px` vertical strips (`RAM < 1.5 GB` even on `180k` wells), and white/out-of-track column skipping. Verify fp16 vs fp32 `ΔPQ < 0.002` on 20 dev wells.
- **Concrete Execution Order:**
  1. Finish Phase 2b logging + Public LB calibration submit for 6ep `resnet34d` (`~0.71+`).
  2. Run `prob2x` exact diagnostic + `O_mask / O_both_mult / O_linker / O_ranker_win` on `b12-dev280` (AND launch `v2 convnext_tiny` training on Colab `A100` in parallel).
  3. Implement 2D Subpixel Multi-Peak Extraction + Zone `dy_ext=dy` + Shared-Stem Duplication `(I4)` + Slot Recycling -> test strictly `[nested]` on `b12-dev280`.
  4. Generate 5-fold OOF `b11` predictions (once `v1+v2` weights freeze) -> train LightGBM Linker (`SimpleMinCostFlow`) + 2-Round `(curve, window)` Ranker -> verify `[nested]` on `dev280` & submit to LB.
  5. Single pre-registered unlock of `holdout135` near Dec 18 freeze (optional final GBDT refit on `b11 + b12`, strict frozen weights, clean reproducibility run).
