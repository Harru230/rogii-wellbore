# Pre-Registered Decision Rules — ROGII Wellbore Curves Recognition (`2026-12-05`)

All selection and post-`Phase 4b` engineering rules below were written and committed **before** running `Phase 4b` on `b12-dev280`.

---

## 1. `Phase 4b` Stage Selection (`b11` OOF `1-SE` Parsimony Rule)
Candidate stages ordered strictly from simplest (fewest learned stages/streams/features) to most complex:
1. `P4B_2_mcf_k2` (`EdgeLinkerGBDT` + calibrated `MCF k=2`, no Window Ranker)
2. `P4B_3_c10_rank2r` (`v2_c10` + 2-Round Ranker, single neural stream, no Linker/MCF)
3. `P4B_4_c4b_dual_rank2r` (`v2_c10 + ens_mix` + 2-Round Ranker, dual stream, no Linker/MCF)
4. `P4B_5_full_union_rank2r` (`MCF k=2` + `c4b_c10` + `c4b_ens` + 2-Round Ranker)

**Rule:** Choose the simplest candidate whose `b11` OOF PQ lies within **1 paired bootstrap SE** of the highest-scoring `b11` OOF stage. If all stages fall within 1 SE noise on `b11` (`n=160–180`), the simplest candidate wins.

---

## 2. `Phase 4b` Auto-Submit Gate vs. `D4` (`P4B_1_d4_ens_ref`)
Auto-submit at most **1** submission (`submission.csv.zip`, with exact `git_commit` + `SHA-256` manifest) ONLY if the `1-SE` winner clears on `b12-dev280`:
- **`delta_vs_d4 >= +0.0030` AND paired well-level bootstrap `P > 0.95`**.

---

## 3. Post-`Phase 4b` Roadmap Branches (Evaluated on `b12-dev280` Deltas vs `D4`)
1. **Override — Jumping-Lines Check (`|dx|>=150, |dy|<=35`):**
   - If `jump_win_mean_pq` is lower than `no_jump_win_mean_pq` by **more than `0.05`**, fixing wrap-around crossing/stitching (pure CPU work on tracker/Reeb) takes priority before everything else.
2. **Branch A (`delta_vs_d4 >= +0.010` and `P > 0.95`):**
   - `Phase 4b` becomes the pipeline backbone. Remaining time before freeze (`2026-12-18 20:00 CET`) focuses exclusively on robustness (ranker/linker regularization, calibration, reproducibility). **No new backbone (`v3`).**
3. **Branch B (`+0.003 <= delta_vs_d4 < +0.010` and `P > 0.95`):**
   - Keep `Phase 4b`, and pursue **one** isolated neural change only: adding/sharpening the **`count` head on `v1`** (to target `5_shared_stem_stolen` `34%` and `6_chimera_or_merged` `42%`) on an uninterrupted machine (`A6000`), keeping backbone & augmentations fixed.
4. **Branch C (`delta_vs_d4 < +0.003` or `P <= 0.95`):**
   - Primary pipeline remains `D4` (`1x v1 + 1x v2` EMA, `0.7300` stable across thresholds); `Phase 4b` is retained only as the 2nd diversity submission candidate, and remaining time focuses on robustness & reproducibility.

---

## 4. Final Two Submissions Policy (Locked Now)
1. **Submission 1 (Robust Anchor):** `D4`-type (`1x v1 + 1x v2` EMA) OR simplest `Phase 4b` variant clearing `>= +0.010` (`P > 0.95`).
2. **Submission 2 (Highest Expected Value):** Best higher-complexity pipeline (`Phase 4b` / count-head refinement).
- **Single Holdout Rule:** Both final submissions are selected **once** on `2026-12-18` using locked **`b12 holdout135`** (`135` wells) + `dev280` stability, **never** by Public LB score.
