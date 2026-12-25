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

---

## 5. `Phase 5` Standalone `b11` Eval Gate & Fixed 80-Window Set (`2026-12-14`)

Před spuštěním `7b/8` 4-stream fúze nebo případného Run 2 se vyhodnocuje samotný Phase 5 model (`epoch_1.pt` a finální `phase5_query_inst_ema.pt`) skriptem `scripts/eval_phase5_standalone.py` na pevné sadě **80 oken z `b11`** (20 vyčleněných vrtů, kanonický JSON: `configs/b11_standalone_eval_windows.json`). Měří se přímo oficiální `src/curve_pq.score_well(..., details=True)` (`mean_pq` a `spurious/okno`).

### 5.1 Pravidlo pro standalone `Curve-PQ`

| Standalone `mean_pq` (finální EMA na 80 `b11` oknech) | Verdikt | Akce |
|---|---|---|
| **`>= 0.73`** | **`CONTINUE`** | Pokračovat v Phase 5: spustit `7b/8` 4-stream fúzi (`b11` OOF na zbývajících 480 vrtech -> `dev280` párový bootstrap). |
| **`0.65 – 0.73`** (`0.65 <= pq < 0.73`) | **`AUX_STREAM_ONLY`** | Použít pouze jako **doplňkový stream** ve fúzi (`7b/8`) bez dalšího rozšiřování na Run 2; rozhodnout podle `dev280` bootstrapu. |
| **`< 0.65`** | **`CONSIDER_STOP`** | Zvážit stop Phase 5 a návrat k záložní pipeline **`P4B_5` / `ARM_2`** (`scripts/kaggle_phase4b_plus_ablation.py`). |

- **Tvrdá brána fúze (`7b/8` -> případný Run 2):** Run 2 se nespouští, pokud 4-stream fúze z Run 1 na `[b12-dev280-nested]` nepřekoná `P4B_5` (`0.7960`) minimálně o **`+0.010` (`>= 0.8060`)** s párovým bootstrapem **`P > 0.95`**.
- **Self-training na `test_images`:** vypnutý (`PHASE5_SELFTRAIN=0`).

### 5.2 Oddělení od tréninku fúzního rankeru (`b11`)

- Těchto **20 `b11` vrtů** (`80` oken) je **striktně vyčleněno** z tréninku fúzního rankeru `scripts/train_phase5_fusion_ranker.py` (`--exclude-b11-wells-json configs/b11_standalone_eval_windows.json`).
- Žádný z těchto 20 vrtů se nepřekrývá s 214 vrty v noční `b11_cache`. Ranker se trénuje na zbývajících **480 `b11` vrtech**.

```text
e4598702, e563bf8e, e5bfc8f4, e5c43940, e7244e24, e762d7fb, e791c799, e813a161, e8d75cef, e9a33fe4, ea937a5c, eb1f7b73, ebd6e851, ed3537ce, edc3f55e, ee31d440, eefa8dbe, ef190555, ef1bb271, f01da035
```

### 5.3 Pevný seznam 80 `b11` oken (`seed = 20261214`)

| # | `well_id` | `k` | `y_score0` | `y_score1` | `width` | `n_gt_approx` |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `e4598702` | 0 | 0 | 1600 | 1700 | 3 |
| 2 | `e4598702` | 18 | 28800 | 30400 | 1700 | 3 |
| 3 | `e4598702` | 36 | 57600 | 59200 | 1700 | 3 |
| 4 | `e4598702` | 55 | 88000 | 88919 | 1700 | 3 |
| 5 | `e563bf8e` | 0 | 0 | 1600 | 1650 | 7 |
| 6 | `e563bf8e` | 34 | 54400 | 56000 | 1650 | 7 |
| 7 | `e563bf8e` | 69 | 110400 | 112000 | 1650 | 6 |
| 8 | `e563bf8e` | 104 | 166400 | 166693 | 1650 | 5 |
| 9 | `e5bfc8f4` | 0 | 0 | 1600 | 1700 | 2 |
| 10 | `e5bfc8f4` | 4 | 6400 | 8000 | 1700 | 2 |
| 11 | `e5bfc8f4` | 9 | 14400 | 16000 | 1700 | 2 |
| 12 | `e5bfc8f4` | 14 | 22400 | 22850 | 1700 | 2 |
| 13 | `e5c43940` | 0 | 0 | 1600 | 1700 | 1 |
| 14 | `e5c43940` | 2 | 3200 | 4800 | 1700 | 1 |
| 15 | `e5c43940` | 4 | 6400 | 8000 | 1700 | 1 |
| 16 | `e5c43940` | 7 | 11200 | 11416 | 1700 | 1 |
| 17 | `e7244e24` | 0 | 0 | 1600 | 1700 | 11 |
| 18 | `e7244e24` | 23 | 36800 | 38400 | 1700 | 11 |
| 19 | `e7244e24` | 46 | 73600 | 75200 | 1700 | 11 |
| 20 | `e7244e24` | 70 | 112000 | 112817 | 1700 | 11 |
| 21 | `e762d7fb` | 0 | 0 | 1600 | 1654 | 2 |
| 22 | `e762d7fb` | 23 | 36800 | 38400 | 1654 | 2 |
| 23 | `e762d7fb` | 46 | 73600 | 75200 | 1654 | 2 |
| 24 | `e762d7fb` | 69 | 110400 | 110600 | 1654 | 1 |
| 25 | `e791c799` | 0 | 0 | 1600 | 1655 | 1 |
| 26 | `e791c799` | 8 | 12800 | 14400 | 1655 | 1 |
| 27 | `e791c799` | 17 | 27200 | 28800 | 1655 | 1 |
| 28 | `e791c799` | 26 | 41600 | 41993 | 1655 | 1 |
| 29 | `e813a161` | 0 | 0 | 1600 | 1046 | 1 |
| 30 | `e813a161` | 40 | 64000 | 65600 | 1046 | 1 |
| 31 | `e813a161` | 80 | 128000 | 129600 | 1046 | 1 |
| 32 | `e813a161` | 121 | 193600 | 194180 | 1046 | 1 |
| 33 | `e8d75cef` | 0 | 0 | 1600 | 1275 | 1 |
| 34 | `e8d75cef` | 4 | 6400 | 8000 | 1275 | 1 |
| 35 | `e8d75cef` | 9 | 14400 | 16000 | 1275 | 1 |
| 36 | `e8d75cef` | 14 | 22400 | 23173 | 1275 | 1 |
| 37 | `e9a33fe4` | 0 | 0 | 1600 | 850 | 2 |
| 38 | `e9a33fe4` | 8 | 12800 | 14400 | 850 | 2 |
| 39 | `e9a33fe4` | 16 | 25600 | 27200 | 850 | 2 |
| 40 | `e9a33fe4` | 24 | 38400 | 39495 | 850 | 2 |
| 41 | `ea937a5c` | 0 | 0 | 1600 | 1376 | 12 |
| 42 | `ea937a5c` | 4 | 6400 | 8000 | 1376 | 12 |
| 43 | `ea937a5c` | 9 | 14400 | 16000 | 1376 | 12 |
| 44 | `ea937a5c` | 14 | 22400 | 23022 | 1376 | 12 |
| 45 | `eb1f7b73` | 0 | 0 | 1600 | 1700 | 2 |
| 46 | `eb1f7b73` | 35 | 56000 | 57600 | 1700 | 2 |
| 47 | `eb1f7b73` | 70 | 112000 | 113600 | 1700 | 2 |
| 48 | `eb1f7b73` | 106 | 169600 | 171200 | 1700 | 2 |
| 49 | `ebd6e851` | 0 | 0 | 1600 | 1650 | 5 |
| 50 | `ebd6e851` | 3 | 4800 | 6400 | 1650 | 5 |
| 51 | `ebd6e851` | 6 | 9600 | 11200 | 1650 | 5 |
| 52 | `ebd6e851` | 9 | 14400 | 15775 | 1650 | 5 |
| 53 | `ed3537ce` | 0 | 0 | 1600 | 850 | 10 |
| 54 | `ed3537ce` | 10 | 16000 | 17600 | 850 | 10 |
| 55 | `ed3537ce` | 20 | 32000 | 33600 | 850 | 10 |
| 56 | `ed3537ce` | 31 | 49600 | 50864 | 850 | 12 |
| 57 | `edc3f55e` | 0 | 0 | 1600 | 1275 | 2 |
| 58 | `edc3f55e` | 3 | 4800 | 6400 | 1275 | 2 |
| 59 | `edc3f55e` | 6 | 9600 | 11200 | 1275 | 2 |
| 60 | `edc3f55e` | 9 | 14400 | 15838 | 1275 | 2 |
| 61 | `ee31d440` | 0 | 0 | 1600 | 1700 | 17 |
| 62 | `ee31d440` | 4 | 6400 | 8000 | 1700 | 8 |
| 63 | `ee31d440` | 9 | 14400 | 16000 | 1700 | 8 |
| 64 | `ee31d440` | 14 | 22400 | 22924 | 1700 | 8 |
| 65 | `eefa8dbe` | 0 | 0 | 1600 | 1275 | 2 |
| 66 | `eefa8dbe` | 1 | 1600 | 3200 | 1275 | 2 |
| 67 | `eefa8dbe` | 3 | 4800 | 6400 | 1275 | 2 |
| 68 | `eefa8dbe` | 5 | 8000 | 8321 | 1275 | 2 |
| 69 | `ef190555` | 0 | 0 | 1600 | 1701 | 2 |
| 70 | `ef190555` | 6 | 9600 | 11200 | 1701 | 2 |
| 71 | `ef190555` | 13 | 20800 | 22400 | 1701 | 2 |
| 72 | `ef190555` | 20 | 32000 | 32444 | 1701 | 2 |
| 73 | `ef1bb271` | 0 | 0 | 1600 | 1960 | 2 |
| 74 | `ef1bb271` | 5 | 8000 | 9600 | 1960 | 2 |
| 75 | `ef1bb271` | 10 | 16000 | 17600 | 1960 | 2 |
| 76 | `ef1bb271` | 16 | 25600 | 26809 | 1960 | 2 |
| 77 | `f01da035` | 13 | 20800 | 22400 | 1700 | 6 |
| 78 | `f01da035` | 23 | 36800 | 38400 | 1700 | 4 |
| 79 | `f01da035` | 34 | 54400 | 56000 | 1700 | 4 |
| 80 | `f01da035` | 45 | 72000 | 73553 | 1700 | 6 |
