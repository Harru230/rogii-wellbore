# ROGII Wellbore Curves Recognition — Session Handoff (`2026-12-07 19:27 CET`)

## 1. Cíl, Deadliny & Striktní Pravidla
- **Soutěž:** Kaggle `rogii-2-wellbore-curve-tracing` (`Curve-PQ`: `TAU=4.0 px`, `STEP=1.0 px`, `MIN_LEN=50 px`, `PAIR_F_MIN=0.5`, `WINDOW=1600`).
- **Cíl:** **1. místo (`$3,001`)**, tvrdý floor **Top 8 (`$1,000`)**.
- **Deadliny:** Interní freeze **`2026-12-18 20:00 CET`**; tvrdý konec soutěže **`2026-12-20 23:00:00 UTC` (`2026-12-21 00:00:00 CET`)**.
- **Pravidla:**
  - Nikdy neupravovat oficiální `metric.py` (všechna skóre přes nezměněný `metric.py` / `libmetric_native.so`).
  - Pouze komerčně čisté open-source licence (Apache-2.0 / MIT / BSD).
  - Všechny Kaggle datasety/kernely a GitHub repo (`Harru230/rogii-wellbore`) držet striktně **`is_private: true`**.
  - **`b12 holdout135` (`135` vrtů) je 100% zamčený/nedotčený** až do finální před-freeze validace (`18. 12.`).
  - Všechny hyperparametry Phase 4 ladit výhradně na `b11` OOF (`n <= 180`) nebo nested `[140->140]` na `b12-dev280`, nikdy ne na `b12` jako celku.

---

## 2. Vývoj skóre & Klíčová zjištění (k `2026-12-06 18:45 CET`)
- **`Phase 0`:** `0.5802` Public LB (`resnet34d` baseline).
- **`Phase 2a`:** `0.7040` Public LB (`v1 resnet34d` full `b01..b10` EMA + `tracker_v2` `S5`, `b12-oof = 0.7030`).
- **`Phase 3d`:** **`0.7146` Live Public LB** (`SubmissionStatus.COMPLETE`, `2026-12-03 22:01:40 UTC`, `+0.0106` nad Phase 2a) z `D2_v2_c10_c4b` (`v2 convnext_tiny` 10-ch `center_10` `@0.68`, `thr=(0.60, 0.36)`, `[b12-dev280-nested] = 0.7313`, `pairs/w=3.27`, `missed/w=1.27`, `spur/w=1.62`).
- **`Phase 4a.2` (`PNG` validace, `adamppal/rogii-phase4a-b11-lgbm-mcf-png` v4):**
  - **`P4_4_union_rank2r`** (`5`-fold `b11` OOF `LightGBM EdgeLinkerGBDT` [`AUC=0.9359`] + kalibrovaný `HiGHS SimpleMinCostFlow k=2` + `Union(MCF_k2, S5)` 2-Round `LightGBM` Window Ranker) dosáhl **`0.8750`** na `dev60` (`+0.0243` vs `S5`, `P=1.0000`) a **`0.8835`** na `unseen150` (`+0.0193` vs `S5`, `P=1.0000`; `spur/w` sraženo `4x` na **`0.20/0.20`**).
- **`Phase 4b-1` (`prob2x` `b11` OOF `n=180` -> `[b12-dev280-nested]` `n=280`, Colab `G4`):**
  - **`b11` OOF (`EdgeLinker ROC-AUC=0.9337`, `tau_edge=0.35`):** `P4B_2_mcf_k2=0.5926`, `P4B_3_c10_rank2r=0.8021`, **`P4B_4_c4b_dual_rank2r=0.8215`** (`1-SE` selected), **`P4B_5_full_union_rank2r=0.8235`**.
  - **`[b12-dev280-nested]`:** `P4B_1_d4_ens_ref=0.7304` -> `P4B_3_c10_rank2r=0.7738` (`+0.0434`, `spur/w=0.43`) -> **`P4B_4_c4b_dual_rank2r=0.7909`** (**`+0.0605` vs `D4`**, `P=1.0000`, `pairs/w=3.35`, `missed/w=1.20`, `spur/w=0.43`) -> **`P4B_5_full_union_rank2r=0.7960`** (**`+0.0657` vs `D4`**, `P=1.0000`, `pairs/w=3.60`, `missed/w=0.95`, `spur/w=0.62`; `fresh200=0.7986`).
  - **Jump-window diagnostika:** `jump_override=False` (`gap=+0.0250 < 0.05`, `jump_GT_recall=82.7%`). **`Branch A`** (`>= +0.0100 & P > 0.95`), `submit_gate_passed=True`.
  - **50-well `eval`-vs-`sub` parita & forenzní rozpad (`adamppal/rogii-phase4b-audit50`, `2026-12-07`):**
    - **`parity_pass = True`**, **`max_abs_pq_diff = 0.000000`**, **`exact_json_matches = 100/100`** (`P4B_4=0.8646`, `P4B_5=0.8681` na `n=50` podvzorku, `1,936` oken).
    - `P4B_5` `MISSED=1039`: `5_shared_stem_stolen=457 (44.0%)`, `4_ranker_filtered=244 (23.5%)`, `6_chimera_or_merged=198 (19.1%)`, `7_over_fragmented=65 (6.3%)`, `1..3 neural/hyst/reeb=75 (7.2%)`.
    - `P4B_5` `SPURIOUS=699`: `1_dup_of_matched_gt=295 (42.2%)`, `3_mixed_multi_gt_chimera=224 (32.0%)`, `5_unannotated_ink=139 (19.9%)`.
  - **`Phase 4b-2` Live Public LB (`2026-12-07 18:23:15 UTC`):** **`0.7828` Live Public LB** (`P4B_4_c4b_dual_rank2r`, **`+0.0682`** vs `D2=0.7146`, gap vs `[b12-dev280-nested]=0.7909` je `-0.0081`; `non_empty=1000/1000`, `5706` křivek, `sha256=f9dfa9c19e96821a19f1753ef808a183d8c114fd65b760c5efbcfc643ebced65`).
  - **Záloha & Další běh:** Všechny 4 výstupy (`phase4b_dev280_summary.json`, `phase4b_dev280_report.txt`, `WINNING_STAGE_SELECTION.json`, `phase4b_trained_models.pkl`) jsou zazálohovány v privátním Kaggle datasetu `adamppal/rogii-phase4b-results`. Dvoufázová submise `P4B_4` (`adamppal/rogii-sub-phase4b-p4b4` `428/1000` + `adamppal/rogii-sub-phase4b-p4b4-part2` `572/1000`) je kompletní a na Kaggle `2x T4` je spuštěna 4-arm ablace `Phase 4b+` (`adamppal/rogii-phase4b-plus-ablation`).

---

## 3. Aktuálně připravený běh — `Phase 4b` (`prob2x` `v2` 10-ch + `v1` + Linker + `MCF k=2` + 2-Round Ranker)
- **Colab Notebook (`L4 High-RAM`):** `/Users/adampipal/rogii/notebooks/rogii_l4_colab_phase4b.ipynb`
  - Automaticky mountne Drive (`/content/drive/MyDrive/rogii`), stáhne `adamppal/rogii-phase4b-code` (`sha256` prefix `96f6d008`), spustí `run-all`, uloží vše na Drive, nahraje reporty + `.pkl` do privátního datasetu `adamppal/rogii-phase4b-results` a v `finally:` zavolá `runtime.unassign()`.
  - **Pozor:** Neměnit notebook ani `adamppal/rogii-phase4b-code`, pokud nechceme přepočítávat `sha256[:8] = 96f6d008` v buňce 1.
- **Orchestrátor:** `/Users/adampipal/rogii/scripts/colab_run_phase4b_eval_and_submit.py`
  1. **Step 1 (`kaggle_phase4b_b11_dev280.py`):** 5-fold `b11` OOF (`160–180` vrtů) trénink `EdgeLinkerGBDT` + `MCF (k=2)` + 3 `WindowRanker2Round` ensembly (`C10_Rank2R`, `Dual_Rank2R`, `Union_Rank2R`) -> `phase4b_trained_models.pkl` + `[b12-dev280-nested]` evaluace `P4B_0..P4B_5` (vč. párových delt vůči `D4` a diagnostiky oken s wrap-around skoky).
  2. **Step 2 (`kaggle_sub_phase4b.py`):** Vybere nejjednodušší stage z `CAND_SIMPLICITY_ORDER = ("P4B_2_mcf_k2", "P4B_3_c10_rank2r", "P4B_4_c4b_dual_rank2r", "P4B_5_full_union_rank2r")` v rámci **1 párové SE od nejlepšího na `b11` OOF** (`1-SE` pravidlo parsimonie) a odešle max 1 submisi pouze při splnění **`delta_vs_d4 >= +0.0030` a `P > 0.95`** (předem zapsáno v `DECISION_RULES.md`); uloží `git_commit`, verze balíčků (`SEED=2026`) a SHA-256 hashe do `SUBMISSION_MANIFEST.json`.
- **Jádro knihovny:** `/Users/adampipal/rogii/src/phase4_linker_ranker.py` (`EDGE_FEATURE_NAMES=39`, `R1_FEATURE_NAMES=26`, `R2_FEATURE_NAMES=40`, bez-GT R2 konstrukce z `oof_r1` + sekvenční per-curve `cov_cnt` / `overlap_m2_mean` / `is_mcf_k2_sibling` / `cap_avail_frac`; `pytest`: `100 passed, 1 skipped` vč. testu invariance při náhodných GT štítcích). See `DECISION_RULES.md` & `REPRODUCE.md`.

---

## 4. Příkazy pro navázání a sklizeň `Phase 4b` výsledků
Po otevření nového chatu v předplatném spusť nejdřív kontrolu Kaggle CLI:
```bash
/Users/adampipal/rogii/.venv/bin/kaggle competitions submissions -c rogii-2-wellbore-curve-tracing
/Users/adampipal/rogii/.venv/bin/kaggle datasets download -d adamppal/rogii-phase4b-results -p /Users/adampipal/rogii/work/colab_phase4b_results --unzip --force
ls -la /Users/adampipal/rogii/work/colab_phase4b_results
```
- **Po sklizni:** Přečti `phase4b_dev280_report.txt`, `WINNING_STAGE_SELECTION.json`, `PUBLIC_LB_RESULT.txt` (případně `CRASH_TRACEBACK.txt`), zapiš výsledky `[b12-dev280-nested]`, `[b12-seen80-nested]`, `[b12-fresh200-nested]` a Public LB do `/Users/adampipal/rogii/EXPERIMENTS.md`, commitni a pushni na `origin/main`.
- **Záložní varianta Kaggle `2x T4`:** Týdenní Kaggle 30h GPU kvóta se resetuje v sobotu **`2026-12-05 01:00 CET`**. Připravený kernel leží v `/Users/adampipal/rogii/work/kaggle_phase4b_b11_dev280` (`"enable_gpu": true, "enable_tpu": false` — **NIKDY** nenastavovat `enable_tpu: true` přes Kaggle CLI, backend to ignoruje a pustí CPU container!). Push příkaz po resetu:
  ```bash
  /Users/adampipal/rogii/.venv/bin/kaggle kernels push -p /Users/adampipal/rogii/work/kaggle_phase4b_b11_dev280
  ```

---

## 5. Mapa infrastruktury, vah & privátních datasetů
- **GitHub repo (private):** `https://github.com/Harru230/rogii-wellbore.git` (`main`).
- **Lokální Python venv:** `/Users/adampipal/rogii/.venv/bin/python`.
- **Předchozí conversation ID (logy na disku):** `09d9d14e-f3b5-4eb7-8c74-0259f7242266`.
- **Privátní Kaggle datasety (`adamppal/*`):**
  - `adamppal/rogii-v1-weights` (`resnet34d_b01_b10_ema.pt`, `sha256=87af2f3f...`, také na Drive `/content/drive/MyDrive/rogii/runs/resnet34d_b01_b10_full/`).
  - `adamppal/rogii-v2-weights` (`convnext_tiny_v2_b01_b10_ema.pt`, `sha256=c4987bd4...`, také na Drive `/content/drive/MyDrive/rogii/runs/convnext_tiny_v2_b01_b10/`).
  - `adamppal/rogii-p4b-wheels` (13 offline `manylinux x86_64` wheel balíčků).
  - `adamppal/rogii-phase4b-code` (`rogii_phase4b_repo.tgz.bin`, `sha256=96f6d008...`).
  - `adamppal/rogii-phase4b-results` (cílový dataset pro výstupy z Colabu).

---

## 6. Roadmapa po `Phase 4b` (řízeno změřenými daty)
- **Než se rozjede další neuronový trénink:** Vyhodnotit `Phase 4b` na `dev280` (realistický cíl **`+0.01 až +0.03`** oproti `D4 = 0.7300`), změřit realizaci oproti oraclům, a analyzovat zbývající `chimera_or_merged` (`42%`) + `jump_window` ztráty.
- **Další kroky jen po jednom (čisté `in1k` MIT/Apache-2.0 licence podle `LICENSES.md`):** případně ostrý `convnext_small.fb_in1k` (MIT) / multiplikační nebo binovaně-směrová hlava křížení na **A6000** (žádná spojitá `(dx, dy)` regrese, žádné `*.in22k*`, jedna změna v ablaci najednou), následně finální validace na zamčeném `b12 holdout135` před `2026-12-18 20:00 CET`.
