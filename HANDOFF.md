# ROGII Wellbore Curves Recognition — Session Handoff (`2026-12-04 20:10 CET`)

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

## 2. Vývoj skóre & Klíčová zjištění (k `2026-12-04 20:10 CET`)
- **`Phase 0`:** `0.5802` Public LB (`resnet34d` baseline).
- **`Phase 2a`:** `0.7040` Public LB (`v1 resnet34d` full `b01..b10` EMA + `tracker_v2` `S5`, `b12-oof = 0.7030`).
- **`Phase 3d`:** **`0.7146` Live Public LB** (`SubmissionStatus.COMPLETE`, `2026-12-03 22:01:40 UTC`, `+0.0106` nad Phase 2a) z `D2_v2_c10_c4b` (`v2 convnext_tiny` 10-ch `center_10` `@0.68`, `thr=(0.60, 0.36)`, `[b12-dev280-nested] = 0.7313`, `pairs/w=3.27`, `missed/w=1.27`, `spur/w=1.62`).
  - *CV->LB lekce:* `D2` (`v2_c10` samotný) spadl na `dev280` o `-0.0234` při posunu prahu `@0.68 -> @0.74` (`0.7313 -> 0.7079`), kdežto mix `D4_ens_mix_c4b` (`1x v1 + 1x v2`) držel stabilně `0.7300` (`spur/w=1.47`). Heuristický `S5` navíc nechává `spur/w ~ 1.5–1.6` a neumí duplikovat sdílené kmeny (`k=2`).
- **`Phase 4a.2` (`PNG` validace, `adamppal/rogii-phase4a-b11-lgbm-mcf-png` v4):**
  - **`P4_4_union_rank2r`** (`5`-fold `b11` OOF `LightGBM EdgeLinkerGBDT` [`AUC=0.9359`] + kalibrovaný `HiGHS SimpleMinCostFlow k=2` + `Union(MCF_k2, S5)` 2-Round `LightGBM` Window Ranker) dosáhl **`0.8750`** na `dev60` (`+0.0243` vs `S5`, `P=1.0000`) a **`0.8835`** na `unseen150` (`+0.0193` vs `S5`, `P=1.0000`; `+0.0072` / `+0.0041` nad `S5_Rank2R` při `P=0.9891` / `0.9787`; `spur/w` sraženo `4x` z `0.95/0.81` na **`0.20/0.20`**).

---

## 3. Aktuálně připravený běh — `Phase 4b` (`prob2x` `v2` 10-ch + `v1` + Linker + `MCF k=2` + 2-Round Ranker)
- **Colab Notebook (`L4 High-RAM`):** `/Users/adampipal/rogii/notebooks/rogii_l4_colab_phase4b.ipynb`
  - Automaticky mountne Drive (`/content/drive/MyDrive/rogii`), stáhne `adamppal/rogii-phase4b-code` (`sha256` prefix `32659461`), spustí `run-all`, uloží vše na Drive, nahraje reporty + `.pkl` do privátního datasetu `adamppal/rogii-phase4b-results` a v `finally:` zavolá `runtime.unassign()`.
  - **Pozor:** Neměnit notebook ani `adamppal/rogii-phase4b-code`, pokud nechceme přepočítávat `sha256[:8] = 32659461` v buňce 1.
- **Orchestrátor:** `/Users/adampipal/rogii/scripts/colab_run_phase4b_eval_and_submit.py`
  1. **Step 1 (`kaggle_phase4b_b11_dev280.py`):** 5-fold `b11` OOF (`160` vrtů) trénink `EdgeLinkerGBDT` + `MCF (k=2)` + 3 `WindowRanker2Round` ensembly (`C10_Rank2R`, `Dual_Rank2R`, `Union_Rank2R`) -> `phase4b_trained_models.pkl` + `[b12-dev280-nested]` evaluace `P4B_0_d2_c10_ref`..`P4B_5_full_union_rank2r`.
  2. **Step 2 (`kaggle_sub_phase4b.py`):** Automaticky vybere vítěze z `CAND_SUB_STAGES = ("P4B_5_full_union_rank2r", "P4B_4_c4b_dual_rank2r", "P4B_3_c10_rank2r", "P4B_2_mcf_k2", "P4B_1_d4_ens_ref")` při splnění gate `nested_pq >= 0.7280`, spočítá `1,000` test vrtů (LPT řazení, checkpoint `/content/drive/MyDrive/rogii/runs/phase4b/test_preds_ckpt.jsonl` s `fsync` každých 20 vrtů), zvaliduje všechny řádky přes `metric._parse_curves`, odevzdá `submission.csv.zip` na Kaggle, vyčte Public LB do `PUBLIC_LB_RESULT.txt` a nahraje reporty do `adamppal/rogii-phase4b-results`.
- **Jádro knihovny:** `/Users/adampipal/rogii/src/phase4_linker_ranker.py` (`EDGE_FEATURE_NAMES=39`, `R1_FEATURE_NAMES=25`, `R2_FEATURE_NAMES=35`, window-local neuronové kalibrační features + dual-source tagy `c4b_c10` / `c4b_ens` / `mcf`; `pytest`: `98 passed, 1 skipped`).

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
  - `adamppal/rogii-phase4b-code` (`rogii_phase4b_repo.tgz.bin`, `sha256=32659461...`).
  - `adamppal/rogii-phase4b-results` (cílový dataset pro výstupy z Colabu).

---

## 6. Roadmapa po `Phase 4b` (`5. 12. – 18. 12.` -> cíl `0.85–0.90+`)
- **Phase 5 (`5.–9. 12.`):** Trénink 3. diverzitního high-res backbonu **`v3`** (`convnext_small.fb_in22k_ft_in1k_384` nebo `eva02`/`swin` U-Net++ s plným `1x` rozlišením + explicitní vektorové hlavy pokračování křížení `(dx_up, dy_up, dx_dn, dy_dn)` + grid-removal augmentace) na `b01..b10` (Colab `L4/A100` + resetovaná `30h` Kaggle GPU kvóta).
- **Phase 6 (`10.–14. 12.`):** 3-architektonický kalibrovaný ensemble `v1 + v2 + v3` + přetrénování 5-fold `b11` OOF `EdgeLinkerGBDT` (využívající `v3` crossing vektory) + `HiGHS MCF (k=2)` + `WindowRanker2Round` + sub-pixel doostření střednic v rámci `TAU=4 px`.
- **Phase 7 (`15.–18. 12.`):** Napojování "jumping lines" (wrap-around přes okraje tracku) + finální kalibrace + jediné před-freeze vyhodnocení na zamčeném `b12 holdout135` (`18. 12.`) + výběr 2 finálních submisí před `2026-12-18 20:00 CET`.
