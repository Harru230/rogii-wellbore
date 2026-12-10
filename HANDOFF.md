# ROGII Wellbore Curves Recognition — Session Handoff (`2026-12-10`)

## 1. Cíl, Deadliny & Striktní Pravidla
- **Soutěž:** Kaggle `rogii-2-wellbore-curve-tracing` (`Curve-PQ`: `TAU=4.0 px`, `STEP=1.0 px`, `MIN_LEN=50 px`, `PAIR_F_MIN=0.5`, `WINDOW=1600`).
- **Cíl:** **1. místo (`$3,001`)**, tvrdý floor **Top 8 (`$1,000`)**.
- **Deadliny:**
  - `2026-12-10`: `Phase 4b+` 4-arm ablace + `O1` Chimera Oracle gate pro `v3-B` (dnes!).
  - **`2026-12-18 20:00 CET`:** Interní experimentální freeze (jednorázová validace na zamčeném `b12 holdout135`).
  - **`2026-12-20 23:00:00 UTC` (`2026-12-21 00:00:00 CET`):** Tvrdý konec soutěže.
- **Pravidla (NIKDY NEPORUŠIT):**
  - Nikdy neupravovat `metric.py`, `src/curve_pq.py` ani zmrazené Phase 4b soubory (`scripts/kaggle_phase4b_b11_dev280.py`, `scripts/kaggle_sub_phase4b.py`, `scripts/audit_phase4b_parity_and_errors.py`, dataset `adamppal/rogii-phase4b-code`).
  - **`b12 holdout135` (`135` vrtů) je 100% zamčený** až do `2026-12-18 20:00 CET`. Hyperparametry ladit výhradně na `b11` OOF (`n=180`) -> `[b12-dev280-nested]` (`n=280`).
  - Pouze komerčně čisté open-source licence (`Apache-2.0` / `MIT` / `BSD`) a **`in1k`-only** váhy (žádné `in22k`).
  - Všechny Kaggle datasety/kernely a GitHub repo (`https://github.com/Harru230/rogii-wellbore.git`) držet striktně **`is_private: true`**.
  - **Striktní pravidlo `0 Kč`:** Nikdy neklikat Pay-As-You-Go, dokup Compute Units ani placené upgrady.
  - **Povinné průběžné zálohy & smoke test před GPU během:** Mezivýsledky žádné dlouhé fáze nesmí zůstat jen v `/tmp` nebo `/dev/shm` — resume checkpoint se musí ukládat na trvalé úložiště (`out_dir` / Drive) každých `<= 25–50` položek nebo `<= 15–20 min`. Nikdy nespouštět hodinový cloud/Colab běh bez předchozího změření času na nejtěžším vstupu (`H=120k × W=3500` nebo 3–5 vrtů); pro těžké běhy preferovat domácí **RTX A6000** (`0 Kč`, `0 CU`).

---

## 2. Aktuální Stav (`2026-12-10`)
- **Aktivní Live Public LB:** **`0.7828`** (`P4B_4_c4b_dual_rank2r`, `2026-12-07`, `+0.0682` nad `Phase 3d = 0.7146`, `-0.0081` vs `[b12-dev280-nested] = 0.7909`; `1000/1000` non-empty, `5706` křivek).
  - Live špička LB (`2026-12-08`): `#1 = 0.9093`, `#8 = 0.9030`, `#20 = 0.8937`.
- **Noční běh `Phase 4b+` (`2026-12-09/10` na Colab L4 High-RAM):**
  - Nedoběhl: `[b11_ext]` dojel všech `180/180` vrtů za **`526.8 min` (~8 h 47 min)**, ale přesně poté Colab hypervizor odpojil VM na ~9h session timeout před zápisem checkpointu z kroku 3.
  - Výsledek: `0` aktivních relací, v Google Drive `MyDrive/rogii/runs/phase4b_plus` je `0` souborů, zbývá **`7.57` Compute Units**.
- **Oprava úzkého hrdla právě hotova a nahrána na GitHub + Kaggle (`sha256[:8] = 450d9b48`):**
  1. **GPU fúze + CUDA strip akumulátor (`src/v2_extra_infer.py` a `scripts/eval_v3b_stopgate.py`):** V-flip TTA logitů i duálních tangent a blend/sigmoid/kvantizace (`uint8`/`int8`) běží přímo na GPU v `_CudaExtendedStripAccumulator`, takže přes PCIe se kopírují až hotové 1-bajtové mapy místo `float32` dlaždic (eliminuje bottleneck `~8.4 min/vrt` na jednom vlákně). Navíc se posun pásu (`flush_up_to`) volá jen při přetečení `band_h`.
  2. **Vektorizace `enumerate_candidate_edges` a `label_candidate_edges_gt` (`src/phase4_linker_ranker.py`):** 3D Euclidean scalar helper + vektorizovaný výpočet všech 45 edge feature po blocích 4096 hran + dávkový `cKDTree.query` s bbox prefiltrem (`< 1e-5` numerická parita, 100% bitová shoda `y_edge`).
  3. **Crash-safe resume checkpointing (`scripts/kaggle_phase4b_plus_ablation.py`):** Průběžný `progress_heartbeat.json`, uložení `_ckpt_b11_step2_3.pkl` po Step 3 a `_ckpt_dev280_results.pkl` každých 50 vrtů ve Step 4 (při restartu naváže přesně tam, kde skončil, a po dokončení dočasné `.pkl` smaže).
  4. **`v3-B` předběžné opravy už v repozitáři (`src/v3b_embedding.py`, `scripts/eval_v3b_stopgate.py`):** Vektorizovaný `_find_best_emb_split_1d`, bez `/dev/shm` tmpfs OOM, opravené `split_side`.
  5. **Testy:** `17 passed, 2 skipped` (`test_phase4b_plus_ablation.py`, `test_claude_diagnostics.py`, `test_v3b_embedding.py`, `test_colab_phase4b_plus_orchestrator.py`).

---

## 3. Jak Spustit `Phase 4b+` Hned (Bez Spotřeby AI Kvóty)

### Varianta A — Domácí PC s **RTX A6000** (`0 Kč`, `0 CU`, odhad **~35–45 min**)
Na PC ve WSL2 / Linuxu (kde máš stažená data `b11`/`b12` + `metric.py` a váhy `v1`/`v2`, případně je stáhni přes `kaggle`):
```bash
cd ~/rogii   # nebo cesta k repu na PC
git pull origin main

# Spuštění kompletní Phase 4b+ (4-arm ablace + O1..O3 oracly + Claude 5-part diagnostika):
python -u scripts/kaggle_phase4b_plus_ablation.py \
  --data-root /cesta/k/rogii_data \
  --out-dir ./work/phase4b_plus_out \
  --v1-weights /cesta/k/resnet34d_b01_b10_ema.pt \
  --v2-weights /cesta/k/convnext_tiny_v2_b01_b10_ema.pt \
  --cpu-workers 10 \
  --max-inflight 12 \
  --tile-batch 6
```
*(Pozn.: Pokud nemáš na PC lokálně stažená data/váhy, nejrychlejší je pustit `python -u scripts/colab_run_phase4b_plus_and_v3b.py --mode phase4b-plus --data-root ./data_p4bp --out-dir ./work/phase4b_plus_out`, jen je potřeba mít `~/.kaggle/kaggle.json`.)*

### Varianta B — Google Colab **L4 / G4 High-RAM** (odhad **~55 min**, cca **2.5–2.8 CU** ze zbývajících `7.57 CU`)
1. V Colabu (`File -> Upload notebook`) nahraj aktualizovaný notebook:
   `/Users/adampipal/Downloads/rogii_gpu_phase4b_plus_and_v3b.ipynb` (`MODE = "phase4b-plus"`, `sha256[:8] = 450d9b48`).
2. Vyber `Runtime -> Change runtime type -> G4 GPU + High-RAM` (pokud není dostupné, tak `L4 + High-RAM`) a spusť buňku (`Shift+Enter`).
3. Výstupy se automaticky ukládají do Google Drive `MyDrive/rogii/runs/phase4b_plus` a nahrávají do privátního Kaggle datasetu `adamppal/rogii-phase4b-plus-results`.

---

## 4. Co Udělat Po Doběhnutí `Phase 4b+` (Pro Další Model / Claude)

1. **Stáhni výstupy:**
   ```bash
   kaggle datasets download -d adamppal/rogii-phase4b-plus-results -p /Users/adampipal/rogii/work/colab_phase4b_plus_results --unzip --force
   ```
   (nebo zkopíruj z `./work/phase4b_plus_out` na PC / Google Drive `MyDrive/rogii/runs/phase4b_plus`).
2. **Sestav `/Users/adampipal/Downloads/PRO_CLAUDA_TABULKA_2026_12_10.md`** s přesnou **5dílnou tabulkou** ze souborů `phase4b_plus_report.txt`, `phase4b_plus_summary.json`, `claude_diagnostics_report.txt`, `claude_diagnostics_summary.json`, `b11_oracle_and_oof_report.txt`:
   - **(1) `O1..O3` `[oracle]` tabulka na `b11` (`n=180`):** `delta`, `SE`, `95% CI`, `P` vs `ARM_0_base:union`. **TVRDÁ BRÁNA PRO `v3-B` JE POUZE `O1_gt_run_split` (`O1_delta >= +0.015` -> `v3b_pilot_recommended: true`)**; `O2`/`O3` jsou jen diagnostika horní meze.
   - **(2) 4-směrný rozpad `5_shared_stem_stolen` na plném `dev280` (`n=280`):** `1_stem_not_detected_low_m2`, `2_detected_mcf_no_clone`, `3_cloned_in_mcf_but_mislinked`, `4_second_copy_existed_ranker_dropped`, `mcf_had_2nd_copy_in_dropped`, průměrná `mult2_u8`.
   - **(3) `matched_F` 5-bin histogram (`[0.5..1.0]`) + 4 příčiny chvostu `F < 0.90`:** `1_crossing_identity_swap`, `2_partial_coverage_truncation`, `3_small_offset_drift`, `4_other_extra_tail_or_non_gt` + PQ loss/win na `dev280`.
   - **(4) `4_ranker_filtered` LOO analýza:** `pos_LOO > 0`, `>= 0.05`, a **neaditivní exaktní joint `add_all_loo_ge005` PQ gain** na okno a na vrt.
   - **(5) `ARM_0..3` párové delty vs `ARM_0_base`** na `b11` OOF (`n=180`) i `[b12-dev280-nested]` (`n=280`, `seen80`, `fresh200`) + `acceptance` verdikt (`b11_delta >= +0.003 & P > 0.95 & dev280_delta > 0`).
3. **Zapiš výsledky** do `/Users/adampipal/rogii/EXPERIMENTS.md` a commitni + pushni do `origin/main`.
4. **Rozhodnutí podle `O1`:**
   - **Pokud `O1_delta < +0.015`:** **Netrénovat `v3-B`** (`0` promarněného času/CU). Okamžitě cílit na dominantní chyby z 5dílné diagnostiky (sub-buckety `5_shared_stem_stolen`, příčiny `F < 0.90`, `4_ranker_filtered` práh / hurdle + případně vítězné `ARM_1/2/3`).
   - **Pokud `O1_delta >= +0.015`:** Spustit `v3-B` pilot (`train_v3b_embedding.py` + `eval_v3b_stopgate.py`) přednostně na **domácí RTX A6000 (`0 Kč`, `0 CU`)** nebo přes `/Users/adampipal/Downloads/rogii_gpu_v3b_pilot.ipynb` (`MODE = "v3b-pilot"`, `sha256[:8] = 450d9b48`).
5. **Před finální submisí (`2026-12-14/15`) a před `2026-12-18 20:00 CET`:**
   - Povinná **50-well `eval`-vs-`sub` parita (`diff == 0.0000`)** pro jakoukoli novou test-time feature (`tan_i8`, `dup_clusters`, atd.).
   - Finální `1000`-well inference na domácí RTX A6000 nebo Colabu.
   - Jednorázová zamčená validace `b12 holdout135` (`scripts/eval_holdout135_freeze.py`) `2026-12-18 20:00 CET`.

---

## 5. Mapa Repozitáře & Privátních Datasetů
- **GitHub (private):** `https://github.com/Harru230/rogii-wellbore.git` (`main`)
- **Lokální venv (Mac):** `/Users/adampipal/rogii/.venv/bin/python`
- **Privátní Kaggle datasety (`adamppal/*`):**
  - `adamppal/rogii-v1-weights` (`resnet34d_b01_b10_ema.pt`, `87af2f3f...`)
  - `adamppal/rogii-v2-weights` (`convnext_tiny_v2_b01_b10_ema.pt`, `c4987bd4...`)
  - `adamppal/rogii-phase4b-plus-code` (`rogii_phase4b_plus_repo.tgz.bin`, **`450d9b48...`**)
  - `adamppal/rogii-phase4b-plus-results` (výstupní reporty)
  - `adamppal/rogii-phase4b-results` & `adamppal/rogii-phase4b-code` (`96f6d008...`, zmrazeno)
