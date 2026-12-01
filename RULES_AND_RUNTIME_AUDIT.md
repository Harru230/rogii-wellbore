# Rules, `AGENTS.md`, Forum & Runtime Audit (`rogii-2-wellbore-curve-tracing`)

**Live Read-Only Browser Audit Completed:** `2026-12-01 12:22 UTC` (`13:22 CET`) across Overview, Rules (Competition-Specific Sections A–B, General Section C, Foundational Rules), Data (`AGENTS.md`), `WinningModelDocumentationGuidelines`, Leaderboard (`209` teams), and all `3` Discussion threads (`#761102`, `#760908`, `#760111`).
**Host / Sponsor:** Host `Pizzaboi` (`@asimandia`; *Igor Kuvaev & Dmitrii Rudenko*) | Sponsor: **ROGII** (`11750 Katy Freeway, Suite 780, Houston, TX 77079`).

---

## 1. Inference Speed, Latency & Hardware Audit (Anti-Solar Check)

1. **NO Submission Runtime Cap (CSV / `.csv.zip` Upload Only):**
   - Notebooks / Code tab are **disabled** (*"Notebooks (Code tab) are not enabled for this competition... Submissions are normal file uploads on the Submit page (or the `kaggle competitions submit` command)."*). Zero Kaggle Notebook runtime cap.
2. **NO Speed / Efficiency Metric, Penalty, or Bonus (`Rule C.7.a`):**
   - Ranking is **100% Private LB `Curve-PQ`** (*"The potential winner(s) are determined solely by the leaderboard ranking on the Private Leaderboard, subject to compliance with these Rules."*).
3. **Tie-Breaker is Earliest Submission Timestamp ONLY (`Rule C.7.b`):**
   - *"In the event of a tie, **the Submission that was entered first to the Competition will be the winner.**"*
4. **Winner Verification & Reproducibility (`Rule B.7.a.i` & `B.7.a.iv`):**
   - Zero latency/FLOP/single-GPU cap. Winners must deliver complete end-to-end reproducible code (data prep -> training -> inference -> post-processing, seeds, saved checkpoints, hardware/environment description per `WinningModelDocumentationGuidelines`) to ROGII for verification/re-run; **public release of code is NOT required**.
5. **Mandatory Internal Anti-Solar Speed Guardrails:**
   - **Test inference (`1,000` wells):** **`<= 6.0 h`** on Kaggle `2x T4` (`<= 1.5 h` on `1x A100`), `< 12 GB` RAM via LPT (`H * W` descending) queueing + rolling strip accumulation. Verified `6ep` `blend2x` baseline: **`310.7 min` (`5.18 h` = `18.6 s/well`)** on `2x T4`; for `v1 + v2` ensemble, run `1x` per model (`~5.2–6.0 h`).
   - **CPU Post-Processing (`Reeb` + `SimpleMinCostFlow` + `LightGBM`):** **`<= 3.0 s/well`** median (`<= 15 s` max on `180k`-row wells); never use slow morphological `skeletonize` or unvectorized per-arc KDTree loops.
   - **End-to-End Training Reproduction (`v1 + v2 + b11 GBDT`):** **`<= 16 h`** total on `1x A100-40GB` (`v1 = 6.28 h` verified).

---

## 2. Exact Timeline (`23:00 UTC` Deadline Trap), Prizes & Submission Limits

- **Start:** `2026-11-17 23:43:26 UTC` (`2026-11-18 00:43:26 CET`)
- **Final Submission / Merger Close:** **`2026-12-20 23:00:00 UTC`** (`2026-12-21 00:00:00 CET` — **59 minutes earlier** than standard Kaggle `23:59 UTC` deadlines!)
- **Internal Experiment Freeze:** **`2026-12-18 20:00 CET`**
- **Prizes (`$10,001`, Top 8 on Private LB):** `1st = $3,001` | `2nd–8th = $1,000 each` (`8` total paid places).
- **Limits (`Rule B.1–B.2`):** Max `5` submissions/day, up to `2` Final Submissions, max team size `5`.

---

## 3. Licenses, External Data, Age Eligibility & Test Self-Training

- **Winner License (`Rule B.5.a`):** Worldwide **Non-Exclusive** commercial license to ROGII.
- **Open-Source Dependencies (`Rule C.6.c` & Carve-Out `Rule C.6.b`):**
  - Open-source code MUST use an **OSI-approved license that in no event limits commercial use** (`MIT`, `Apache-2.0`, `BSD-3-Clause` only: `PyTorch`, `timm` `resnet34d` Apache-2.0 & `convnext_tiny.fb_in1k` MIT, `LightGBM` MIT, `OR-Tools` Apache-2.0, `NumPy`/`SciPy`/`OpenCV` BSD/Apache-2.0). Avoid `AGPL-3.0` (`ultralytics`) and `CC-BY-NC` code.
  - `Rule C.6.b` explicitly exempts input data & pretrained weights from open-source relicensing; `Rule B.6` permits free publicly available external data/models.
- **Competition Data (`Rule B.4`):** `CC BY-NC-SA 4.0` (competition & non-commercial/academic use only; do not redistribute outside official Kaggle datasets).
- **Test Set Conduct (`Rule C.4.b` + `AGENTS.md`):** No hand-labeling or systematic LB probing; **`AGENTS.md` explicitly states: *"Self-training on the test images is allowed."***
- **Age Eligibility (`Rule C.1.a` + Discussion `#761102`):** Host `Pizzaboi` confirmed directly to `Adam Pípal` that under-18 prize eligibility is valid with appropriate parental/guardian consent.

---

## 4. `AGENTS.md` Details & All 3 Discussion Threads (`#761102`, `#760908`, `#760111`)

- **Test Split & Hard Format Limits:** `1,000` test wells (`30% = 300` Public LB / `70% = 700` Private LB, grouped split preventing scan near-duplicates across train/test). Emit **whole numbers (`ints`)**, compact JSON `separators=(",", ":")`, `MAX_CURVES = 300`, `MAX_POINTS = 5,000,000`, `MAX_COORD = 1,000,000`, `MAX_CURVE_LENGTH = 2,000,000 px`.
- **`zone` & Metric Nuance (`AGENTS.md`):**
  - Everything outside `zone` incurs zero penalty. Inside `zone`, annotators did **not** trace every curve: extra predictions inside `zone` cost `+0.5 * spurious`.
  - Host emphasizes: *"in our experiments almost all of the lost score is **fragmentation** ... and **merging** ... not pixel accuracy."* Matching is strictly local per `1,600`-row window.
- **Discussion `#760111` (*"Strange trace examples"* — `I_luv_magick` & Host `Pizzaboi`):**
  1. **`fb4c2baf` annotation mismatch:** Host confirmed human annotator error (`fb4c2baf` was our `0.0000` worst well in Phase 0).
  2. **Wrap-around "Jumping lines" (`99.6%` joined in `b12`, `45.2%` of Phase 3a holes):** Host confirmed verbatim: *"The 'jumping lines' are intended: a curve that leaves its track and re-enters on the other side is joined across the track and counts as one curve."* Thus wrap-around transitions MUST be joined across the track as a **continuous straight segment (WITHOUT `null`)** so `1 px` resampling recovers all track-crossing points and prevents window fragmentation!
- **Discussion `#760908`:** Host confirmed both competition datasets will remain available after the competition.

---

## 5. Live Public Leaderboard Snapshot (`2026-12-01 13:19 CET`, `209` Teams)

- `#1 honorr`: **`0.9029`** | `#2 Youssef Aboelwafa`: `0.8962` | `#3 Seong-Min Park`: `0.8952` | `#4 Salty Taro`: `0.8949` | `#5 Mevlana Yalçın`: `0.8920` | `#6 Aleksey SCHUKIN`: `0.8915` | `#7 I_luv_magick`: `0.8906` | **`#8 Ignat (Prize Cutoff)`: `0.8900`** | `#9 popryho`: `0.8847` | `#10 Andrey Chankin`: `0.8800` | `#15 SajayR`: `0.8730` | `#20 Vladimir`: `0.8634` | **`#83 Adam Pípal`: `0.7040`**.
- **Updated Engineering Target:** **`0.895+` `[b12-dev280-nested]` / `[b12-holdout135]`**.
