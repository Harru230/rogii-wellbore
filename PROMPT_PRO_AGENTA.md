# Prompt pro spuštění Oracle diagnostiky a první iterace na WSL2 / GCP

Níže je hotový, soběstačný prompt, pokud chceš úlohu předat coding agentovi přímo na svém PC (WSL2) nebo na GCP VM s nainstalovaným `kaggle` CLI:

---

```text
Pracuješ v repozitáři `~/rogii` pro Kaggle soutěž `rogii-2-wellbore-curve-tracing` (metrika Curve-PQ: TAU=4.0 px, STEP=1.0 px, MIN_LEN=50 px, PAIR_F_MIN=0.5, okna WINDOW=1600 řádků).

Pravidla práce a reportování:
1. Nikdy neupravuj oficiální `data/metric.py`. Všechna skóre počítej nezměněným `data/metric.py` (po stažení nejdřív ověř shodu přes `python crosscheck.py`).
2. Batch `b12` (`data/train_curves_b12.csv`) je striktní out-of-fold validace. Nikdy na něm netrénuj ani nelaď prahy per-well; u každého reportovaného čísla vždy uváděj:
   - tag splitu (`[b12-oof]`, `[b01-in-sample]`, nebo `[b01..b11-cv / nested]`),
   - přesný zdrojový soubor (např. `data/train_curves_b12.csv`),
   - přesný klíč metriky (`curve_pq`, `pairs/win`, `missed/win`, `spurious/win`).
3. Používej výhradně komerčně čisté open-source knihovny a váhy (BSD / MIT / Apache-2.0, žádné AGPL/GPL/CC-BY-NC kvůli pravidlu B.5 a C.6.c).

Proveď postupně tyto kroky:

Krok 1 — Stažení b12 a crosscheck metriky (CPU, 0 GPU hodin):
- Spusť `bash scripts/download_b12.sh` (stáhne `metric.py`, `metric_native.rs`, `AGENTS.md`, `sample_submission.csv`, `train_curves_b12.csv`, zkompiluje Rust kernel a ověří `SHODA` v `crosscheck.py`).
- Volitelně stáhni i `train_masks_b12` a 20 ukázkových `.tif` z `train_images_b12` pro kontrolu skutečné šířky masek a barev.

Krok 2 — GT-Mask Oracle a exaktní rozpad ztrát na b12 (`oracle.py`):
- Spusť:
  `python oracle.py --csv data/train_curves_b12.csv --metric-path data/metric.py --widths 1,5 --limit 100 --tag "[b12-oof]" --out work/oracle_b12_100.csv`
  (kde šířka 1 px je ideální střednice a šířka 5 px = poloměr ~2-3 px odpovídá toleranci TAU=4 px; pokud máš stažené `train_masks_b12`, přidej `--masks-dir data/train_masks_b12`).
- Vypiš kompletní tabulku se sloupci `stage | tag | source_file | metric_key | curve_pq | pairs/win | missed/win | spurious/win` a přesný rozpad ztrát (delty oproti `0_gt_identity = 1.0000`):
  a) ztráta z nepropojených `null` mezer / přerušovaných čar a zahazování úseků pod `MIN_LEN = 50 px` (`1_break_null_gaps`),
  b) četnost a ztráta z rozpojení "jumping lines" (wrap-around přes šířku tracku, `2_break_jumping_lines`) + zjisti z výstupu `oracle.py`, kolik skoků v GT je spojeno přímo bez `null` vs. s `null`,
  c) čistá ztráta z rasterizace + skeletonizace + Douglas-Peucker bez křížení (`3_isolated_curves_baseline` pro w=1 a w=5),
  d) čistá ztráta ze slévání na křižovatkách `deg >= 3` v nezměněném baseline `curves_from_mask` (`4_combined_mask_baseline - 3_isolated_curves_baseline`),
  e) zisk nového trackeru `curves_from_mask_v2` (`5_combined_mask_tracker_v2_gray` a `6_combined_mask_tracker_v2_rgb`).

Krok 3 — Ladění `src/tracker.py` na nested splitu (`b11` tune -> `b12` test):
- Pokud `5_combined_mask_tracker_v2` ztrácí na `b12` víc než 0.05 bodu oproti `0_gt_identity`, stáhni `train_curves_b11.csv`, odlaď parametry křižovatek/mezer v `src/tracker.py` na `b11` (`[b11-tune]`) a změř finální skóre jednou na `b12` (`[b12-oof / nested]`). Zapiš obojí do `EXPERIMENTS.md`.

Krok 4 — Trénink zone-masked multi-head sítě (`b01..b11`):
- Ověř GPU přes `nvidia-smi` a spusť první smoke-run na `b01,b02,b03` (`--arch resnet34d --crop-size 512 --epochs 15`), vyhodnoť na `b12` přes `python -m src.infer --mode val` a zaznamenej do `EXPERIMENTS.md`.
- Pokud `[b12-oof]` překoná `0.70+`, spusť plný trénink na `b01..b11` s `convnext_small.fb_in22k` a vygeneruj zvalidovaný `submission.csv.zip`.
```
