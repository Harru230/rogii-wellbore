# ROGII Wellbore Curves Recognition — Kompletní Master Handoff & Vítězný Plán k `0.91–0.93` (`2026-12-10`)

Tento dokument obsahuje **veškerý technický, matematický, forenzní i provozní kontext projektu**, aby na něj mohl okamžitě a bez ztráty jediné informace navázat libovolný AI agent, lokální vývoj na domácí pracovní stanici s **RTX A6000 (`48 GB VRAM`)**, nebo další konverzace.

---

## 1. Cíl, Termíny & Neporušitelná Pravidla (Soutěžní + Provozní)

### 1.1 Cíl a Deadliny
- **Soutěž:** Kaggle `rogii-2-wellbore-curve-tracing` (metrika `Curve-PQ`: `TAU=4.0 px`, `STEP=1.0 px`, `MIN_LEN=50 px`, `PAIR_F_MIN=0.5`, `WINDOW=1600` řádků).
- **Cíl:** **1. místo (`$3,001`, cílové skóre `0.915–0.930+`)**, tvrdá podlaha **Top 8 (`$1,000`, aktuálně `~0.903` a roste)**.
- **Aktuální Public LB špička (`2026-12-08`):** `#1 = 0.9093` (`Youssef Aboelwafa`), `#8 = 0.9030` (`Salty Taro`), `#20 = 0.8937`.
- **Naše aktuální Public LB (`P4B_4_c4b_dual_rank2r`):** **`0.7828`** (`[b12-dev280-nested] = 0.7909`; připravený neodeslaný `P4B_5_full_union_rank2r` má `[b12-dev280-nested] = 0.7960`).
- **Kritické termíny (POZOR NA `23:00 UTC` PAST!):**
  - **Interní freeze & jednorázové odemčení `b12 holdout135`:** **`2026-12-18 20:00 CET`**
  - **Tvrdý konec soutěže (Final Submission Close):** **`2026-12-20 23:00:00 UTC`** = **`2026-12-21 00:00:00 CET`** (*o 59 minut dříve než standardní Kaggle `23:59 UTC`!*).
  - **Limity submisí:** Max `5` submisí denně, výběr max **`2` finálních submisí** pro Private LB (`30% = 300` vrtů Public LB, `70% = 700` vrtů Private LB).

### 1.2 Pravidla Soutěže (Ověřeno Auditem v `RULES_AND_RUNTIME_AUDIT.md` & `LICENSES.md`)
1. **Žádný limit na dobu běhu při odevzdání (`CSV / .csv.zip` upload):**
   - Kaggle Notebooks (Code tab) jsou v této soutěži **vypnuté**. Odevzdává se přímo soubor `submission.csv.zip` (přes web nebo `kaggle competitions submit`).
   - Pořadí určuje **100 % Private LB `Curve-PQ`** (`Rule C.7.a`), žádná penalizace za rychlost/FLOPs. Při shodě skóre rozhoduje dřívější čas nahrání (`Rule C.7.b`).
   - Vítězové (Top 8) po skončení dodávají sponzorovi (ROGII) plně reprodukovatelný end-to-end kód (příprava dat -> trénink -> inference -> post-processing, seedy, checkpointy, popis prostředí podle `WinningModelDocumentationGuidelines`, `Rule B.7.a`). Veřejné publikování kódu se nevyžaduje.
2. **Licence kódu a pretrained modelů z internetu (`Rule B.5.a`, `Rule B.6`, `Rule C.6.b`, `Rule C.6.c`):**
   - Vítěz uděluje ROGII celosvětovou nevýhradní **komerční licenci**. Veškerý open-source kód a pretrained váhy **MUSÍ mít komerčně čistou OSI licenci (`MIT`, `Apache-2.0`, `BSD-3-Clause`)** a být veřejně a zdarma dostupné všem účastníkům.
   - **PŘÍSNÝ ZÁKAZ:** `AGPL-3.0` / `GPL` (např. `ultralytics` YOLOv8/v11!), `CC-BY-NC`, a váhy `*.in22k*` / ImageNet-21k s nekomerčními akademickými podmínkami.
3. **Self-training na testovacích obrázcích JE POVOLEN (`AGENTS.md` / `Rule C.4.b`):**
   - V `AGENTS.md` sponzor výslovně uvádí: ***"Self-training on the test images is allowed."*** (Zakázáno je jakékoliv ruční anotování testovacích obrázků nebo systematické LB probing).
4. **Validační disciplína a nedotknutelné soubory:**
   - **`b12 holdout135` (`135` vrtů) je 100 % zamčený a nedotčený** až do jednorázového finálního výběru `2026-12-18 20:00 CET` (`scripts/eval_holdout135_freeze.py`).
   - Neuronové sítě trénovat **výhradně na `b01..b10`** (~4 500 vrtů; případně + povolený pseudo-label self-training na `test_images_01/02`). Nikdy netrénovat neuronové váhy na `b11` ani `b12`!
   - Meta-modely (`EdgeLinkerGBDT`, `WindowRanker2Round`) trénovat na **`b11` 5-fold GroupKFold OOF** (`180` až `~500` vrtů) a vyhodnocovat striktně **`[nested]` na `b12-dev280`** (`n=280` = `seen80` + `fresh200`).
   - Nikdy neměnit `metric.py`, `src/curve_pq.py` ani zmrazené Phase 4b referenční skripty (`scripts/kaggle_phase4b_b11_dev280.py`, `scripts/kaggle_sub_phase4b.py`, `scripts/audit_phase4b_parity_and_errors.py`, dataset `adamppal/rogii-phase4b-code`).
   - Všechny GitHub repozitáře (`Harru230/rogii-wellbore`) a Kaggle datasety/kernely držet **`is_private: true`**.

### 1.3 Tvrdá Provozní Pravidla (Zálohy, Smoke Benchmark & `0 Kč` — BEZ VÝJIMKY)
1. **Povinný smoke benchmark na nejtěžším vstupu PŘED jakýmkoliv delším GPU během:**
   - Nikdy nespouštět vícehodinový běh bez předchozího změření skutečného času na **5 reálných vrtech včetně nejvyššího vrtu** (např. `--n-b11-limit 5 --b12-limit 5`, `H >= 120 000 px`). Plný běh spustit až po ověření sekund/vrt a spotřeby RAM/VRAM.
2. **Povinné průběžné zálohy (resume checkpointy) na trvalý disk v KAŽDÉ fázi:**
   - Mezivýsledky žádné dlouhé fáze **nesmí ležet pouze v `/tmp` nebo `/dev/shm`**.
   - Každý trénovací, evaluační i submisní skript musí ukládat inkrementální checkpoint s podporou automatického **resume** přímo na trvalé úložiště (`out_dir` na lokálním SSD / Google Drive) nejpozději **každých `<= 25–50` vrtů nebo každých `<= 15–20 minut`**, a funkčnost resume musí být ověřena testem.
3. **Striktní `0 Kč` a preference domácí RTX A6000 (`48 GB VRAM`):**
   - Nikdy nepoužívat Pay-As-You-Go ani dokupování kreditů. Na Colabu zbývá `7.57 CU` (nechat jako železnou rezervu); veškerý těžký trénink a `1000`-well test inferenci spouštět primárně na domácí **RTX A6000 (`48 GB VRAM`, `768 GB/s`, `0 Kč`, `0 CU`)**.

---

## 2. Exaktní Matematika `Curve-PQ`, 6 Invariantů (`I1–I6`) & Kde Přesně Leží `0.13` Bodu do `0.93`

### 2.1 Přesný Vzorec Metriky (`src/curve_pq.py:398-431`)
Každý vrt se rozřeže po globálních horizontálních oknech výšky `WINDOW = 1600` řádků: `ya = 1600 * k`, `yb = 1600 * (k + 1)`.
Uvnitř každého aktivního okna `k` (oříznutého na `zone`, přičemž souvislé úseky kratší než `MIN_LEN = 50 px` se zahodí) se křivky převzorkují s krokem `STEP = 1.0 px`:
- Pro každou dvojici predikce `p` a GT křivky `g` se spočte:
  - `precision = podíl bodů p ve vzdálenosti <= TAU (4.0 px) od g`
  - `recall = podíl bodů g ve vzdálenosti <= TAU (4.0 px) od p`
  - `F(p, g) = 2 * precision * recall / (precision + recall)`, pokud `F >= 0.5`, jinak `0.0`.
- Maďarský algoritmus (`linear_sum_assignment(-F)`) maximalizuje součet `F` spárovaných dvojic (`ok := F[r, c] >= 0.5`):
  - `pairs = count(ok)`, `missed = n_g - pairs`, `spurious = n_p - pairs`
  - **`window_PQ = sum(F_matched) / (pairs + 0.5 * missed + 0.5 * spurious) = sum(F_matched) / (0.5 * (n_g + n_p))`**
- Skóre vrtu je **nevážený průměr** (`weighted=False`) přes všechna okna s `n_g > 0`.

### 2.2 Šest Ověřených Invariantů Metriky (`I1–I6`)
1. **`(I1)` Bag-of-Parts uvnitř `1600 px` okna:** Všechny `None`-oddělené části jedné predikované křivky uvnitř okna `k` (každá `>= 50 px`) se sloučí do jednoho mračna bodů `_Curve(pts)`. Pořadí částí nehraje roli; `None` nevytváří spojnici. *(Pozor na wrap-around „jumping lines“: horizontální skok z pravého okraje tracku na levý okraj MUSÍ být spojen přímým segmentem BEZ `None`, protože GT obsahuje přímou přechodovou čáru a `1 px` převzorkování na ní měří recall!)*
2. **`(I2)` Identita jmenovatele `0.5 * (n_g + n_p)`:** Počet spárovaných dvojic `pairs` se ve jmenovateli vyruší! Každá predikovaná křivka v okně přidá do jmenovatele `+0.5`, a proto se vyplatí ji nechat v okně právě tehdy, když její očekávaný marginální příspěvek do čitatele `Δ(sum F)` překročí `0.5 * PQ_k` (~`0.40–0.45`).
3. **`(I3)` Hranice oken `y = 1600 * k` jsou 100 % známé i na testu:** Nikdy nevkládat umělé `None` do pásma `1600 * k ± 60 px` (jinak ořez okna zahodí pahýly `< 50 px`!). Horizontální úseky ležící přesně na `y = 1600 * k` emitovat do obou sousedních oken.
4. **`(I4)` Volná duplikace sdílených kmenů (`shared stems`):** Když `2` (nebo `3–4`) GT křivky splývají na stejném kmeni `S` (vzdálenost `<= 4 px`) a pak se větví do `A'` a `B'`, naklonování kmene `S` do **obou** predikcí (`S + A'` a `S + B'`) dá `F = 1.0` oběma GT křivkám místo `1 pair + 1 missed`.
5. **`(I5)` Slot Recycling (`0.999993` na všech `415` `b12` GT vrtech!):** Protože okna `1600 * k` se vyhodnocují zcela nezávisle, identita křivky **nemusí** přecházet přes hranici `y = 1600 * k`. Rozřezání křivek po oknech `1600 * k` a zabalení nezávislých okenních predikcí přes `None` do recyklovaných slotů (`slice_and_pack_window_slots`) dává na pravých GT `0.999993` s mediánem `4` a maximem `26` křivek/vrt (žádné riziko limitu `MAX_CURVES = 300`).
6. **`(I6)` Kritérium filtrace po oknech:** Prázdné/slabé okno jedné křivky lze bezpečně vynechat, aniž by to poškodilo ostatní okna.

### 2.3 Vývoj Skóre a Forenzní Rozpad Ztráty (Proč Jsme na `0.796` a Kde Přesně Leží `0.93`)

#### Dosavadní vývoj:
- `Phase 0` (`resnet34d` baseline): `0.5802` Public LB
- `Phase 2a` (`v1 resnet34d` EMA `b01..b10` + `tracker_v2` `S5`): `0.7030` `b12-oof` / `0.7040` Public LB
- `Phase 3d` (`v2 convnext_tiny` 10-ch `center_10` `D2`): `0.7313` `[b12-dev280-nested]` / `0.7146` Public LB
- `Phase 4a.2` (na čistých binárních PNG maskách = horní strop samotného grafového trackeru bez šumu obrazu): **`0.8835`** na `unseen150`
- `Phase 4b` (`v1 + v2` `prob2x` + `EdgeLinkerGBDT` [`AUC=0.9337`] + `HiGHS MCF k=2` + `WindowRanker2Round`):
  - `P4B_4_c4b_dual_rank2r` (`1-SE` parsimonie): **`0.7909`** `[b12-dev280-nested]` -> **`0.7828` Live Public LB** (`100/100` exaktní `eval == sub` parita, `diff = 0.000000`)
  - `P4B_5_full_union_rank2r` (`MCF_k2 + c4b_c10 + c4b_ens`): **`0.7960`** `[b12-dev280-nested]` (`+0.0051`, `P = 1.0000`; `fresh200 = 0.7986`; na testu zatím neodesláno).

#### Exaktní forenzní audit `P4B_5` (`adamppal/rogii-phase4b-audit50`, `1,936` oken, `8,209` GT křivko-oken):
1. **Pixelová detekce U-Netů (`v1 + v2`) UŽ NENÍ PROBLÉM:**
   - `1_neural_fn` = `31` (`3.0 %` missed), `2_hyst_thresh_fn` = `39` (`3.8 %`), `3_reeb_or_minlen_fn` = `5` (`0.5 %`) -> dohromady jen **`7.2 %` všech missed (< `0.9 %` všech GT křivek!)**. Naše sítě vidí prakticky 99 % čar.
2. **Zdroj ztráty #1 (`+0.0430` PQ bodu!): Nedokonalé `F < 1.0` u UŽ SPÁROVANÝCH křivek:**
   - Na `audit50` má `P4B_5` `eval_pq = 0.8681`, ale **`PQ_if_matched_F1=1.0 = 0.9111` (`+0.0430` bodu!)** (`matched_F mean = 0.9161`, zatímco medián `p50 = 0.9961`).
   - Důvod: Když se dvě křivky v okně `1600 px` překříží a predikce v polovině okna prohodí identitu (nebo jí chybí kus za křížením), dostane `F ≈ 0.55–0.75` místo `0.99` — pár se sice započítá, ale čitatel `sum(F_matched)` ztratí `0.25–0.45` bodu na každé takové křivce!
3. **Zdroj ztráty #2 (`63.1 %` všech `MISSED` + `32.0 %` všech `SPURIOUS`): Sdílené kmeny a Chiméry:**
   - `5_shared_stem_stolen` = **`457 / 1039` (`44.0 %` všech missed)**
   - `6_chimera_or_merged` = **`198 / 1039` (`19.1 %` všech missed, z toho `194` multi-GT)**
   - `3_mixed_multi_gt_chimera` = **`224 / 699` (`32.0 %` všech spurious)**
   - Důvod: Bottom-up pipeline (`hysteresis_mask` -> horizontální souvislé runy -> Reeb DAG) slije každé dvě blízké nebo překřížené čáry do jednoho pixelového blobu ještě *před* stavbou grafu, a MCF má navíc limit kapacity `k = 2` (nezvládne `3–5` splývajících křivek).
4. **Zdroj ztráty #3 (`42.2 %` všech `SPURIOUS` + `23.5 %` všech `MISSED`): Duplikáty v `Union` poolu a práh Rankeru:**
   - `1_dup_of_matched_gt` = **`295 / 699` (`42.2 %` spurious v `P4B_5`, nárůst `+184` oproti `P4B_4`)**
   - `4_ranker_filtered` = **`244 / 1039` (`23.5 %` missed)**

> **Zásadní strategický závěr pro útok na `0.91–0.93`:**
> Samotné drobné ladění GBDT nad pixelovými Reeb runy má strop kolem `~0.82–0.85` (dokonce i na dokonalých GT PNG maskách bez šumu dal Reeb+MCF+Ranker v `Phase 4a.2` `0.8835`!).
> Týmy na `0.903–0.910+` proto řeší úlohu přímo jako **Per-Window Multi-Instance Curve Segmentation** uvnitř `1600 px` oken (kde nezávislé instanční masky nemají žádný connected-component bottleneck, přirozeně duplikují sdílené kmeny pro `k = 2, 3, 4, 5+` křivek a drží identitu přes křížení i wrap-around skoky po celé šířce tracku `W`). Spojením takového **Per-Window Query Instance Decoderu** s naším subpixelovým hřebenem `v2_c10` a fúzí do našeho `WindowRanker2Round` (`Union` pool) máme přímou, realistickou cestu k **`0.91–0.93`**.

---

## 3. Osmidenní Vítězný Plán k `0.91–0.93` na Domácí RTX A6000 (`2026-12-10` -> `2026-12-18`)

### Fáze 1 (Den 0–1: `10.–11. 12.`) — Změřený Smoke Test, Dokončení `Phase 4b+` (`ARM_2` + Diagnostika) & `v3-B` Pilot na RTX A6000
Všechen kód pro `Phase 4b+` i `v3-B` je **už napsaný, opravený (GPU strip akumulátor + vektorizace hran + resume checkpointy) a otestovaný** (`commit 0d7b509`).
1. **Krok 1A — Povinný 5-vrtový smoke benchmark na RTX A6000 (~2–5 min):**
   ```bash
   cd ~/rogii && git pull origin main
   python -u scripts/kaggle_phase4b_plus_ablation.py \
     --data-root /cesta/k/rogii_data \
     --out-dir ./work/smoke_p4bp_5wells \
     --v1-weights /cesta/k/resnet34d_b01_b10_ema.pt \
     --v2-weights /cesta/k/convnext_tiny_v2_b01_b10_ema.pt \
     --cpu-workers 10 --max-inflight 12 --tile-batch 6 \
     --n-b11-limit 5 --b12-limit 5
   ```
   *Kontrola:* Ověř přesný čas na nejvyšší vrt, že `VRAM < 24 GB`, a že se v `./work/smoke_p4bp_5wells` vytvořily `progress_heartbeat.json`, `phase4b_plus_report.txt` a `claude_diagnostics_report.txt`.
2. **Krok 1B — Plný běh `Phase 4b+` na RTX A6000 (s automatickými resume checkpointy `_ckpt_b11_step2_3.pkl` a `_ckpt_dev280_results.pkl`):**
   ```bash
   python -u scripts/kaggle_phase4b_plus_ablation.py \
     --data-root /cesta/k/rogii_data \
     --out-dir ./work/phase4b_plus_full \
     --v1-weights /cesta/k/resnet34d_b01_b10_ema.pt \
     --v2-weights /cesta/k/convnext_tiny_v2_b01_b10_ema.pt \
     --cpu-workers 10 --max-inflight 12 --tile-batch 6
   ```
   *Výstup:* Okamžitý zisk z `ARM_2_dup_clusters` / `ARM_3_both` (`40 -> 46` R2 cluster-fusion features proti `42.2 %` spurious duplikátům v `P4B_5`), exaktní `O1..O3` oracle čísla a plný 5dílný rozpad na `dev280`.
3. **Krok 1C — Už hotový `v3-B` Pilot (`12D` pixel embedding + `split_runs_by_embedding`) na RTX A6000:**
   - Nejprve 10-well smoke test (`--wells-per-epoch 10 --epochs 1`), poté `2` epochy po `400` vrtech z `b01..b10` (`scripts/train_v3b_embedding.py` + `scripts/eval_v3b_stopgate.py`). Pokud zlepší `b11` OOF (`delta >= +0.010, P > 0.95`), ponechat `v3-B` rozdělené Reeb tracky jako silný kandidátní stream do `Union` poolu!

---

### Fáze 2 (Den 2–5: `12.–15. 12.`) — Hlavní Architektonický Skok k `0.91–0.93`: `Phase 5` Per-Window Query Instance Curve Segmenter + Subpixel Ridge Snap + 4-Stream Union Ranker

Toto je klíčový krok, který překonává topologický strop pixelových komponent (`~0.83–0.85`) a útočí přímo na `0.91–0.93`:

#### 3.2.1 Architektura `Phase 5` (`src/window_query_segmenter.py` + `scripts/train_phase5_query_inst.py`)
- **Formulace přímo v jednotkách metriky (`1600 px` okno):**
  - Protože `metric.py` hodnotí každé okno `[1600*k, 1600*(k+1)]` nezávisle (`I1`, `I3`, `I5`), trénujeme přímo na oknech výšky `1600` řádků z `b01..b10` (`~4 500` vrtů = **`~120 000` trénovacích oken!**) s malým kontextovým přesahem `±64 px` nahoře/dole (který se před skórováním ořízne na `[1600*k, 1600*(k+1)]`).
  - **Vstup (`7` kanálů!):** `[R, G, B, rel_x]` z `.tif` obrázku **+ zamražené/předpočítané kanály `[v2_c10, valley, mult2]`** (nebo end-to-end komerčně čistý encoder)! Přidání ostrého `v2_c10` hřebene na vstup způsobí, že transformer nemusí hledat tenké 1px čáry v šumu od nuly, ale soustředí 100 % kapacity na **identitu křivek přes křížení, rozdělení sdílených kmenů a spojení wrap-around skoků přes celou šířku `W`**!
  - **Backbone + Multi-Scale Pixel Decoder + Mask2Former Query Decoder (`MIT` / `Apache-2.0`):**
    - Backbone: `convnext_base.fb_in1k` (**MIT**) nebo `swin_base_patch4_window7_224.ms_in1k` (**MIT**) nebo `facebook/dinov2-base` (**Apache-2.0**) s anizotropním rozlišením (zachovat vysoké vertikální i horizontální rozlišení přes FPN / Deformable Pixel Decoder na stride `/4` pro mask logits a `/2` refine).
    - `N = 36` naučených instančních queries (`max` GT křivek v okně na `b12` je `26`, medián `4`).
    - Každá query `q` predikuje:
      1. `p_obj(q) ∈ [0, 1]` (pravděpodobnost, že jde o skutečnou anotovanou GT křivku uvnitř `zone` — přímo potlačuje `5_unannotated_ink`, mřížku i záhlaví!),
      2. **Nezávislou binární masku `M_q(y, x) = sigmoid(E_q · F_pixel(y, x))` přes celé okno!**
         - **KRITICKÉ:** Použít **nezávislý `sigmoid` pro každou query, NIKDY `softmax` přes queries!** Díky nezávislému `sigmoid`u mohou Query 1, Query 2 i Query 3 současně aktivovat `M_q(y, x) > 0.5` na **témže sdíleném kmeni `S`** (`k = 2, 3, 4, 5+` bez jakéhokoliv kradení kmenů!).
- **Loss funkce = Diferencovatelný Surrogát `Curve-PQ`:**
  - Online **Maďarské párování (`linear_sum_assignment`)** mezi `N = 36` predikovanými maskami a `K` GT dilatačními pásky (`r = 2.5 px`, odpovídající `TAU = 4.0 px`) uvnitř `zone`:
  - `L = 2.0 * L_dice(M_q, G_k) + 2.0 * L_focal_bce(M_q, G_k) + 1.0 * L_cls(p_obj)` se **3× vyšší vahou pixelů v okolí křížení a sdílených kmenů (`overlap_mask`)**, aby se queries naučily neprohazovat větve za křížením!
  - **Povinné průběžné ukládání:** Checkpoint modelu (`last.pt`, `ema.pt`, optimizer, step) ukládat na disk každých **15 minut / 1 000 kroků** s automatickým `--resume`. Na RTX A6000 (`48 GB VRAM`, `bf16`/`fp16` AMP) trvá trénink na `b01..b10` oknech cca `10–14 hodin` čistého času.

#### 3.2.2 Subpixel Ridge Snapping + Bezriziková Fúze do `WindowRanker2Round` (`b11` OOF -> `b12-dev280`)
- Samotná maska na stride `/2` nebo `/4` má přesnost ~`1.5–2.5 px`. Přitažením každé řádkové komponenty masky `M_q > 0.45` na lokální subpixelové maximum `v2_c10` (`TAU = 4.0 px`) získáme **subpixelově přesnou polyline s `F -> 0.99+`**, přičemž maska `M_q` drží správnou globální identitu přes křížení i wrap-around skoky!
- **4-Stream Union Fúze (nulové riziko regrese):**
  - V každém `1600 px` okně spojíme kandidáty ze všech 4 zdrojů:
    `Pool_Phase5 = QueryInstanceTracks + MCF_k2_Tracks + C4b_c10_Tracks + C4b_ens_Tracks`
  - Přetrénujeme náš 2-kolový `WindowRanker2Round` (s `use_dup_clusters=True` + novými příznaky `query_p_obj`, `query_mask_iou_with_c4b`, `n_agreeing_streams`) na **všech ~500 vrtech `b11` (5-fold GroupKFold OOF)**!
  - Vyhodnotíme striktně `[nested]` na `b12-dev280` (`n=280`): každý krok musí prokázat párový bootstrap zisk (`P > 0.95`).

#### 3.2.3 Povolený Test-Time Self-Training (`Den 5: 15. 12.`, `AGENTS.md`)
- Pokud `Phase 5` na `dev280` překročí `0.88+`, vygenerujeme na `1 000` testovacích vrtech (`test_images_01/02`) predikce a vybereme pouze **ultra-čistá okna** (kde všechny vybrané křivky v okně mají `R2_score >= 0.85` a nízkou entropii masek) jako pseudo-labely pro krátký `1-epoch` fine-tune (`lr = 2e-5`, EMA) s `b01..b10` replay mixem `70 % train / 30 % test_pseudo`. Zisk ověříme analogickým pseudo-label experimentem na `fresh200` (bez dotyku GT!).

---

### Fáze 3 (Den 6–8: `16.–18. 12.`) — 50-Well Parita, `1000`-Well Test Inference s Checkpointy & Freeze
1. **`16. 12.` — Povinný 50-Well `eval`-vs-`sub` Parity Audit:**
   - Stejně jako v `audit_phase4b_parity_and_errors.py` ověřit na 50 vrtech `max_abs_pq_diff == 0.000000` a `100/100` shodu výstupů.
   - Ověřit jeden veřejný LB submit pro potvrzení skoku z `0.7828` na `0.90+`.
2. **`17. 12.` — Plná `1 000`-Well Test Inference na RTX A6000 (s inkrementálním ukládáním po 25 vrtech!):**
   - Každých 25 dokončených testovacích vrtů zapsat na disk do `partial_submission.jsonl` / `.parquet`, aby při jakémkoliv přerušení pokračoval od 26. vrtu.
   - Zkontrolovat tvrdé formátové limity: celá čísla (`int`), `1000` unikátních ID, `non_empty = 1000/1000`, `<= 300` křivek/vrt, `< 5,000,000` bodů/vrt, žádné `NaN`/`Inf`.
3. **`18. 12. 20:00 CET` — Jednorázové Odemčení `b12 holdout135` (`scripts/eval_holdout135_freeze.py`):**
   - Jedinkrát vyhodnotit kandidátní finální modely na zamčených `135` vrtech `holdout135`.
   - Vybrat **2 finální submise** (1. nejsilnější plný `Phase 5 + Phase 4b+ Union`, 2. diverzitní / konzervativnější varianta), nahrát a zaškrtnout obě na Kaggle **nejpozději `19.–20. 12.` (dlouho před `2026-12-20 23:00:00 UTC`!)**.
   - Zkompletovat `README.md`, `REPRODUCE.md`, `LICENSES.md`, `requirements.txt` a SHA-256 manifesty váh pro vítězný audit ROGII.

---

## 4. Použití Ostatních Modelů na Internetu (Pravidla + Praktický Přehled)

### 4.1 Pretrained Neuronové Modely z Internetu Přímo do Soutěžního Řešení
Podle **`Rule B.6`** (External Data & Models), **`Rule B.5.a`** (Commercial License) a **`Rule C.6.b/c`** (OSI Commercial-Friendly Open Source):
- **ANO, veřejně a zdarma dostupné pretrained modely z internetu (HuggingFace, `timm`, PyTorch Hub, Meta Research) POUŽÍT MŮŽEME**, pokud mají **komerčně čistou OSI licenci (`MIT`, `Apache-2.0`, `BSD-3-Clause`)** — a to jak pro kód, tak pro samotné váhy!

| Model / Knihovna na internetu | Licence (Kód + Váhy) | Verdikt pro ROGII | Kde se nám nejvíc hodí |
|---|---|---|---|
| `timm`: `convnext_small.fb_in1k`, `convnext_base.fb_in1k`, `convnext_large.fb_in1k` | **MIT** | **POVOLENO** | Silnější U-Net nebo backbone pro `Phase 5` Query Decoder |
| `timm`: `swin_small_patch4_window7_224.ms_in1k`, `swin_base_patch4_window7_224.ms_in1k` | **MIT** | **POVOLENO** | Hierarchický Vision Transformer backbone pro `1600 px` okna |
| `timm`: `resnet34d.ra2_in1k`, `resnet50d.ra2_in1k`, `resnet101d.ra2_in1k` | **Apache-2.0** | **POVOLENO** | Rychlý CNN multi-scale encoder |
| Meta **DINOv2** (`facebook/dinov2-small`, `dinov2-base`, `dinov2-large`) | **Apache-2.0** | **POVOLENO** | Špičkové self-supervised vizuální příznaky (rozlišení barev/stylů čar) |
| Meta **SAM 2 / SAM 2.1** (`facebook/sam2.1-hiera-tiny/small/base-plus/large`) | **Apache-2.0** | **POVOLENO** | Silný Hiera multi-scale image encoder + prompt/mask decoder |
| HuggingFace `transformers`, `timm`, `segmentation_models_pytorch`, `Mask2Former` kód | **Apache-2.0 / MIT** | **POVOLENO** | Implementace Mask2Former / Deformable Pixel + Query Decoderu |
| `*.in22k*` / ImageNet-21k checkpointy (`convnext_*_in22k`, `swin_*_in22k`) | Nejasné / Academic NC | **ZAKÁZÁNO** | Nepoužívat (riziko nekomerčních podmínek ImageNet-21k) |
| `Ultralytics` (`YOLOv8` / `YOLO9` / `YOLO11` / `YOLO-Seg`) | **AGPL-3.0** | **ZAKÁZÁNO** | Nepoužívat (porušuje komerční licenci `Rule C.6.c`) |
| Modely s `CC-BY-NC` nebo custom non-commercial licencí | Non-Commercial | **ZAKÁZÁNO** | Vždy před stažením zkontrolovat `LICENSE` kartu na HuggingFace/GitHubu! |

> **Pravidlo před přidáním jakéhokoliv nového modelu z internetu:** Zkontroluj `LICENSE` soubor na GitHubu i model card na HuggingFace, ulož přesné URL + název licence + SHA-256 checkpointu do `LICENSES.md`.

### 4.2 Externí AI / LLM Kódovací Modely na Internetu (Zdarma při Výpadku Kvóty, `0 Kč`)
Použití externích AI asistentů na psaní kódu a architekturu je 100 % legální (jen nikdy nezveřejňuj soutěžní obrázky/CSV ve veřejných repozitářích). Během 3denního výpadku kvóty můžeš na PC s RTX A6000 nebo na Macu zdarma použít:
1. **Gemini CLI v terminálu (`npx @google/gemini-cli` nebo `gemini`):** Přihlášení osobním Google účtem má bezplatný denní limit, vidí přímo lokální soubory v repozitáři a může rovnou spouštět smoke testy a `pytest`.
2. **Google AI Studio (`https://aistudio.google.com`):** Zdarma přístup k nejsilnějšímu Gemini Pro s **1M tokenovým kontextem** — nahraješ tam tento `HANDOFF.md` + `src/phase4_linker_ranker.py` + `src/v2_extra_infer.py` a necháš si vygenerovat celé moduly pro `Phase 5`.
3. **Claude.ai (Free) / ChatGPT (Free) / DeepSeek (`chat.deepseek.com` — R1/V3 zdarma) / Qwen Chat (`chat.qwen.ai` — Qwen3-Coder zdarma):** Výborné na návrh `Phase 5` Mask2Former query decoderu, kontrolu matematiky loss funkcí a vyhodnocení tabulek z běhů.
4. **VS Code + Cline / Roo Code / GitHub Copilot Free:** Přímo na domácím PC (WSL2) nad složkou `rogii`.

#### Copy-Paste Startovní Prompt pro Jakýkoliv Další AI Model:
```text
Pracujeme na soukromém repozitáři Kaggle soutěže rogii-2-wellbore-curve-tracing (cíl 1. místo / 0.91–0.93 Curve-PQ, deadline freeze 18. 12. 20:00 CET, konec 20. 12. 23:00 UTC).
Nejdřív si přečti celý soubor HANDOFF.md (a podle potřeby RULES_AND_RUNTIME_AUDIT.md, LICENSES.md a EXPERIMENTS.md).
Bezpodmínečně dodržuj tato pravidla:
1. Nikdy nespouštěj dlouhý GPU běh bez předchozího 5-vrtového smoke benchmarku (včetně nejvyššího vrtu) a změření sekund/vrt.
2. Každá trénovací, evaluační i submisní fáze MUSÍ ukládat průběžné resume checkpointy na trvalý disk (out_dir) každých <= 25–50 vrtů nebo <= 15–20 minut (nikdy jen /tmp nebo /dev/shm).
3. Nikdy neměň metric.py, src/curve_pq.py ani zmrazené Phase 4b soubory; b12 holdout135 (135 vrtů) je 100% zamčený do 18. 12.; používej výhradně komerčně čisté OSI licence (MIT / Apache-2.0 / BSD-3-Clause, žádné in22k ani AGPL).
4. Máme k dispozici domácí RTX A6000 (48 GB VRAM, 0 Kč). Navrhni a proveď další krok přesně podle Fáze 1 / Fáze 2 v HANDOFF.md.
```

---

## 5. Kompletní Mapa Repozitáře, Vah a Privátních Datasetů

### 5.1 Klíčové Soubory v Repozitáři (`https://github.com/Harru230/rogii-wellbore.git`, větev `main`)
- **Dokumentace & Pravidla:**
  - `HANDOFF.md` — tento kompletní master dokument
  - `EXPERIMENTS.md` — kompletní log všech naměřených experimentů (`Phase 0` až `Phase 4b-2` `0.7828` LB)
  - `STRATEGY_SYNTHESIS.md` — odvození invariantů `I1–I6` a poučení z předchozích fází
  - `DECISION_RULES.md` — předregistrovaná rozhodovací pravidla z `5. 12.` (neměnit)
  - `RULES_AND_RUNTIME_AUDIT.md` & `LICENSES.md` — audit pravidel soutěže a komerčních OSI licencí
- **Jádro Knihovny (`src/`):**
  - `src/curve_pq.py` & `src/metric_native.rs` — lokální kopie oficiální `Curve-PQ` metriky + nativní Rust jádro (NEMĚNIT!)
  - `src/reeb_v9_fast.py` — hystereze, `carve_valley_prob_u8`, bimodální dělení runů, `slice_and_pack_window_slots` (`I5`)
  - `src/phase4_linker_ranker.py` — `extract_atomic_reeb_graph`, vektorizované `enumerate_candidate_edges` (39 base / 45 plus příznaků), dávkové `label_candidate_edges_gt`, `EdgeLinkerGBDT`, `solve_dag_mcf_tracks` (`HiGHS` / `OR-Tools`, `k=2`), `WindowRanker2Round` (26 R1 + 40 base / 46 dup-cluster R2 příznaků)
  - `src/v2_extra_infer.py` — GPU V-flip TTA fúze + `_CudaExtendedStripAccumulator` pro 6 pravděpodobnostních map + duální tangenty `tan_i8`
  - `src/v3b_embedding.py` — `12D` L2-normalizovaná instanční embedding hlava nad `v2`, pull/push/overlap loss a vektorizované `split_runs_by_embedding`
  - `src/claude_diagnostics.py` — vektorizovaný `split_runs_by_gt_oracle` (`O1`/`O2`), `compute_window_chimera_split_oracle` (`O3`), 4-směrný rozpad `5_shared_stem_stolen`, histogram `matched_F` + příčiny `F < 0.90`, neaditivní LOO analýza `4_ranker_filtered`
- **Spouštěcí Skripty (`scripts/`):**
  - `scripts/kaggle_phase4b_plus_ablation.py` — párová 4-arm ablace (`ARM_0..3`) + `O1..O3` + 5dílná diagnostika + `progress_heartbeat.json` + crash-safe resume (`_ckpt_b11_step2_3.pkl`, `_ckpt_dev280_results.pkl`)
  - `scripts/train_v3b_embedding.py` & `scripts/eval_v3b_stopgate.py` — trénink a `b11` OOF evaluace `v3-B` embeddingu
  - `scripts/colab_run_phase4b_plus_and_v3b.py` — univerzální GPU orchestrátor (stáhne data/váhy, zkompiluje Rust metriku, spustí `phase4b-plus` / `v3b-pilot`)
  - `scripts/kaggle_phase4b_b11_dev280.py`, `scripts/kaggle_sub_phase4b.py`, `scripts/audit_phase4b_parity_and_errors.py` — zmrazené `Phase 4b` skripty (`0.7828` LB)
  - `scripts/eval_holdout135_freeze.py` — jednorázový skript pro `2026-12-18 20:00 CET` freeze na `b12 holdout135`
- **Testy (`tests/`):**
  - `pytest -q tests` (`130 passed, 3 skipped` na CPU bez `torch`; na stroji s PyTorch/CUDA běží kompletních `133` testů vč. `test_phase4b_plus_ablation.py`, `test_claude_diagnostics.py`, `test_v3b_embedding.py`, `test_colab_phase4b_plus_orchestrator.py`).

### 5.2 Privátní Kaggle Datasety & SHA-256 Hashe (`adamppal/*`)
- `adamppal/rogii-v1-weights` -> `resnet34d_b01_b10_ema.pt` (`sha256` prefix: `87af2f3f`)
- `adamppal/rogii-v2-weights` -> `convnext_tiny_v2_b01_b10_ema.pt` (`sha256` prefix: `c4987bd4`)
- `adamppal/rogii-phase4b-results` -> `phase4b_trained_models.pkl` (obsahuje natrénované `P4B_4` [`0.7828` LB] i neodeslané `P4B_5` [`0.7960` `dev280`]), `phase4b_dev280_report.txt`, `phase4b_dev280_summary.json`
- `adamppal/rogii-phase4b-plus-code` -> `rogii_phase4b_plus_repo.tgz.bin` (`sha256` prefix: **`450d9b48`**)
- `adamppal/rogii-phase4b-plus-results` -> cílový privátní dataset pro nahrání reportů z běhů

---

## 7. Změny Kódu `2026-12-10` (večer): Step-Based Checkpointy `v3-B` + Phase 5 Skelet

Bez jakéhokoliv GPU běhu; lokálně na Macu (`python3.9`, bez `torch`) `162 passed, 8 skipped` (`~4 min`).

### 7.1 `v3-B` — Oprava Porušení Zálohovacího Pravidla
- **Problém:** `scripts/train_v3b_embedding.py` ukládal checkpoint jen na konci epochy (2 epochy × 400 vrtů = hodiny bez zálohy), což porušuje pravidlo `HANDOFF.md` §1.3 bod 2.
- **Fix:** nový sdílený modul `src/ckpt_resume.py` (`ResumeCursor`, `resolve_resume_cursor`, `should_checkpoint`, `chunks_to_run`, `build_ckpt_payload`) + mid-epoch save po každém well-chunku, jakmile se naplní **`--save-every-steps 1000`** nebo **`--save-every-min 15`**. Checkpoint nese `epoch_index` (0-based), `chunk_pos` (dokončené chunky) a `in_epoch`; legacy checkpointy bez `in_epoch` se čtou postaru (`epoch` = dokončené epochy), takže staré běhy jdou resumeovat.
- **Nové soubory:** `v3b_heartbeat.json` (epoch/chunk/step/čas), `last.pt` atomic + `last_prev.pt` + `epoch_N.pt`.
- **Testy:** `tests/test_ckpt_resume.py` (8 testů: legacy resume, mid-epoch resume, časový/step budget, `chunks_to_run`, signatura `train_v3b_embedding`).

### 7.2 Phase 5 — Kód Napsán (jádro + trénink), Zatím Bez Běhu
- **`src/window_query_segmenter.py`:**
  - Okna přesně dle metriky (`plan_scoring_windows`, `y = 1600*k`, `±64 px` kontext, řez jen přes `zone`).
  - Přesné zpětné mapování `x_global == x_local`, `y_global == y_local + y_ctx0` (`globalize_parts` / `localize_curves`).
  - GT instance targety na `stride 4` (`build_window_instance_targets`): `masks`, `objectness`, `overlap` (pixely, kde se 2+ křivky překrývají do `TAU`), `valid`.
  - Dekodér maska → polyline: row-run tracking, sdílený kmen může držet víc tracků současně, široký běh (jumping line) se emituje jako přímý seam a spojuje se se střapci **bez `None`** (`_join_adjacent_parts`, invariant `I1`).
  - Subpixel snap na `v2_c10` (vektorizovaný parabolický refine v `x` i `y`, `±TAU`), `parts_to_curve` (None jen mezi skutečnými částmi).
  - `score_window_pq` volá nezměněný `src/curve_pq.score_well`; `overfit_gate_decision` (default `0.90` na `>= 10` oknech).
  - Torch část: `build_window_query_segmenter` (`convnext_base.fb_in1k` MIT, `7` vstupních kanálů, FPN `stride 4`, `36` queries, **nezávislý sigmoid**, žádný softmax), `sincos` 2D pozice, `window_query_loss` (hungarian + Dice + focal, `overlap` váha `3.0`), `select_query_masks`, `compute_frozen_v2_maps` (tiled bf16 `no_grad`, jen `c10/valley/mult2`).
- **`scripts/train_phase5_query_inst.py`:** režimy `smoke` / `overfit` / `train`; okna z `b01..b10` (`validate_train_batches` odmítne `b11/b12`), weighted sampling dle počtu křivek, `--v2-cache-dir` jen pro smoke/overfit (plný běh počítá v2 on-the-fly), resume přes `src/ckpt_resume.py`, `phase5_heartbeat.json`, reporty `phase5_smoke_report.json` / `phase5_overfit_report.json` / `phase5_run_report.json`.
  - **Povinný gate:** `--mode overfit` (default `16` oken, `300` kroků) skončí exitem `3`, pokud train `Curve-PQ` nepřekročí `0.90`.
  - **Smoke** vždy zahrne nejvyšší vrt (`max H`) a měří `s/okno`, peak VRAM a odhad plného běhu.
- **Testy:** `tests/test_window_query_segmenter.py` (20 numpy testů: okna, targety, crossing/X, wrap seam, snap, scoring), `tests/test_train_phase5_query_inst.py` (4 testy indexu/cache/sampleru), `tests/test_window_query_segmenter_torch.py` (5 torch testů — na Macu skip, na A6000 běží).

### 7.3 Co Zatím Chybí (otevřené, až po zeleném overfit gate)
1. `scripts/eval_phase5_dev280.py` — `b11` OOF + `[b12-dev280-nested]` párový bootstrap proti `P4B_5` (`P > 0.95`); bez tohoto nelze rozhodnout o fúzi.
2. `scripts/sub_phase5_union.py` — 4-stream Union (`Phase5 + MCF_k2 + c4b_c10 + c4b_ens`) s přetrénovaným `WindowRanker2Round` a inkrementálním zápisem po 25 vrtech.
3. Přenos Phase 5 vah do soukromého Kaggle datasetu + SHA-256 manifest (až po prvním úspěšném běhu).

### 7.4 Předletová Revize Phase 5 (bez GPU, `2026-12-10` pozdě večer)

Statická revize odhalila tři chyby, které by první GPU běh shodily nebo tiše znehodnotily. Vše opraveno **před** jakýmkoliv během na A6000:

1. **Padding na násobek 32** (`scripts/train_phase5_query_inst.py::_to_torch`): ConvNeXt stem počítá `floor(H/4)`, ale GT masky se stavěly jako `ceil(H/4)`. Při liché šířce by loss/dice einsum spadl na neshodě tvarů. Vstup se nyní zarovnává na `ceil(H/32)*32`, GT masky na `pad/4`, a `gt["orig_hw"]` nese původní rozměr okna.
2. **Škálování masek ze `stride 4`** (`decode_masks_to_curves(..., mask_stride=MASK_STRIDE)`): `select_query_masks` vrací masky v rozlišení `1/4`, ale tracing je zpracovával jako `stride 1` → souřadnice byly 4× menší. Nyní se body po tracingu násobí `mask_stride` **před** subpixel snapem na plné rozlišení `v2_c10`; prahy `max_dx`, `wide_run_px`, `min_points` se dělí stejnou konstantou, takže se chování v pixelech nemění.
3. **Ořez paddingu v decode** (`select_query_masks(..., crop_hw=(h, w))`): predikce v nulovém `x32` paddingu se zahazují, aby na okraj nedorazila fantomová křivka z metrických dat.
4. **Paměť cross-attention**: query decoder už neattenduje `stride 16` (~24k tokenů, ~9 GB/layer na plné šířce), ale `stride 32` (`mem_proj(feats[-1])`, ~6k tokenů). Masky se dál skládají z `stride 4` features, takže rozlišení zůstává.
5. **`compute_frozen_v2_maps`**: tiling přepsán na context-crop (každá řádka z jednoho forwardu, žádné dvojité výšky ani cosine blending); parametr `overlap` → `context`.

Testy: `163 passed, 10 skipped` (`~5 min` na Macu; torch části skip). Přidány: `test_decode_stride4_mask_backmaps_to_full_resolution`, `test_padded_window_keeps_model_and_gt_masks_aligned`, `test_select_query_masks_crops_padding`.

**Zbývá před během:** potvrdit na A6000, že `smoke` projde (peak VRAM, `s/okno`), a teprve pak pustit `overfit` gate na 16 nejtěžších oknech (train PQ > `0.90`).

---

## 8. `2026-12-11` — Kompletní Phase 5 Pipeline (GPU-ready, předáno na A6000)

Vše níže je hotové a otestované **bez GPU** (`185 passed, 11 skipped`); dlouhé běhy čekají na ranní autopilot.

### 8.1 Multi-scale query decoder
- `src/window_query_segmenter.py`: `DEFAULT_ATTN_STRIDES=(32,)`, `MULTISCALE_ATTN_STRIDES=(16,32)`, per-level `mem_proj` + learned `level_emb`, token concat.
- `--attn-stride 16,32` v `scripts/train_phase5_query_inst.py`; volba se ukládá do EMA/checkpointu (`attn_strides`), takže `load_phase5_model` vždy zrekonstruuje přesnou architekturu.
- `estimate_attention_tokens` dokumentuje cenu: full `1728×3500` okno ≈ `5.9k` tokenů při `32`, ≈ `23.7k + 5.9k` při `(16,32)`.

### 8.2 Whole-well inference (`src/phase5_infer.py`)
- `1600 px` okna + `±64` kontext, volitelná `2×` V-flip TTA (`fuse_predictions`), `numpy_select_masks` (crop paddingu), `decode_masks_to_curves` → `snap` na `v2_c10`.
- Nově **seam stitching**: `stitch_window_chains` + `chains_to_curves` spojí půlky jedné křivky přes hranici oken (jinak metrika počítá 2 duplicate). `pack_chains_to_slots` zachová identitu instance napříč okny.
- `clip_parts_to_band` řeže pouze na scored band (context se nikdy nedostane do submission).
- CLI `scripts/infer_phase5_full_well.py` (torch adaptery, JSONL resume, `--mock`).

### 8.3 Čtyřstreamová fúze
- `src/phase5_streams.py`: `QueryInstanceTracks + MCF_k2 + C4b_c10 + C4b_ens`; `query_p_obj`, `query_mask_iou_with_c4b`, `n_agreeing_streams` (symmetric `2 px` coverage, bez GT).
- `WindowRanker2Round` má opt-in `extra_feature_names` (frozen 26/40(+6) kontrakt beze změny; `extract_window_candidates` beze změny).
- `scripts/train_phase5_fusion_ranker.py`: b11 5-fold OOF, nested threshold tuning, dev280 párový bootstrap (`10k`, gate `P > 0.95`), pkl obsahuje i `linker` pro MCF_k2; `--mock` běží celý protokol na CPU.

### 8.4 Test-time self-training (`scripts/phase5_selftrain.py`)
- Ultra-clean okna: každá vybraná křivka `R2 >= 0.85` proti `v2_c10` **a** nízká entropie modelových masek (`<= 0.35`); pseudo-targety jen z predikcí.
- 1-epoch fine-tune `lr=2e-5`, EMA, deterministický 70/30 replay `b01..b10`; `--analog` měří recept na `fresh200` (GT pouze pro čtení skóre).

### 8.5 Parita a 1,000-well submission
- `scripts/audit_phase5_eval_sub_parity.py`: raw eval JSON vs slot-packed sub JSON, `max_abs_pq_diff == 0`, `100/100` shoda (`--mock` ověřeno).
- `scripts/kaggle_sub_phase5.py`: JSONL po každém vrtu (`fsync`), partial zip každých 25 vrtů, resume dle SHA signatury, všechny limity (`<=300` křivek, `<=5M` bodů, `<=1M` coord, `<=2M` délka, `1000` unikátních ID, `0` prázdných) přes `src/curve_pq._parse_curves`.

### 8.6 Ranní autopilot
`scripts/run_pc_autopilot.sh` (WSL2, `set -euo pipefail`) v jednom příkazu:
1. najde `DATA` (musí mít `train_curves_b12.csv`) a oba weights,
2. ověří SHA prefixy `87af2f3f` / `c4987bd4` a okamžitě abortuje,
3. zkontroluje/zkompiluje `src/libmetric_native.so`,
4. pustí torch pytest, 5-oknový smoke (včetně nejvyššího vrtu) a 16-oknový overfit gate (`>0.90`),
5. při zeleném gatu spustí full train (`--attn-stride 16,32`) + fusion ranker,
6. zapíše vše do `$OUT/SUMMARY_FOR_AGENT.txt` a commitne jen tracked změny.

**Zbývá už jen:** ráno pustit jeden příkaz na A6000 a poslat `SUMMARY_FOR_AGENT.txt`.

### 8.7 Poslední úpravy před ranním během (`2026-12-11`)
- **`libmetric`:** `run_pc_autopilot.sh` používá `sha256_of()` fallback (`sha256sum` → `shasum -a 256`), takže jde spustit i mimo WSL2.
- **Fatal cesta vždy zapíše summary:** každý hard-abort (chybí `DATA`/weights, špatná SHA, pytest, smoke, overfit gate) volá `fatal()` a ještě před `exit` zapíše `SUMMARY_FOR_AGENT.txt` s důvodem + tailem logu. Ráno tedy nikdy nezůstane prázdný výstup.
- **Dlouhé kroky jsou stavové, ne fatální:** `train`, `fusion`, `parity`, `selftrain`, `submit` mají vlastní `STATUS_*`; selhání jednoho nezahodí summary ani už hotové checkpointy.
- **Bez druhého `v2` průchodu:** `make_full_well_map_fn` (`src/phase5_streams.py`) recykluje už spočítané `p4b` uint8 mapy (`v2_c10`, `valley_u8`, `mult2_u8`) a jen je řeže na okno + škáluje `1/255`. Fusion i submission tak neplatí druhý full-well `v2` forward.
- **`curve_objs` z inference:** `infer_well` vrací `curve_objs` (průměrné `p_obj` přes okna daného chainu) místo dummy `1.0`, takže `query_p_obj` ve fúzi je skutečná modelová jistota.
- **Submission je gated:** `7d` se pustí jen když `DATA` obsahuje `sample_submission.csv`; jinak `skipped (no sample_submission.csv under DATA)`.
- **Self-training je opt-in:** `PHASE5_SELFTRAIN=1` (default `0`), protože potřebuje už natrénovaný checkpoint; `SELFTRAIN_ANALOG=1` navíc změří recept na `fresh200` (GT jen pro skóre, nikdy do tréninku).
- **Reporty v summary:** `phase5_smoke_report.json`, `phase5_overfit_report.json`, `phase5_run_report.json`, `phase5_fusion_report.json`, `phase5_parity_report.json`, `phase5_selftrain_report.json`, `phase5_selftrain_analog.json`, `phase5_sub_report.json` + taily všech logů.

### 8.8 A6000 běh 2 — loss plateau, WSL2 RAM, 49 h ETA (`2026-12-12`)

První živý běh (`3d263ad`) prošel 60/60 testy + smoke, ale overfit zamrzl na `dice 0.94-0.99` a WSL2 spadlo na `vmmemWSL 36.7 GB`. Opraveno v jednom commitu:

- **Mask loss:** fokální člen se už nesčítá přes celou mřížku bez normalizace (pruh křivky je ~0.2-0.5 % pixelů, takže 99.8 % gradientu byla background a logity šly do -inf, kde Dice nemá gradient). Foreground buňky se váží `n_neg / n_pos` (cap 1000), mask loss je fp32 a Dice je vektorizovaný (bez ~170 CPU synců na krok). Overfit/smoke jedou s `grad_accum=1` — dřív 300 kroků znamenalo jen 37 AdamW updatů. `parts` nově loguje `dice_coef` a `pos_weight`; warning, pokud má okno víc GT křivek než queries (`gt=24..34` je per okno, batch je vždy 1).
- **WSL2:** `apply_alloc_conf()` drží `expandable_segments:True` na nativním Linuxu, na WSL (`platform.release()` obsahuje `microsoft`/`wsl`) ho vynutí na `False` a odstraní i zděděnou hodnotu (`CUDA_ERROR_UNKNOWN` v `cuMemSetAccess`). Overfit drží okna jako float16 (`1.4 GB` místo `2.7 GB`) a loguje `rss`.
- **Rychlost:** `cudnn.benchmark=True` re-tunoval každou jinou šířku/výšku vrtu. Okna se teď paddí na pevné buckety (`_bucket_hw`, 576/256 -> 1728/1152/576 x ~3584). Train má uint8 `(v2 maps, rgb)` LRU cache (`--v2-cache-gb`, autopilot 40 GB, `savez_compressed`), takže warm krok neplatí TIFF decode ani tiled v2 forward. Navíc TF32 a `set_float32_matmul_precision("high")`. Smoke měří cold i warm pass: `est_full_run_hours` je nově warm (`estimate_basis: warm_cache`), `est_full_run_hours_cold` zůstává cold.
- **v2 stacking shift:** `augment_v2_channels()` jitteruje jen `[v2_c10, valley, mult2]` (scale 0.85-1.15, ±0.02 shift, 0.02 noise, 10 % channel dropout) a volá se **jen v `mode="train"`**; overfit/smoke/inference/submission ho nikdy nepoužívají (`--no-augment` vypne).
- **Autopilot:** `total_mem` -> `total_memory`, nový `PHASE5_V2_CACHE_GB` (default 40), pytest nově pouští i `tests/test_train_phase5_query_inst.py`.

### 8.9 A6000 běh 3 — overfit `mean_pq = 0.0000` (`2026-12-13`)

Overfit gate na `a9530d2` vrátil `mean_pq = 0.0000` ve všech evaluacích (`dice_coef` jen `0.008 -> 0.124`, `pw = 454..1000`). Pět nezávislých příčin, opraveno v pořadí zadání:

1. **Oracle decode check:** `oracle_decode_pq()` prožene GT masky přesně těch overfit oken stejným `decode_masks_to_curves` + `score_window_pq` jako eval, zapíše výsledek do `phase5_overfit_report.json` (`oracle_check`) a před smyčkou hard-failuje pod `--oracle-threshold` (default `0.95`). Unit test se syntetickou křivkou je v `tests/test_train_phase5_query_inst.py`.
2. **Raw `model` místo `ema`:** při `EMA_DECAY=0.9985` je EMA po 300 krocích prakticky inicializace. Overfit eval teď hodnotí raw `model` a `evaluate_windows` obnoví předchozí train/eval mód.
3. **Loss:** dynamický `pos_weight` zrušen. `window_query_loss` používá Mask2Former recept: `12544` point samples na masku, půlka stratifikovaně na GT foreground a půlka uniformně (`_stratified_point_coords`), průměr přes obě skupiny (class-balanced bez velké váhy) + Dice + objectness focal s `alpha = clamp(k/q, 0.1, 0.9)`. Zůstává náš Hungarian matcher, nezávislý sigmoid na query (žádný softmax), žádné Meta COCO váhy, backbone `convnext_base.fb_in1k` [MIT].
4. **Overfit sada a LR:** `_select_overfit_samples(stratify=True)` round-robinuje buckety `1-2 / 3-4 / >=5` křivek. Defaulty `--overfit-windows 8 --overfit-steps 1200 --overfit-eval-every 200`, lineární warmup (`--warmup-steps 100`) + **konstantní** LR, backbone param group na `lr * --backbone-lr-mult` (default `0.15`).
5. **Rozpočet:** `_select_train_pool` vybere jeden weighted pool, uloží ho do `phase5_train_pool.json`, jednou zahřeje cache a každé kolo reshuffluje tentýž pool. Odhad je `pool*cold + epochs*pool*warm` (`estimate_basis: pool_once_then_warm_cache`, `est_full_run_hours_cold` = pesimistické `pool*epochs*cold`, `train_plan.optimizer_steps`). Autopilot: `5 epoch x 2400 pool`, `grad_accum 4` -> při `11.45 s` cold / `0.831 s` warm **10.4 h** a `3000` optimizer kroků.

**Diagnostika:** každý eval loguje `pred/win`, `gt/win`, `sel/win`, `p_obj min/mean/max`, `mask_prob_max`, LR a per-window řádky jsou v reportu.

### 8.10 Single-instance dekodér + rychlejší okna (`2026-12-13`)

Navazuje na `d07d260`; nemění loss ani gate, jen dekódování a datovou cestu.

- **Dekodér:** `trace_mask_polylines(single_instance=True)` je nový default pro `decode_masks_to_curves`. Maska query = jedna instance, takže se trasuje jako jedna row-ordered polyline (`_trace_single_instance`): úzký běh po **středu** (šikmý pruh), lokální x-extrém na **vnějším konci** (spika si drží apex), široký běh (skok/wrap) jako `(entry,y) -> (far,y)` bez `None`. Řádky téhož tlustého švu se slévají a **centrují** (`mid_y`); bez toho 3px horizontála seděla na y=316 místo 320 (přesně `TAU=4`) a end-to-end inferfixture spadl na PQ `0.6777`. Se středěním je zpět `1.0`. `single_instance=False` drží legacy multi-track (crossing test).
- **Data:** `_read_rgb_crop` čte jen řádky `[y0,y1)` přes `tifffile`+`zarr` (BSD-3/MIT) s Pillow fallbackem; `_warm_window` plní jen uint8 cache (žádný 7ch vstup ani targety); train nikdy nezapisuje neomezenou float16 `.npz` cache; `V2DiskCache` při hitu obnoví mtime (LRU) a při přepisu odečte starou velikost; `build_window_index` invaliduje podle batch listu + digestu well IDs.
- **GPU:** `cudnn.benchmark=True` zůstává (měřených `0.831 s/warm`), `set_per_process_memory_fraction(0.90)` jen jako WSL headroom (peak 10.8/46 GB).
- **Testy:** CPU `214 passed, 13 skipped` (dva timing testy blikají při paralelní zátěži, samostatně projdou), torch `9 passed`, `infer_well` fixture `pq > 0.95`.

### 8.11 Vyřešení WSL2/WDDM OOM a noční Run 1 (`2026-12-13` -> `2026-12-14`)

Při startu Run 1 na RTX A6000 (`48 GB VRAM`) pod WSL2/WDDM padaly kroky na zdánlivě nesmyslné `CUDA out of memory` už kolem `11.7–13.1 GiB` alokované VRAM (přestože na kartě bylo `28–31 GiB` volné VRAM; `17179869184.00 GiB` v chybové hlášce je pouze kosmetický `NVML_VALUE_NOT_AVAILABLE` / `2^64`).

**Skutečná příčina (ověřeno živým benchmarkem):**
- Pod WSL2 + Windows WDDM (`/dev/dxg`) spotřebuje každý `1.00 GiB` `cudaMalloc` VRAM také `1.00 GiB` **Windows Virtual Commit** (`RAM + pagefile`).
- Na PC bylo `AutomaticManagedPagefile=False` a `C:\pagefile.sys` pevně zastropovaný na `16 GB`, takže celkový Windows commit byl tvrdě omezen na `31.15 + 16.0 = 47.15 GB`. Po odečtení Windows + `vmmemWSL` zbývalo pro CUDA commit jen ~`12–14 GB`.

**Co OOM definitivně vyřešilo (prostředí + kód v commitu `e52e9de`):**
1. **Windows pagefile na `E:`:** přidán `E:\pagefile.sys` (`InitialSize=48 GB`, `MaximumSize=64 GB`), čímž Windows Virtual Commit vzrostl ze `47.15 GB` na **`83.15 GB`** (rozšiřitelný do `111.15 GB`) bez zabírání místa na `C:`.
2. **WSL2 konfigurace (`C:\Users\adamp\.wslconfig`):** `memory=18GB`, `swap=8GB` (ponechává Windows hostiteli dostatek commit rezervy pro WDDM).
3. **Kódové úpravy (`e52e9de`):**
   - `scripts/train_phase5_query_inst.py`: vynechání `torch.cuda.set_per_process_memory_fraction(0.90)` na WSL2, offload zamraženého `v2_model` na CPU po zahřátí cache (s auto-reloadem při cache miss), bezpečné zachycení ojedinělého OOM na okně s počítadlem `oom_skips`, a `torch.cuda.empty_cache()` po vzácných širokých oknech `W > 3072`.
   - `src/window_query_segmenter.py`: široká okna (`W > 2560`) v `compute_frozen_v2_maps` se dlaždicují po X i Y s OOM fallbackem.
   - Ověřeno na A6000 až po nejširší okno v celém datasetu `(1728, 7040)` (`W=7030`, `peak_alloc=34.61 GB`, `0` OOM).

**Výsledek nočního Run 1 (`8aabf15` + `e52e9de`, `pool=8000 × 4 epochy`, `grad_accum=4`, `8000` AdamW kroků):**
- **Gates:** `oracle_decode_pq = 0.9894 (> 0.95)`, `overfit gate = 0.9171 (> 0.90)`.
- **Trénink (`7/8`):** doběhl na **100 % za `205.94 min` (`3 h 26 min`)** s **`oom_skips_total = 0`**:
  - Epoch 1: `mean_loss = 3.5532` (`56.49 min`), Epoch 2: `2.8767` (`49.62 min`), Epoch 3: `2.6800` (`49.18 min`), Epoch 4: `2.5817` (`49.36 min`).
  - Finální EMA váhy: `~/rogii_runs/p5_run1/phase5/train/phase5_query_inst_ema.pt`.
- **Další postup (viz `DECISION_RULES.md`):**
  1. Nejprve standalone eval (`scripts/eval_phase5_standalone.py`) na pevné sadě **80 `b11` oken** (`configs/b11_standalone_eval_windows.json`, 20 vyčleněných vrtů mimo ranker) pro `epoch_1.pt` a `phase5_query_inst_ema.pt`.
  2. Cache (`b11_cache`, `v2_train_cache`, `dev280_cache`, `tmp_prob`) přesunuty na `E:` (`/mnt/e/rogii_cache/p5_run1`) mimo `C:`. Fúze (`7b/8`) má atomický resume (`.tmp` + `os.replace`), ukládá `git_commit` + SHA-256 vah do každého `.pkl` a podporuje kontrolu determinismu (`--verify-determinism-n 3`).
  3. Autopilot nikdy nepíše `DONE`, pokud libovolný krok skončil chybou; bezpečné vypnutí PC zajišťuje `scripts/wait_and_shutdown.sh` (`while pgrep ...; do sleep 60; done; shutdown`).

### 8.12 Standalone `b11` diagnostika, `Test 0` (1-bit/palette propad) a Bake-Off plán (`2026-12-14`)

#### A. Standalone `b11` eval (`80` pevných oken, `configs/b11_standalone_eval_windows.json`, report `~/rogii_runs/p5_run1/phase5/standalone_b11_eval.json`)
- **Progrese epoch (`obj=0.50, mask=0.45`):**
  - `epoch_1 (ema, 2k)`: `mean_pq = 0.4742`, `spur/w = 1.188`, `pq0 = 18/80`
  - `epoch_2 (ema, 4k)`: `mean_pq = 0.5392`, `spur/w = 1.512`, `pq0 = 15/80`
  - `epoch_3 (ema, 6k)`: `mean_pq = 0.5971`, `spur/w = 1.375`, `pq0 = 12/80`
  - `epoch_4 (ema, 8k)` / `phase5_query_inst_ema.pt`: **`mean_pq = 0.6171`**, `med = 0.6667`, `spur/w = 1.275`, `miss/w = 1.312`, `pq0 = 10/80` → verdikt `DECISION_RULES.md`: **`CONSIDER_STOP`** (`< 0.65`).
  - `epoch_4 (raw model, 8k)`: **`mean_pq = 0.6302`** (`+0.0131` nad EMA, `pq0 = 9/80`).
- **Rozpad finální EMA podle hustoty oken:** `gt 1–2 (n=48) = 0.5789`, `gt 3–5 (n=13) = 0.7663`, `gt >=6 (n=19) = 0.6124` (`spur/w = 2.79`, `miss/w = 3.53`).
- **Kalibrace `obj_thr` (focal `gamma=2` stlačil `p_obj_max` na `0.86`):** `obj=0.50 -> 0.6170`, `obj=0.45 -> 0.6366`, **`obj=0.35, mask=0.55 -> 0.6640`** (`spur/w = 1.812`).
- **Forenzní příčiny selhání Run 1 (z `10/80` nulových oken; `oracle_decode_pq = 0.967–1.000` na 9/10):**
  1. **Query collapse:** 2 nemaskované vrstvy + statické `nn.Embedding(36)` → stále tytéž `q10, q15, q29, q33, q34` na každém okně.
  2. **Chybějící `in_zone_prob` na vstupu:** na `eb1f7b73` `sel=3..4`, ale do `zone` spadla jen `1` křivka (`PQ=0.0`).
  3. **Focal `gamma=2` kalibrace `p_obj`** + jen `4.1 %` dat (`8k` ze `194k` oken, `3.4 h`).

#### B. `Test 0` — Změřený propad na 1-bit (`mode='1'`) a palette (`mode='P'`) TIFFech (`b12-dev280`, `72` vrtů / `144` oken)
- **Doménový posun `train/b12` vs `test`:** `b01 = 12.8 %`, `b11 = 10.8 %`, `b12-dev280 = 12.9 %` (`18`× `'1'`, `18`× `'P'`, `222`× `'RGB'`, `22`× `'RGBA'`), zatímco **`test_images` má `37.6 %` non-RGB (`1-bit`/`palette`) — `3×` více!**
- **Přesná tabulka `Test 0` (`N = 36` oken na každý mód, `93.5 s` na A6000; `c4b` v testu neměl správný klíč řetězce, takže sledujeme `v2` a `Phase 5`):**

| TIFF Mode | `v2_mean` | `v2 rec@0.45` | `v2 rec@0.60` | `P5@0.50` | `P5@0.35` |
|---|---:|---:|---:|---:|---:|
| `RGBA` | `0.8746` | `98.85 %` | `97.88 %` | `0.7523` | `0.7922` |
| `RGB` | `0.8373` | `96.75 %` | `93.87 %` | `0.6650` | `0.7370` |
| **`P` (palette)** | **`0.7616`** | **`88.73 %`** | **`85.71 %`** | **`0.5339`** | **`0.5303`** (`-0.207` vs RGB!) |
| **`1` (1-bit)** | **`0.7042`** | **`90.52 %`** | **`86.13 %`** | `0.6553` | **`0.6139`** (`-0.123` vs RGB!) |

- **Závěr `Test 0`:** Samotný zamražený **`v2`** padá na `mode='P'` a `mode='1'` o **`-8 %` až `-13 %`** v recallu/pravděpodobnosti a downstream `Phase 5` o **`-0.12` až `-0.21` PQ** (přičemž na čistém `RGB/RGBA` už i nedotrénovaný Run 1@0.35 dává `0.737 / 0.792`!).

#### C. 3 kritické pasti ošetřené PŘED 1h bake-offem + licenční pravidlo
1. **Past 1 (1-bit/palette shortcut na `v2`):** Nikdy nekombinovat syntetickou 1-bit/palette augmentaci RGB s čistým cached `v2_c10` bez degradace! **Řešení:**
   - **(a) Krok 0 (1–2 h na A6000):** dotrénovat samotný `v2` (`convnext_tiny_v2`) na `b01..b10` se **40 % 1-bit + palette-quantization + grayscale augmentací** a **oversamplingem reálných `mode='1'/'P'` vrtů** → okamžitě zlepší VŠECHNY downstream modely (`P4B_5`, `ARM_2`, `#1`, `#2`, `#3`) i `37.6 %` testu!
   - **(b) V tréninku `#1`/`#2`/`#3`:** `25–30 %` `v2`-channel dropout + šum při syntetické 1-bit/palette augmentaci (model se nesmí slepě spoléhat na `v2`).
2. **Past 2 (Horizontální wrap-around skoky):** `Vertical BiGRU` nese identitu svisle přes `1600 px` v `O(H)`, ale nevidí skoky `dx` až `3 200 px`. **Řešení:** přidat **Axial BiGRU** (Vertical BiGRU + lehký Horizontal BiGRU / 1 vrstvu row-wise cross-attention na `stride=16/32`, `< 2 ms`).
3. **Past 3 (Sdílené kmeny v `#2` vs `#1`):** `16-D` pixelový embedding (`#2`) drží jen 1 vektor/pixel (bez Twin Classifieru neumí `44 %` `shared_stem_stolen`); naproti tomu `#1` (**Prompted „Click-to-Trace“**) přirozeně duplikuje `k=2..5+` sdílené kmeny → `#1` a `#2` jsou ideální komplementární pár pro bake-off i ensemble.
4. **Licenční pojistka (`Rule B.5.a / C.6.b/c`):** Z veřejných repozitářů (`Aeterna`, `Aayush`, `Gloria`, `LineFormer`, `pyLogDigitizer`) přebírat **výhradně principy a vlastní čistou implementaci**, nikdy nekopírovat cizí kód bez ověřené `MIT / Apache-2.0 / BSD-3-Clause` licence.

#### D. Připravený plán 1h Bake-Offu + 3-GPU paralelizace (před pátečním freezem `18. 12. 20:00 CET`)
- **Potvrzená slepá ulička (vyřazeno):** globální MCF / signed multicut / GNN / pointer linking nad existujícími fragmenty (`Aeterna docs/dead-ends.md`).
- **A6000 (`48 GB`, hlavní trať):**
  - **Krok 0 (~1–2 h):** 1-bit/palette fine-tune `v2` (`convnext_tiny_v2`) + okamžité přeměření `Test 0` na `mode='1'/'P'/'RGB'`.
  - **1h Bake-Off na stejných 80 `b11` oknech (+ `mode='1'/'P'` `dev280`):**
    1. **`#1` Prompted „Click-to-Trace“** (`convnext_base.fb_in1k` [MIT] + Axial BiGRU FPN + `in_zone_prob` + 1-bit/palette aug + `v2` dropout).
    2. **`#2` Dense Embedding + DeepFlux** (`convnext_base.fb_in1k` [MIT] + Axial BiGRU + `16-D` Neighbor-Weighted Push/Pull + DeepFlux centerline offset + `in_zone` + `ABSORB=0` bridge-aware dekodér).
    3. **`#3` (volitelně)** Two-Stage Content-Seeded 6-Layer Masked-Attention upgrade `Phase 5` pro přeplněná okna (`Crowding Router`).
  - Vítěz bake-offu (příp. ensemble `#1 + #2` do `WindowRanker2Round`) dostane plný trénink na A6000.
- **Kaggle `2×T4` (`30 h` volné, vlastní RAM/CPU):** paralelně bezpečná kotva **`Phase 4b+` (`ARM_2`) + Coincident Twin Classifier + Expected-PQ selection**, a v závěru 50 % `1000`-well test inference.
- **RTX A4000 (`16 GB`, TCC/WDDM):** lehká pomocná `b11` evaluace / cache / shard test inference (hlídat 32 GB fyzickou RAM v PC).

### 8.13 Noční autonomní běh: Krok 0 (`wise50`) + Bake-Off `#1 vs #2` + Škálování `DenseFlux + 16D` (`2026-12-14 -> 2026-12-15`)
- **Detailní report:** `MORNING_REPORT_20261215.md`.
- **Krok 0 (`v2` 1-bit/palette FT + WiSE-FT 50/50):** vybrán `/mnt/e/rogii_cache/v2_bilevel_ft/convnext_tiny_v2_wise_ft_50.pt` (`sha256: 31a407c9f0d5...`) — `Test 0` 4-mode mean `ReebPQ = 0.7760` (`+0.0054` nad `frozen_v2`), `1-bit rec@45 +1.54 % / rec@60 +2.13 %`, `P ReebPQ +0.0231`, `RGBA/RGB` recall regrese `<= -0.20 %`.
- **Bake-Off `#1 vs #2` (`2 400` pool, 40 min na A6000, `b11_eval80`):**
  - `#1 Click-to-Trace`: `oracle 0.9867`, `overfit 0.9157`, `b11 0.6012` (`0.6180` tuned, `15` výher).
  - **`#2 DenseFlux + 16D` (VÍTĚZ):** `oracle 0.9200` (7/8 bezkolizních `0.998`), `overfit 0.8726` (7/8 `0.9630`), **`b11 0.6961` (`0.7000` tuned, `57` výher, `+0.0948` nad `#1`, `1-bit 0.6950`, `15.7 GB` VRAM, `0.51 s/win`)**; Oracle synergie `#1+#2 = 0.7179`.
- **Noční škálování `#2 DenseFlux + 16D` (`9 000` stratifikovaných oken na `E:`, `23 509` průchodů / `5 877` kroků, `0 OOM`, konec `05:20`):**
  - Checkpoint: `/mnt/e/rogii_cache/overnight_winner/denseflux_final.pt` (`sha256: fbe9e06dc8ea...`).
  - **`b11_eval80` standalone (BEZ rankeru / TTA):** `0.7282` (`raw`, `med=0.8075`, `RGBA=0.9985`, `gt 1-2=0.7939`, `gt 3-5=0.7844`) / **`0.7311`** při `hi=0.55, lo=0.32` (`spur=1.57`, `miss=1.09`) — **splňuje `DECISION_RULES.md >= 0.73` GOLD práh!**
  - **`b12-dev280` 4-mode `Test 0` (`n=142`, standalone BEZ rankeru):** **`mean_pq = 0.7629` (`raw`) / `0.7610` (`ema`), `median_pq = 0.9306`, `miss/w = 0.59`, `spur/w = 2.04`**, módy `RGBA=0.8394`, `RGB=0.7867`, `P=0.6584` (`+0.1281` vs P5 Run 1), **`1-bit=0.7822` (`+0.1683` vs P5 Run 1)**.
- **Disky & vypnutí:** `E: 66 GB` volno, `C: 24 GB` volno, `0` běžících Python procesů, `ROGII_SoftShutdown_0600` + `ROGII_HardShutdown_0615` `Ready`.

### 8.14 C1 Anchor + 3-hodinová rozhodovací brána (`TEST 0` & `TEST A`, `2026-12-16 -> 2026-12-17 07:30 CET`)
- **Offline Kaggle balíček (`S4_Fusion_DF_C4b`):** připraven v `/mnt/e/rogii_cache/kaggle_staging_v1/` včetně čistého `git archive` [rogii_code.zip](file:///E:/rogii_cache/kaggle_staging_v1/rogii_code.zip) (`sha256: cb83afcb9ac55f6e...`).
- **C1 Anchor (`/mnt/e/rogii_cache/df_fusion_v2/c1_fusion_report.json`):**
  - `b11_dfv2_cache/` (`160/160`), `dev280_dfv2_cache/` (`280/280`), `b11_union_recs/` (`160/160`), `c1_fusion_models.pkl`, `c1_dev280_preds_cache.pkl` uloženy na `E:`.
  - **`C1_A1_S4_UpgradedRanker`:** `b11_OOF = 0.8268`, **`[b12-dev280-nested] = 0.8069`** (`seen80 = 0.8015`, `fresh200 = 0.8090`, `testShift50 = 0.8077`, `gt12 = 0.8965`, `gt35 = 0.8380`, `gt6p = 0.6978`, `spur = 0.45`, `miss = 1.22`, módy `RGBA = 0.9168`, `RGB = 0.7960`, `P = 0.7804`, `1-bit = 0.8327`; párový bootstrap vs `S4 0.8024`: **`+0.0045`**, `CI95 [+0.0015, +0.0075]`, **`P = 0.9991`**).
  - **`C1_A2_DF2_P4_C4b`:** **`b11_OOF = 0.8297`**, `dev280 = 0.8062` (`gt6p miss = 2.42`, `spur = 1.50`, `vs S4: +0.0038`, `P = 0.9742`).
  - **`C1_A3_DF1_DF2_C4b_wise50`:** `b11_OOF = 0.8267`, `dev280 = 0.8053` (`gt6p miss = 2.43`, `spur = 2.11`, `vs S4: +0.0029`, `P = 0.8610`).
  - **`C1_A4_ModeRouted`:** `b11_OOF = 0.8252` (`-0.0015 < +0.003` -> **STRICTLY REJECTED**).
- **TEST 0 (`/mnt/e/rogii_cache/test0_gate/test0_report.json`, `568 s` CPU, oficiální `metric.py` nad `4 235` `dev280 gt >= 6` okny):**
  - `1D_stride1_keepgaps`: **`well_PQ = 0.9997`**, **`gt6p = 1.0000`**.
  - **`1D_stride2_keepgaps`**: **`well_PQ = 0.9951`**, **`gt6p = 0.9991`** *(proti `0.9583` bez gaps → `row_present` je zásadní)*.
  - **`W1024_ov64` vertikální pásy** (`896` wide `gt >= 6` oken): Wide Oracle = **`0.9998`**, **`W ≈ 1700` (`818` oken) Oracle = `0.9999`** (`0.55 %` kříží hranici, `0.0 %` ztracených).
- **TEST A — `Seed2Curve K=1` (`/mnt/e/rogii_cache/test_a_seed2curve/test_a_report.json`, `convnext_small.fb_in1k` [MIT, in1k-only]):**
  - Sanity gate (`16` přeplněných oken): **PASS** (`tau4px_F1 = 0.9998`, `pix0_F1 = 0.9304`).
  - `80min` trénink (`b01..b10`, `W1024_ov64`, `K=4`, 35 % `1-bit/P` aug, `±2 px` jitter): **`2 925` kroků**, `11 700` oken, `35 461` seedů, `0.41 s/win`, peak VRAM `7.80 GB`, `0` OOM → [seed2curve_final.pt](file:///E:/rogii_cache/test_a_seed2curve/seed2curve_final.pt).
  - Evaluace na `200` stratifikovaných `b12-dev280 gt >= 6` oknech:
    - `C1_only` Oracle = `0.7974`
    - **`Seed2Curve` sám (C1 seedy):** RAW `0.8390` (`1D = 0.8325`, `2D = 0.7462`) / EMA `0.8380`
    - **`UNION(C1 ∪ Seed2Curve)` Oracle:** **RAW `0.9038` (`+0.1065` nad C1!)** / **EMA `0.9030` (`+0.1056`)** — **GO BRÁNA A (`>= 0.83`) MASIVNĚ SPLNĚNA!**
- **TEST B (`Visual CNN Verifier` — připravený, ještě nespouštěný před vypnutím PC):**
  - Kód `scripts/run_test_b_cnn_verifier.py` (`resnet34d.ra2_in1k` [Apache-2.0, in1k-only], aktualizovaný na přímé porovnání s `best_c1_stage = C1_A1 = 0.8069` i `C1_A3 = 0.8053` a `dup_nms_thr = 0.85` check) je otestovaný a připravený ke spuštění ihned po příštím zapnutí PC (~65 min).
- **WSL2 WDDM GPU pravidlo (kritické pro další běhy):** Před `import torch` vždy `os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)` + `torch.cuda.set_per_process_memory_fraction(0.55..0.65, 0)` (nulové crashování / 0 OOM na A6000).
- **Co udělat ihned po zapnutí PC:**
  1. Spustit **TEST B (`~65 min`):** `.venv/bin/python -u scripts/run_test_b_cnn_verifier.py --epochs 3 --batch-size 64 --num-workers 2 --max-train-min 80`.
  2. Podle TEST B odpálit **20–30h plné škálování `Seed2Curve`** (už za 80 min vyneslo Oracle `gt >= 6` z `0.7974` na **`0.9038`**!) + integraci do rankeru (+ CNN Verifier při PASS `>= +0.008`) před sobotním freeze `19. 12. 20:00 CET` (`holdout135` zůstává 100 % zamčený).
