# Know-How ze Solar Filament Segmentation Challenge 2026 (Závazná pravidla procesu)

Tento dokument definuje validační, inženýrská a procesní pravidla přenesená ze Solar Filament Challenge (18. místo Private LB). Konkrétní modely a prahy ze Solar se nepřenášejí automaticky; **proces, značení čísel a ochrana proti leakům a overfitu platí beze zbytku**.

## 1. Značení čísel a validační hygiena
- Každé číslo v reportu, tabulce i `EXPERIMENTS.md` **musí** nést:
  1. přesný tag typu vyhodnocení:
     - `[b12-oracle]` — diagnostika na GT maskách / GT anotacích (žádný natrénovaný model; pouze horní mez extrakce),
     - `[in-sample]` — vyhodnocení na datech, na kterých se trénoval model nebo ladily prahy,
     - `[nested]` / `[b12-oof]` — model i všechny prahy/post-processing vybrané výhradně mimo `b12` (např. na CV foldech z `b01..b11`), aplikované jednou bez úprav na held-out `b12`,
  2. přesný zdrojový soubor (např. `train_curves_b12.csv`),
  3. přesný klíč metriky (`curve_pq`).
- **Párový bootstrap po vrtech (`10 000×`, fixní seed):**
  - Na 30–490 vrtech má průměr nenulovou chybu `SE`. Každé porovnání variant A vs. B počítat přes `src/bootstrap.py` po vrtech (`paired_bootstrap`).
  - Změnu přijmout jen při `[nested]` zisku `>= +0.002` **a** `P(delta > 0) > 0.95` (s vědomím, že opakovaný výběr z 20+ variant na stejném splitu zvyšuje optimismus).
- **Nikdy nehill-climbovat na Public LB** (30 % = 300 vrtů).

## 2. Metrika a formát submise
- Oficiální `metric.py` po stažení **nikdy neupravovat**; paritu lokálního kódu ověřit přes `crosscheck.py`.
- Hlídání citlivosti na tloušťku a hranice (v Solar ±1 px eroze/dilatace udělala `-0.04 PQ`; v ROGII `w=5` vs `w=1` udělalo v baseline `-0.0860` `[b12-oracle]`).
- Hlídání FP32 vs. BF16/FP16 při finální regeneraci submise z uložených vah.
- Kontrola finálního `submission.csv.zip`: počet řádků (1 000 vrtů), žádné vynechané ID (selhání -> `[]`), limity `<= 300` křivek/vrt a `<= 5 000 000` bodů/vrt, SHA-256 výstupu.

## 3. Harmonogram a Freeze (Deadline: 21. 12. 2026 00:00 CET — noc ze soboty 20. 12. na neděli 21. 12.)
- **Dny 1–2:** Ověření `tracker_v2` na reálných `train_masks_b12` (`[b12-oracle]`, s bootstrapem) + ověření, zda lze `zone` / tracky v testu spolehlivě poznat ze samotného obrazu.
- **Dny 2–6:** Páteřní model **Cesta A** na `b01..b11` (předtrénovaný enkodér s komerčně čistou licencí Apache-2.0/MIT/BSD, 1–2px střednice + orientace + junction, loss maskovaný zónou), validace `b12`, první submise a kontrola souladu OOF vs. Public LB.
- **Den ~8 (cca 3. 12. — Brána):** Public LB `>= 0.65–0.70` a jasný směr z error analýzy -> pokračovat s učeným linkerem, wrap-around pravidlem a filtrem `spurious` křivek podle skóre křivky.
- **Dny 9–18:** Linker, wrap-around, prahování skóre křivek proti neanotovaným čarám uvnitř `zone` (`spurious` vs `recall` křivka), případně ořez tracků (Cesta B), jen pokud je `zone` z obrazu prokazatelně detekovatelná. Žádný obří 30-modelový ensemble (zisk hledat v reprezentaci chyb, ne v počtu modelů).
- **Od 18. 12. 20:00 CET — FREEZE:** Žádné nové experimenty. Pouze čistá reprodukce z uložených vah a raw dat z čistého `git clone`, `requirements.txt`, fixní seedy, SHA-256 kontrola a dokumentace metodologie pro kontrolu vítězů (Pravidlo B.7; v této soutěži se vybírají až **2 finální submise** a max 5 submisí/den).
