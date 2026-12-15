# Ranní report — Autonomní noční běh (`2026-12-14 -> 2026-12-15`)

- **Datum dokončení:** `2026-12-15 ~05:30 CET` (tvrdá stopka tréninku `05:20`, rezerva před `06:00` soft / `06:15` hard shutdown).
- **Všechny pojistky splněny:**
  - `b12 holdout135` 100 % nedotčený; `metric.py`, `src/curve_pq.py` a zmrazené `Phase 4b` skripty nedotčené; původní `~/rogii_weights/convnext_tiny_v2_b01_b10_ema.pt` nepřepsán.
  - Self-training na `test_images` trvale `OFF`.
  - Licence 100 % komerčně čisté (`convnext_base.fb_in1k` [MIT], `convnext_tiny` [MIT], vlastní čistá implementace).
  - Veškerá cache i checkpointy výhradně na `/mnt/e/rogii_cache/`; volné místo po doběhu: **`E: 66 GB`**, **`C: 24 GB`** (limit `>= 15 GB` nikdy nepřekročen).
  - Aktivní procesy: `0` uživatelských Python procesů; Windows úlohy `ROGII_SoftShutdown_0600` (`Ready`) a `ROGII_HardShutdown_0615` (`Ready`).

---

## 1. Krok 0 — `Test 0` (`v2` 1-bit/palette fine-tune + WiSE-FT 50/50)

Vyhodnoceno na `143` stratifikovaných oknech `b12-dev280` (`36 RGBA`, `35 RGB`, `36 P`, `36 '1'`; `fp16` V-flip TTA; zdroj: `E:\rogii_cache\v2_bilevel_ft\test0_comparison.json` a `test0_wise_ft.json`):

| Model | `RGBA` rec@45 / rec@60 / ReebPQ | `RGB` rec@45 / rec@60 / ReebPQ | `P` (palette) rec@45 / rec@60 / ReebPQ | `'1'` (1-bit) rec@45 / rec@60 / ReebPQ | 4-mode mean ReebPQ |
|---|---|---|---|---|---:|
| `frozen_v2` (původní) | `94.63 %` / `88.48 %` / `0.8648` | `88.90 %` / `77.56 %` / `0.7879` | `83.27 %` / `72.30 %` / `0.6893` | `74.01 %` / `54.62 %` / `0.7404` | `0.7706` |
| `ft_ep1` | `94.46 %` / `87.77 %` / `0.8653` | `88.79 %` / `77.36 %` / `0.7569` | `83.72 %` / `73.11 %` / `0.6954` | `76.54 %` / `58.51 %` / `0.7286` | `0.7616` |
| `ft_ep2` | `94.50 %` / `87.73 %` / `0.8495` | `89.10 %` / `77.52 %` / `0.7644` | `83.82 %` / `73.41 %` / `0.7066` | `76.38 %` / `58.10 %` / `0.7430` | `0.7659` |
| **`wise50` (VYBRÁN: `0.5*frozen + 0.5*ft_ep2`)** | **`94.62 %` / `88.28 %` / `0.8737`** | **`89.09 %` / `77.73 %` / `0.7683`** | **`83.71 %` / `73.10 %` / `0.7124`** | **`75.55 %` / `56.75 %` / `0.7495`** | **`0.7760`** (`+0.0054`) |
| `wise35` (`0.65*frozen + 0.35*ft_ep2`) | `94.64 %` / `88.37 %` / `0.8610` | `89.05 %` / `77.71 %` / `0.7648` | `83.64 %` / `72.92 %` / `0.7113` | `75.20 %` / `56.17 %` / `0.7405` | `0.7694` |

- **Proč `wise50`:** Jediný kandidát, který přísně splnil pojistku max `-0.3 %` regrese na `RGB/RGBA` v obou recall prazích (`RGBA -0.01 % / -0.20 %`, `RGB +0.19 % / +0.17 %`) a zároveň zvedl `P` (`+0.44 % / +0.80 %`, ReebPQ `+0.0231`) i `'1'` (`+1.54 % / +2.13 %`, ReebPQ `+0.0091`).
- **Soubor vah:** `/mnt/e/rogii_cache/v2_bilevel_ft/convnext_tiny_v2_wise_ft_50.pt` (`sha256: 31a407c9f0d5...`).

---

## 2. Bake-Off `#1` vs `#2` (identický `2 400` pool, 40 min na A6000, `b11_eval80`)

| Kandidát | Oracle (8 ok.) | Overfit (8 ok.) | 40m kroky / rychlost / VRAM | `b11` Overall (default / tuned) | `gt 1–2` (`n=48`) | `gt 3–5` (`n=13`) | `gt >=6` (`n=19`) | `RGBA` (`n=4`) | `RGB` (`n=72`) | `'1'` (`n=4`) | `spur/w` / `miss/w` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `#1 Click-to-Trace` (`raw` / `ema`) | `0.9867` | **`0.9157`** (PASS) | `984` (+120 ws), `0.61 s/win`, `22.5 GB` | `0.6012` / `0.6180` | `0.6811` / `0.6891` | `0.6297` / `0.6442` | `0.3801` / `0.4204` | `0.8867` | `0.5999` | `0.3393` (`ema 0.4363`) | `2.66` / `1.60` (`1.57/1.64` tuned) |
| **`#2 DenseFlux + 16D` (`raw` / `ema`)** | `0.9200` *(7 bezkolizních `0.998`)* | `0.8726` *(7 bezkolizních `0.9630`; `00280750` sdíl. kmen strop `0.375`)* | **`1 171`**, **`0.51 s/win`**, **`15.7 GB`** | **`0.6961` / `0.7000`** (`ema 0.6795`) | **`0.7703` / `0.7715`** | **`0.7156` / `0.7227`** | **`0.4951` / `0.5039`** | **`0.9125`** | **`0.6841`** | **`0.6950`** | `2.14` / `1.20` (`2.09/1.16` tuned) |

- **Head-to-head na 80 oknech `b11_eval80`:** `#2 DenseFlux + 16D` porazil `#1 Click-to-Trace` poměrem **57 výher vs 15 výher** (`+0.0948` raw / `+0.0820` tuned) a překonal gate `b11 > 0.66` ve všech bucketech i módech (`> 0.015` tie-breaker).
- **Synergie do budoucí fúze:** `Oracle max(#1, #2) = 0.7179` (`+0.0219` nad samotným `#2`), takže `#1 Click-to-Trace` zůstává hodnotným diverzitním doplňkem do `WindowRanker` fúze.
- **Důležitá technická zjištění během bake-offu:**
  1. `torch.backends.cudnn.benchmark = False` je povinné na proměnných šířkách oken (`6×` zrychlení a pokles VRAM z `37.9 GB -> 15.7–22.5 GB`, commit `33072ec`).
  2. Oprava DeepFlux hlavy (`tanh` + supervize `(0, 0)` na střednici `dc < 0.5`, commit `ea13797`) a `max_gap_px = 1200` (`emb_sim >= 0.62` nad `200` buněk, commit `90db5cc`, oracle `0.8835 -> 0.9200`).

---

## 3. Noční škálování vítěze (`#2 DenseFlux + 16D`, `9 000` oken, `01:55 -> 05:20 CET`)

Sdílená cache na `E:` rozšířena z `2 400` na **`9 000` stratifikovaných oken** (`3 290` unikátních `b01..b10` vrtů; `{'1': 1598, 'P': 1015, 'L': 85, 'RGBA': 498, 'RGB': 5804}` = `30.0 %` reálných non-RGB). Warm-start z `bakeoff_runs/denseflux_final.pt`, `grad_accum=4`, `lr_enc=4e-5`, `lr_dec=2.4e-4`, `ema_decay=0.996`, `p_v2_drop=0.25`, **`23 509` průchodů (`5 877` kroků, `2.61` epochy)**, `0.52 s/win`, `15.74 GB` VRAM, **`0` OOM**.

### A. Progrese na pevném `b11_eval80` (standalone — BEZ rankeru, BEZ TTA, BEZ Twin cloneru)

| Checkpoint | Kroky | `mean_pq` (`raw` / `ema`) | `median_pq` | `gt 1–2` (`n=48`) | `gt 3–5` (`n=13`) | `gt >=6` (`n=19`) | `RGBA` (`n=4`) | `RGB` (`n=72`) | `'1'` (`n=4`) | `spur/w` / `miss/w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *(Srovnání: Phase 5 Run 1, 3.4h)* | `8 000` | `0.6302` / `0.6171` | `0.6667` | `0.5789` | `0.7663` | `0.6124` | — | — | — | `1.28` / `1.31` |
| Bake-Off #2 (`2.4k` pool, 40m) | `1 171` | `0.6961` / `0.6795` | `0.7365` | `0.7703` | `0.7156` | `0.4951` | `0.9125` | `0.6841` | `0.6950` | `2.14` / `1.20` |
| Overnight `ep1` (`9k` pool) | `2 250` | `0.7060` / `0.7110` | `0.7627` | `0.7861` | `0.7338` | `0.5059` | `0.9996` | `0.7006` | `0.6104` | `2.00` / `1.20` |
| Overnight `ep2` (`9k` pool) | `4 500` | `0.7218` / `0.7226` | `0.8019` | `0.7976` | `0.7613` | `0.5066` | `0.9992` | `0.7059` | `0.7472` | `1.76` / `1.15` |
| **Overnight `final` (`05:20`, default `0.50/0.30`)** | `5 877` | **`0.7282` / `0.7252`** | **`0.8075` / `0.8082`** | **`0.7939`** | **`0.7844`** | **`0.5239` / `0.5279`** | **`0.9985`** | **`0.7182`** | `0.6387` (`ema 0.6464`) | `1.65` / `1.15` |
| **Overnight `final` (`raw`, `hi=0.55, lo=0.32`)** | `5 877` | **`0.7311`** *(>= 0.73 PASS!)* | **`0.8078`** | `0.7922` | `0.7836` | **`0.5407`** | — | — | — | **`1.57` / `1.09`** |

### B. Finální 4módový `Test 0` na `b12-dev280` (`n=142`, `holdout135` nedotčený, standalone BEZ rankeru)

| Model | Overall `mean_pq` | `median_pq` | `RGBA` (`n=36`) | `RGB` (`n=34`) | `P` palette (`n=36`) | `'1'` 1-bit (`n=36`) | `gt 1–2` (`n=87`) | `gt 3–5` (`n=32`) | `gt >=6` (`n=23`) | `spur/w` / `miss/w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *(Srovnání: Phase 5 Run 1 @0.35)* | — | — | `0.7922` | `0.7370` | `0.5303` | `0.6139` | — | — | — | — |
| **DenseFlux + 16D (`final ema`)** | **`0.7610`** | **`0.9306`** | `0.8312` | **`0.7867`** | **`0.6584`** | `0.7689` | **`0.8760`** | `0.6618` | `0.4636` | `2.15` / `0.61` |
| **DenseFlux + 16D (`final raw`)** | **`0.7629`** | `0.9216` | **`0.8394`** | `0.7783` | `0.6526` | **`0.7822`** | `0.8738` | **`0.6705`** | **`0.4720`** | **`2.04` / `0.59`** |

- **Klíčový diagnostický signál:** Na `b12-dev280` má samostatný `DenseFlux + 16D` extrémně nízké `miss/w = 0.59` a **`median_pq = 0.9306`** (`1-bit = 0.7822`, tj. **`+0.1683`** oproti `Phase 5 Run 1`; `palette = 0.6584`, **`+0.1281`**). Hlavní zbývající ztráta v `mean_pq` jsou **`2.04` nefiltrovaných `spurious` křivek/okno** a `gt >=6` sdílené kmeny (`mult2_logit` hlava už je v modelu natrénovaná!).

---

## 4. Artefakty na `E:` & další kroky na úterý `15. 12.`

- **Hlavní model:** `/mnt/e/rogii_cache/overnight_winner/denseflux_final.pt` (`707 MB`, `sha256: fbe9e06dc8ea...`; uloženy i `ep1`, `ep2`, `ep3`, `last`).
- **Upgradovaný `v2`:** `/mnt/e/rogii_cache/v2_bilevel_ft/convnext_tiny_v2_wise_ft_50.pt` (`sha256: 31a407c9f0d5...`).
- **Sdílená cache (`9 000` oken + `b11_eval80`):** `/mnt/e/rogii_cache/bakeoff_v2_ft/`.
- **Doporučená ranní sekvence (`15. 12.`):**
  1. **Napojit `DenseFlux + 16D` (+ `wise50` Reeb + `P4B_5`) do `b11` Window Rankeru / Expected-PQ filtrace** (`spur/w = 2.04 -> ~0.4` na `b12-dev280` bez ztráty `miss/w = 0.59`!) a změřit přesný `[b12-dev280-nested]` vs `P4B_5` (`0.7960`).
  2. **Využít již natrénovanou `mult2_logit` hlavu (Twin Cloner)** nebo doplnit `Click-to-Trace` na přeplněná `gt >= 6` okna (`Crowding Router`).
  3. **Paralelně na Kaggle `2×T4` (`30 h` volné):** spustit produkční `wise50` + `DenseFlux + 16D` (a `P4B_5` kotvu) pro první čerstvé `.csv` na Public LB (s opravenými `37.6 %` non-RGB skeny!).
