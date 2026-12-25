# Wellbore Curve Recognition — Hybrid Prompted Tracing & Sequential Expected-PQ Selection

End-to-end computer vision and structured-prediction system for vectorizing continuous well-log curves from historical raster scans ([Kaggle: ROGII Wellbore Curves Recognition](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing)). Input scans reach `5,100 x 207,957` pixels (`>1 Gpx` per well), contain dense background grids, handwritten annotations, wrap-around scale jumps, shared-stem twin curves, and `37.6%` non-RGB (`1-bit` bilevel and `8-bit` palette) TIFF images. Predictions are evaluated via **Curve-PQ**: 1,600-row windowed Hungarian matching of polylines at `4.0 px` Euclidean tolerance (`F1 >= 0.50`, `min_len = 50 px`), averaged unweighted across windows per well and across wells.

![System Architecture](assets/architecture_pipeline.png)

---

## Qualitative Results Across Scan Modalities

Standard pixel-embedding and connected-component trackers fail in crowded multi-curve tracks (`>= 6` overlapping curves), either merging parallel/shared-stem curves into single traces or fragmenting across crossings. Conditioning a single-curve 1D tracer (`Seed2Curve`) on horizontally isolated seeds and uncovered residual ink separates crossing and shared-stem curves across RGB, 8-bit palette, and 1-bit bilevel scans:

![Qualitative Tracing](assets/qualitative_tracing.png)

---

## Quantitative Progression & Ablations

All modeling decisions were gated on a strictly isolated 280-well validation split (`b12-dev280`, canonical seed `2026`, disjoint from training batches `b01..b11` and locked `holdout135`) using 10,000-resample well-level paired bootstrap confidence intervals.

![Ablation Progression](assets/ablation_progression.png)

| Modeling Stage | Architecture & Selection Mechanism | `b12-dev280` Curve-PQ | `gt >= 6` (Crowded) | `test_weighted` (37.6% non-RGB) | Kaggle Public LB (1,000 wells) |
|---|---|---:|---:|---:|---:|
| Phase 0 | `ResNet34d` U-Net + Reeb graph baseline | `0.5753` | — | — | `0.5802` |
| Phase 2a | 6-epoch `ResNet34d` EMA + Reeb v7 thinning | `0.7030` | — | — | `0.7040` |
| Phase 3d | `ResNet34d` + `ConvNeXt-Tiny` ensemble + C4b hysteresis | `0.7313` | — | — | `0.7146` |
| Phase 4b | Dual C4b candidate streams + 2-round `LightGBM` ranker | `0.7909` | `0.6710` | `0.7810` | `0.7828` |
| DenseFlux S4 | WiSE-FT 0.50 `v2` + `DenseFlux-16D` offset/push-pull + Twin Cloner | `0.8024` | `0.6912` | `0.8018` | — |
| C1 Fusion | Upgraded 2-round ranker + duplicate-cluster NMS (`spur/w = 0.443`) | `0.8072` | `0.6984` | `0.8067` | — |
| DAgger v1 | Hybrid `C1 U Seed2Curve` (2-pass seeds) + 1-stage DAgger | `0.8456` | `0.8281` | `0.8385` | — |
| **DAgger v2** | **41 cross-stream & exclusive-coverage features + `LGB/HGB` blend + BP** | **`0.8538`** | **`0.8426`** | **`0.8453`** | **`0.8147`*** |
| *Oracle Ceiling* | *Exact Hungarian subset upper bound of `C1 U Seed2Curve` pool* | *`0.9240`* | *`0.9078`* | *`0.9127`* | — |

*\*Note on Public LB runtime budget:* On `b12-dev280`, `DAgger v2` improves over `C1 Fusion` by **`+0.0470` Curve-PQ** (`95% CI: [+0.0361, +0.0584]`, `p = 1.0000`, `spur/win = 0.324`, `miss/win = 0.553`, `mean matched F1 = 0.9269`). Under the competition deadline on a single workstation GPU, the `0.8147` submission executed full `Seed2Curve + DAgger v2` on 414 wells (`50.7%` of all test pixels, including all widest `W <= 5,100` logs) and fast 1-pass `P4B5` ranking on 522 remaining wells.

---

## Core Engineering Contributions

1. **Scan-Modality Domain Adaptation (`Test 0` -> WiSE-FT 0.50):**
   Auditing TIFF headers across the 1,000 test wells revealed `19.2%` 1-bit bilevel and `18.4%` 8-bit palette scans (vs `12.9%` in validation), where frozen RGB backbones suffered a `-0.12` to `-0.21` Curve-PQ collapse. Fine-tuning `ConvNeXt-Tiny` U-Net with `40%` synthetic dithering/bilevel/palette augmentation and applying weight-space ensembling (`WiSE-FT alpha = 0.50`) eliminated non-RGB collapse without regressing RGB recall.

2. **Prompted Single-Curve Instance Tracing (`Seed2Curve`):**
   Instead of set-prediction queries (`Mask2Former`), which suffer from Hungarian matching instability on long thin polylines, `Seed2Curve` (`ConvNeXt-Small` + parallel `stride-2` detail stem + `1/2`-scale FPN + 2-layer cross-attention) traces **one curve conditioned on a sub-pixel point prompt `(x_0, y_0)` and local `15x7` raw patch**:
   - **Pass 1** places 2–4 seeds per `C1` candidate at rows of maximum horizontal isolation (never on crossings or shared stems).
   - **Pass 2** subtracts dilated high-confidence Pass-1 traces from the ink map to seed uncovered residual curves.
   - **1D Local Soft-Argmax & Medoid Consensus** decodes sub-pixel `x(y)` without interpolating across wrap-around jumps (`|dx| > 40 px`) and merges multi-seed duplicates (`4px F1 >= 0.92`, `max_contig_div_6px < 30 px`) while preserving `80–95%` shared-stem twin curves (`gt >= 6` jumped from `0.6984` to `0.8426`).

3. **Sequential Expected-PQ Selection (`DAgger v2` + Backward Pruning):**
   Because `Curve-PQ` is non-additive across overlapping candidates, independent per-curve classifiers admit duplicate chimeras or over-prune sparse windows. `DAgger v2` trains a 5-fold GroupKFold ensemble (`0.65 LightGBM + 0.35 HistGradientBoostingRegressor`, 3 DAgger rollout iterations on `b11`) to predict exact marginal `Curve-PQ` gain `dPQ(c | S)` at each greedy step using 41 dynamic features (`excl_len_6`, `excl_ink_sum`, `union_cov_frac_4/6`, exclusive seed support, and bidirectional `C1 <-> S2C` F1 agreement with strict `NaN` modality masking), followed by leave-one-out backward pruning.

4. **Systems & Native Metric Engineering:**
   Compiled the official Rust `metric_native.rs` KD-tree + Hungarian evaluator into a shared library (`~100x` faster than pure Python), vectorized 3-bin local soft-argmax directly on GPU (eliminating `70 MB/window` PCIe transfers), and implemented width-adaptive seed batching with OOM halving backoff and Shortest-Processing-Time (SPT) multi-shard scheduling.

---

## Repository Structure

```text
.
├── assets/                          # Architecture, quantitative ablation, and qualitative trace figures
├── configs/                         # Fixed evaluation window manifests
├── docs/                            # Engineering decision rules, lab log, and runtime audits
├── notebooks/                       # Cloud GPU training & evaluation notebooks
├── reports/                         # Verified JSON benchmark reports, TIFF header audit, SHA-256 manifests
├── scripts/
│   ├── finetune_v2_bilevel.py       # 1-bit / 8-bit palette domain-adaptation fine-tuning & WiSE-FT
│   ├── train_seed2curve_full.py     # Full b01..b10 Seed2Curve trainer (bf16, EMA, dual 2D + 1D heads)
│   ├── run_s2c_gate0_and_cache.py   # Gate-0 benchmark & width-adaptive 1D strip inference
│   ├── run_s2c_pass1_recache.py     # Two-pass (isolated C1 + residual ink) Seed2Curve extractor
│   ├── build_c1_pool.py             # C1 (DenseFlux + Dual C4b + 2-round OOF ranker) pool builder
│   ├── build_hybrid_pool.py         # Compact uint16 1D hybrid candidate pool (C1 U Seed2Curve)
│   ├── train_dagger_v2.py           # 5-fold GroupKFold 3-iter DAgger v2 (41 features, LGB+HGB, BP)
│   ├── run_final_sub_s2c_dagger.py  # End-to-end production worker with atomic per-well resume
│   ├── upgrade_645_fast_s2c.py      # GPU-vectorized sharded SPT Seed2Curve + Fast-S4 upgrader
│   └── sweep_p4b5_fast_all.py       # High-throughput bucketed fp16 P4B5 multi-shard sweeper
├── src/
│   ├── seed2curve.py                # Seed2Curve architecture (ConvNeXt-Small + stride-2 stem + cross-attn)
│   ├── s2c_hybrid_pipeline.py       # 1D local soft-argmax, 2-pass seeding, greedy medoid consensus
│   ├── dense_flux_emb.py            # DenseFlux centerline vector field & 16-D discriminative embeddings
│   ├── denseflux_fusion.py          # GPU-fused 5-map strip accumulator, multi-threshold & twin decoder
│   ├── c1_fusion_ranker.py          # 2-round window ranker with duplicate-cluster features
│   ├── phase4_linker_ranker.py      # C4b hysteresis chain extractor & window candidate featurizer
│   ├── curve_pq.py                  # Curve-PQ metric wrapper (Rust FFI + Python fallback)
│   └── metric_native.rs             # Native Rust KD-tree + Hungarian Curve-PQ kernel
├── tests/                           # 40+ unit & parity tests (metric parity, seeding, clustering, rankers)
├── LICENSE                          # MIT License
├── LICENSES.md                      # Third-party dependency & ImageNet-1k weight provenance audit
├── REPRODUCE.md                     # Step-by-step setup, training, evaluation, and inference commands
└── requirements.txt                 # Commercial-clean open-source dependencies
```

---

## Quickstart & Verification

```bash
# 1. Build native Rust Curve-PQ kernel and install dependencies
bash scripts/build_native.sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run unit and metric-parity test suite
pytest tests/ -v

# 3. Train and evaluate 5-fold OOF DAgger v2 selector on hybrid pool -> b12-dev280
python scripts/train_dagger_v2.py --phase train --targets dA,dPQ --folds 5 --iters 3 --w-lgb 0.65

# 4. End-to-end inference from raw well-log TIFFs to validated submission.csv.zip
python scripts/run_final_sub_s2c_dagger.py --mode test
```

Pretrained checkpoints (`resnet34d_b01_b10_ema.pt`, `convnext_tiny_v2_wise_ft_50.pt`, `denseflux_final.pt`, `seed2curve_full_best_ema.pt`, `c1_fusion_models.pkl`, and `dagger_v2_models.pkl`) with SHA-256 manifests are archived in [GitHub Releases](../../releases).

---

## Licensing

All original source code in this repository is released under the [MIT License](LICENSE). All pretrained backbones (`convnext_small.fb_in1k` [MIT], `convnext_tiny.fb_in1k` [MIT], `resnet34d.ra2_in1k` [Apache-2.0]) and libraries (`PyTorch`, `timm`, `LightGBM`, `scikit-learn`, `NumPy`, `SciPy`, `OpenCV`) use commercial-compatible OSI licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`) using strictly ImageNet-1k initialization; see [LICENSES.md](LICENSES.md) for full provenance.
