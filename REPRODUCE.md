# Reproduction Guide

## 1. Environment & Native Metric Build

Tested on Ubuntu 22.04 / 24.04 (WSL2 and Linux x86_64) with NVIDIA RTX A6000 (48 GB) and dual Tesla T4 (2x16 GB).

```bash
bash scripts/build_native.sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v
```

## 2. Pretrained Checkpoints

Download the release assets from the `v1.0.0` GitHub Release into `weights/`:
- `resnet34d_b01_b10_ema.pt` (SHA-256 prefix: `87af2f3f89ad`)
- `convnext_tiny_v2_b01_b10_ema.pt`
- `convnext_tiny_v2_wise_ft_50.pt` (SHA-256 prefix: `31a407c9f0d5`)
- `denseflux_final.pt` (SHA-256 prefix: `fbe9e06dc8ea`)
- `seed2curve_full_best_ema.pt`
- `denseflux_fusion_models.pkl`
- `c1_fusion_models.pkl`
- `dagger_v2_models.pkl`

## 3. Training Pipeline (`b01..b10` Feature Backbones, `b11` 5-Fold OOF Rankers)

1. **Pixel segmentation backbones (`b01..b10`) + non-RGB WiSE-FT adaptation:**
   ```bash
   python scripts/train_a6000_resnet34d_full.py --data-root /path/to/data
   python scripts/train_a100_convnext_v2.py --data-root /path/to/data
   python scripts/finetune_v2_bilevel.py --data-root /path/to/data
   ```
2. **DenseFlux-16D stream (`b01..b10`) & C1 2-round OOF ranker (`b11`):**
   ```bash
   python scripts/run_bakeoff.py --mode overnight --data-root /path/to/data
   python scripts/train_c1_fusion.py --data-root /path/to/data
   ```
3. **Seed2Curve full single-curve prompted tracer (`b01..b10`, `convnext_small.fb_in1k`):**
   ```bash
   python scripts/train_seed2curve_full.py --data-root /path/to/data --out-dir work/seed2curve_full
   ```
4. **Hybrid Pool (`C1 U Seed2Curve`) & 5-fold GroupKFold `DAgger v2` selector (`b11` -> `b12-dev280`):**
   ```bash
   python scripts/build_c1_pool.py --split b11
   python scripts/build_c1_pool.py --split dev280
   python scripts/run_s2c_pass1_recache.py --splits b11,dev280
   python scripts/build_hybrid_pool.py --split b11 --out-name pool_v2
   python scripts/build_hybrid_pool.py --split dev280 --out-name pool_v2
   python scripts/train_dagger_v2.py --phase train --targets dA,dPQ --folds 5 --iters 3 --w-lgb 0.65
   ```

## 4. Production Test Inference

- **Full `Seed2Curve + DAgger v2` inference (with 12-well parity gate and per-well atomic resume):**
  ```bash
  python scripts/run_final_sub_s2c_dagger.py --mode parity --parity-wells 12
  python scripts/run_final_sub_s2c_dagger.py --mode test
  ```
- **Sharded Shortest-Processing-Time (SPT) GPU-vectorized inference:**
  ```bash
  python scripts/upgrade_645_fast_s2c.py --mode run --shard-idx 0 --num-shards 2
  python scripts/upgrade_645_fast_s2c.py --mode run --shard-idx 1 --num-shards 2
  python scripts/upgrade_645_fast_s2c.py --mode merge --out-name submission.csv.zip
  ```
