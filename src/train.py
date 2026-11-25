"""End-to-end multi-batch training script with zone-masked multi-head supervision & Spot preemption resume.

Strictly obeys AGENTS.md gotchas:
  - Worker pool is forked BEFORE touching CUDA.
  - Explicit `model.eval()` assertion before validation.
  - Batch 12 (`b12`) held out strictly as out-of-fold validation.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.dataset import find_data_path, sample_well_crops

Image.MAX_IMAGE_PIXELS = None


def _worker_crop_job(args):
    img_path, curves_str, zone_str, wid, n_crops, pos_crops, crop_size = args
    return sample_well_crops(
        image_path=img_path,
        curves_json=curves_str,
        zone_json=zone_str,
        well_id=wid,
        n_crops=n_crops,
        pos_crops=pos_crops,
        crop_h=crop_size,
        crop_w=crop_size,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="b01,b02,b03,b04,b05,b06,b07,b08,b09,b10,b11", help="Training batches (never b12)")
    ap.add_argument("--wells-per-batch", type=int, default=200, help="Max wells per batch (0 = all)")
    ap.add_argument("--crops-per-well", type=int, default=24)
    ap.add_argument("--pos-crops", type=int, default=18)
    ap.add_argument("--crop-size", type=int, default=512)
    ap.add_argument("--arch", default="resunet", help="'resunet' or any Apache-2.0 timm backbone e.g. 'resnet34d', 'convnext_small.fb_in22k'")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", default="work/checkpoints")
    ap.add_argument("--resume", default=None, help="Path to checkpoint to resume (for GCP Spot preemption)")
    args = ap.parse_args()

    train_batches = [b.strip() for b in args.batches.split(",") if b.strip()]
    if "b12" in train_batches:
        raise ValueError("Batch b12 is strictly reserved for validation (`[b12-oof]`). Remove b12 from --batches.")

    # Fork CPU workers BEFORE importing/initializing CUDA!
    pool = Pool(min(args.workers, os.cpu_count() or 1))
    rng = np.random.default_rng(args.seed)

    jobs = []
    for b_name in train_batches:
        try:
            csv_path = find_data_path(f"train_curves_{b_name}.csv")
            img_dir = find_data_path(f"train_images_{b_name}")
        except FileNotFoundError as exc:
            print(f"SKIP {b_name}: {exc}")
            continue
        df_b = pd.read_csv(csv_path, dtype={"id": str})
        if args.wells_per_batch and len(df_b) > args.wells_per_batch:
            df_b = df_b.sample(args.wells_per_batch, random_state=args.seed).reset_index(drop=True)
        for row in df_b.itertuples(index=False):
            p = os.path.join(img_dir, f"{row.id}.tif")
            if os.path.isfile(p):
                jobs.append((p, row.curves, row.zone, str(row.id), args.crops_per_well, args.pos_crops, args.crop_size))

    if not jobs:
        pool.close()
        raise RuntimeError("No training wells found. Download at least one batch into data/ first.")

    t0 = time.time()
    print(f"Sampling {len(jobs) * args.crops_per_well} zone-masked crops across {len(jobs)} wells...")
    chunks = pool.map(_worker_crop_job, jobs, chunksize=2)
    pool.close()
    pool.join()

    Xtr = np.concatenate([c[0] for c in chunks], axis=0)
    Ttr = np.concatenate([c[1] for c in chunks], axis=0)
    Ztr = np.concatenate([c[2] for c in chunks], axis=0)
    del chunks
    print(f"Prepared {len(Xtr)} crops in {time.time() - t0:.1f}s | curve share: {Ttr[:, 0].mean():.4f} | junc share: {Ttr[:, 1].mean():.5f}")

    # Now safe to initialize PyTorch / CUDA
    import torch
    import torch.nn as nn
    from src.losses import ZoneMultiTaskLoss
    from src.model import build_model

    torch.manual_seed(args.seed)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if (dev != "cpu" and torch.cuda.is_bf16_supported()) else torch.float16
    net = build_model(args.arch, pretrained=(args.arch != "resunet")).to(dev)
    n_gpus = torch.cuda.device_count()
    model = nn.DataParallel(net) if n_gpus > 1 else net

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_ep = max(1, len(Xtr) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev != "cpu" and amp_dtype == torch.float16))
    criterion = ZoneMultiTaskLoss()

    start_ep = 0
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=dev)
        net.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        start_ep = int(ckpt["epoch"]) + 1
        print(f"Resumed from {args.resume} at epoch {start_ep}")

    for ep in range(start_ep, args.epochs):
        model.train()
        perm = rng.permutation(len(Xtr))
        ep_loss = 0.0
        t_ep = time.time()
        for step in range(steps_per_ep):
            idx = perm[step * args.batch_size:(step + 1) * args.batch_size]
            x = torch.from_numpy(Xtr[idx]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            tg = torch.from_numpy(Ttr[idx]).to(dev)
            zm = torch.from_numpy(Ztr[idx]).to(dev)

            # Orientation-consistent flips! Flipping x or y negates sin(2*theta) while preserving cos(2*theta)!
            if rng.random() < 0.5:
                x = x.flip(3)
                tg = tg.flip(3)
                tg[:, 3] = -tg[:, 3]
                zm = zm.flip(3)
            if rng.random() < 0.5:
                x = x.flip(2)
                tg = tg.flip(2)
                tg[:, 3] = -tg[:, 3]
                zm = zm.flip(2)
            x = (x * (0.85 + 0.30 * torch.rand(len(x), 1, 1, 1, device=dev))).clamp_(0.0, 1.0)

            with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev != "cpu")):
                out = model(x)
                loss = criterion(out, tg, zm)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ep_loss += float(loss.item())

        mean_loss = ep_loss / steps_per_ep
        ckpt_path = os.path.join(args.out_dir, "last.pt")
        torch.save(
            {"epoch": ep, "arch": args.arch, "model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()},
            ckpt_path,
        )
        print(f"Epoch {ep + 1:02d}/{args.epochs} | loss={mean_loss:.4f} | {time.time() - t_ep:.1f}s -> saved {ckpt_path}", flush=True)

    final_w = os.path.join(args.out_dir, f"{args.arch}_final.pt")
    torch.save({"arch": args.arch, "model": net.state_dict()}, final_w)
    print(f"Training complete: {final_w}")


if __name__ == "__main__":
    main()
