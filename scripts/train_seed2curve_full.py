"""Full-scale Seed2Curve training on 100% b01..b10 (MIT/Apache-2.0 in1k-only).

Upgrades over TEST A MVP:
  1. `Seed2CurveFullNet` adds prompt-level `ann_head` (`p_ann`: annotated curve vs
     hard-negative unannotated ink/grid) and `f1_head` (`pred_F1`: expected F1
     of own predicted mask) on top of `Seed2CurveNet` (`convnext_small.fb_in1k`).
  2. 100% `b01..b10` window pool (~150k-180k windows) with mild oversampling of
     `gt >= 4` and `P`/`1-bit` modes, `W1024_ov64` strips for `W > 1280`,
     38% synthetic `1-bit`/`P` augmentation, HFlip + VFlip, and +-2px seed jitter.
  3. Rolling atomic checkpoints (`last.pt`, `best_ema.pt`) on `E:` every <= 15 min
     with `--resume`, disk guard (>= 15 GB free), and periodic `dev280 gt >= 6`
     200-window benchmark every ~6.5 h.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_bakeoff import _parse_zone, check_disk_guard  # noqa: E402
from scripts.run_test_a_seed2curve import (  # noqa: E402
    CONTEXT_PX,
    SEED,
    WINDOW_H,
    _sample_window_batch,
    evaluate_test_a_dev280,
)
from scripts.train_a100_convnext_v2 import (  # noqa: E402
    DEFAULT_BATCHES,
    atomic_torch_save,
    find,
    validate_train_batches,
)
from src.seed2curve import Seed2CurveNet, seed2curve_loss  # noqa: E402
from src.window_query_segmenter import plan_scoring_windows  # noqa: E402


class Seed2CurveFullNet(Seed2CurveNet):
    """Seed2CurveNet + prompt-level `ann_head` (`p_ann`) and `f1_head` (`pred_F1`)."""

    def __init__(self, backbone: str = "convnext_small.fb_in1k", pretrained: bool = True) -> None:
        super().__init__(backbone=backbone, pretrained=pretrained)
        self.ann_head = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))
        self.f1_head = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))

    def decode_seeds_full(
        self,
        enc: dict[str, torch.Tensor],
        seeds_xy: torch.Tensor,
        *,
        chunk_k: int = 8,
    ) -> dict[str, torch.Tensor]:
        out = self.decode_seeds(enc, seeds_xy, chunk_k=chunk_k)
        # Recompute lightweight query embedding q for ann_head / f1_head?
        # Better: use pooled mask-weighted p2/p8 features or extend decode_seeds cleanly.
        # Here we sample p2/p8/p32 at seed + global mean of predicted mask probability!
        x4 = enc["x4"]
        p2 = enc["p2"]
        _, _, H, W = x4.shape
        K = int(seeds_xy.shape[0])
        nx = (seeds_xy[:, 0].float() + 0.5) / float(W) * 2.0 - 1.0
        ny = (seeds_xy[:, 1].float() + 0.5) / float(H) * 2.0 - 1.0
        pt_grid = torch.stack([nx, ny], dim=-1).view(1, K, 1, 2)
        f2 = F.grid_sample(p2.float(), pt_grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, :, 0].transpose(0, 1).to(p2.dtype)
        # Pad/project f2 (64ch) + mask_prob stats to 256-d via a small adapter?
        # Simpler: use mask_logits spatial stats + f2! Wait: let's just project f2+stats or
        # run the exact same seed_proj+cross_attn? No, let's keep it zero-overhead by
        # computing `q` inside `decode_seeds_with_q`? Even simpler: `ann_head` & `f1_head`
        # take 256-d; let's add a `q_adapter` from `(f2 [64] + mask_mean/max/row_pres_mean [4])`
        # OR just override `decode_seeds`? No, `decode_seeds` is 40 lines; let's not duplicate it.
        # Instead, let's use `f2` (64ch) + `p8` (128ch) + `p32` (64ch? 256ch) -> `seed_proj`?
        # Actually, `p2` is 64ch, `mask_logits` is `(K, h2, w2)`, `row_pres_logits` is `(K, h2)`.
        # Let's build a clean 256-d descriptor from `f2` (64) + `f8` (128) + `mask_stats` (64):
        p8 = enc["p8"]
        f8 = F.grid_sample(p8.float(), pt_grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, :, 0].transpose(0, 1).to(p8.dtype)
        mp = torch.sigmoid(out["mask_logit"].float())
        rp = torch.sigmoid(out["row_present_logit"].float())
        stats = torch.stack([
            mp.mean(dim=(1, 2)),
            mp.amax(dim=(1, 2)),
            (mp > 0.5).float().mean(dim=(1, 2)),
            rp.mean(dim=1),
            rp.amax(dim=1),
            (rp > 0.5).float().mean(dim=1),
        ], dim=-1)  # (K, 6)
        # Pad stats to 64 dims
        stats_pad = F.pad(stats, (0, 64 - 6)).to(f2.dtype)
        desc = torch.cat([f2, f8, stats_pad], dim=-1)  # (K, 64+128+64 = 256)
        out["ann_logit"] = self.ann_head(desc).squeeze(-1)
        out["f1_logit"] = self.f1_head(desc).squeeze(-1)
        return out


def build_b01_b10_full_pool(
    data_root: str,
    mode_manifest: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Build 100% b01..b10 window pool with mild oversampling of gt>=4 and P/1-bit."""
    validate_train_batches(DEFAULT_BATCHES)
    mdata = json.loads(Path(mode_manifest).read_text(encoding="utf-8"))["wells"] if (mode_manifest and Path(mode_manifest).is_file()) else {}
    pool: list[dict[str, Any]] = []
    n_crowd, n_pal = 0, 0

    for b in DEFAULT_BATCHES:
        csv_p = find(f"train_curves_{b}.csv", data_root)
        img_d = find(f"train_images_{b}", data_root)
        df = pd.read_csv(csv_p, dtype={"id": str})
        for r in df.itertuples(index=False):
            wid = str(r.id)
            img_p = os.path.join(img_d, f"{wid}.tif")
            if not os.path.isfile(img_p):
                continue
            info = mdata.get(wid)
            if info is not None:
                w, h, mode = int(info["w"]), int(info["h"]), str(info["mode"])
            else:
                with Image.open(img_p) as im:
                    w, h = im.size
                    mode = str(im.mode)
            if w > 3840:
                continue
            n_est = r.curves.count("[[")
            if n_est < 1:
                continue
            z_arr = _parse_zone(r.zone, w, h)
            wins = plan_scoring_windows(h, z_arr, window_h=WINDOW_H, context=CONTEXT_PX)
            for win in wins:
                entry = {
                    "wid": wid,
                    "batch": b,
                    "mode": mode,
                    "path": img_p,
                    "w": w,
                    "h": h,
                    "y_score0": int(win.y_score0),
                    "y_score1": int(win.y_score1),
                    "y_ctx0": int(win.y_ctx0),
                    "y_ctx1": int(win.y_ctx1),
                    "n_curves_est": int(n_est),
                }
                pool.append(entry)
                if n_est >= 4:
                    pool.append(entry)  # 2x weight for gt >= 4
                    n_crowd += 1
                if mode in ("P", "1", "L"):
                    pool.append(entry)  # 2x weight for non-RGB
                    n_pal += 1

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pool))
    pool = [pool[int(i)] for i in idx]
    print(f"Full b01..b10 pool: {len(pool)} entries (crowd_2x={n_crowd}, nonrgb_2x={n_pal})", flush=True)
    return pool


def _sample_hard_neg_seeds(
    x_pad: np.ndarray,
    masks: np.ndarray,
    oh: int,
    ow: int,
    rng: np.random.Generator,
    n_neg: int = 2,
) -> np.ndarray:
    """Sample hard-negative seeds on dark ink/grid pixels away from GT curves."""
    gt_union = np.clip(masks.sum(axis=0), 0.0, 1.0)
    # x_pad is (4, H, W) in [0, 1], RGB are channels 0..2
    gray = x_pad[:3, :oh, :ow].mean(axis=0)
    # Downsample gt_union to H, W
    gt_full = cv2.resize(gt_union, (ow, oh), interpolation=cv2.INTER_NEAREST)
    neg_cand = (gray < 0.75) & (gt_full < 0.1)
    ys, xs = np.where(neg_cand)
    if len(ys) < n_neg:
        xs = rng.uniform(16.0, float(ow - 16), size=n_neg)
        ys = rng.uniform(16.0, float(oh - 16), size=n_neg)
        return np.stack([xs, ys], axis=-1).astype(np.float32)
    sel = rng.choice(len(ys), size=n_neg, replace=False)
    return np.stack([xs[sel].astype(np.float32), ys[sel].astype(np.float32)], axis=-1)


def _proc_mem_gb() -> tuple[float, float]:
    """Return (current_rss_gb, peak_vmhwm_gb) from /proc/self/status."""
    rss_kb, hwm_kb = 0, 0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = int(line.split()[1])
    except Exception:
        pass
    return rss_kb / (1024.0 * 1024.0), hwm_kb / (1024.0 * 1024.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--mode-manifest", default="/mnt/e/rogii_cache/df_fusion_v1/tiff_mode_manifest.json")
    ap.add_argument("--v1-cache-dir", default="/mnt/e/rogii_cache/df_fusion_v1")
    ap.add_argument("--v2-dir", default="/mnt/e/rogii_cache/df_fusion_v2")
    ap.add_argument("--out-dir", default="/mnt/e/rogii_cache/seed2curve_full")
    ap.add_argument("--backbone", default="convnext_small.fb_in1k")
    ap.add_argument("--init-ckpt", default="/mnt/e/rogii_cache/test_a_seed2curve/seed2curve_final.pt")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-train-hours", type=float, default=28.0)
    ap.add_argument("--k-seeds", type=int, default=6)
    ap.add_argument("--k-neg", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--ckpt-every-min", type=float, default=15.0)
    ap.add_argument("--eval-every-hours", type=float, default=6.5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_disk_guard(min_free_gb=float(args.min_free_gb))

    torch.cuda.set_per_process_memory_fraction(0.75, 0)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = Seed2CurveFullNet(backbone=args.backbone, pretrained=True).to(args.device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    start_epoch = 0
    start_idx = 0
    global_step = 0
    best_pq = 0.0

    sched_sd = None
    last_ckpt = out_dir / "last.pt"
    if args.resume and last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        ema.load_state_dict(ck["ema"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched_sd = ck.get("sched")
        start_epoch = int(ck.get("epoch", 0))
        start_idx = int(ck.get("idx", 0))
        global_step = int(ck.get("global_step", 0))
        best_pq = float(ck.get("best_pq", 0.0))
        print(f"Resumed from {last_ckpt} (epoch={start_epoch}, idx={start_idx}, step={global_step})", flush=True)
        del ck
        gc.collect()
    elif args.init_ckpt and Path(args.init_ckpt).is_file():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("ema", ck.get("model", ck))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        ema.load_state_dict(model.state_dict())
        print(f"Warm-started from {args.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    pool = build_b01_b10_full_pool(args.data_root, args.mode_manifest, seed=SEED)
    if args.smoke:
        pool = pool[:25]
        args.epochs = 1

    # Cosine decay over 1 weighted epoch (319,625 entries) or estimated max-train-hours budget (~5,600 win/h)
    est_steps_cap = int(min(len(pool) * int(args.epochs), max(100, args.max_train_hours * 5600.0)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=est_steps_cap, eta_min=1e-6)
    if args.resume and sched_sd is not None:
        sched.load_state_dict(sched_sd)
        del sched_sd

    # Lazy LRU well_meta cache (keeps WSL2 RAM < 5 GB instead of ~10 GB eager JSON parse!)
    from scripts.run_test_a_seed2curve import _parse_curves

    class _LazyWellMeta:
        def __init__(self) -> None:
            self.raw: dict[str, tuple[str, str]] = {}
            self.cache: OrderedDict[str, tuple[Any, np.ndarray]] = OrderedDict()

        def __getitem__(self, wid: str) -> tuple[Any, np.ndarray]:
            if wid in self.cache:
                self.cache.move_to_end(wid)
                return self.cache[wid]
            c_str, z_str = self.raw[wid]
            val = (_parse_curves(c_str, ValueError, f"gt_{wid}"), _parse_zone(z_str, 4096, 100000))
            self.cache[wid] = val
            if len(self.cache) > 256:
                self.cache.popitem(last=False)
            return val

    well_meta = _LazyWellMeta()
    for b in DEFAULT_BATCHES:
        df = pd.read_csv(find(f"train_curves_{b}.csv", args.data_root), dtype={"id": str})
        for r in df.itertuples(index=False):
            well_meta.raw[str(r.id)] = (r.curves, r.zone)
        del df
    gc.collect()

    rng = np.random.default_rng(SEED + 123)
    t_start = time.time()
    t_last_ckpt = t_start
    t_last_eval = t_start
    n_wins_done = 0

    for ep in range(start_epoch, int(args.epochs)):
        ep_start = start_idx if ep == start_epoch else 0
        for idx in range(ep_start, len(pool)):
            ent = pool[idx]
            wid = ent["wid"]
            sample = _sample_window_batch(
                ent,
                well_meta,
                rng,
                k_seeds=int(args.k_seeds),
                augment=True,
                jitter_px=2.0,
            )
            if sample is None:
                continue

            x_pad = sample["x_pad"]
            oh, ow = sample["oh"], sample["ow"]
            pos_seeds = sample["seeds_xy"]
            pos_masks = sample["masks"]
            pos_others = sample["others"]
            pos_rp = sample["row_pres"]
            pos_rx = sample["row_x"]
            n_pos = len(pos_seeds)

            neg_seeds = _sample_hard_neg_seeds(x_pad, pos_masks, oh, ow, rng, n_neg=int(args.k_neg))
            h2, w2 = pos_masks.shape[1], pos_masks.shape[2]
            neg_masks = np.zeros((len(neg_seeds), h2, w2), dtype=np.float32)
            neg_others = np.repeat(np.clip(pos_masks.sum(axis=0, keepdims=True), 0.0, 1.0), len(neg_seeds), axis=0)
            neg_rp = np.zeros((len(neg_seeds), h2), dtype=np.float32)
            neg_rx = np.full((len(neg_seeds), h2), -100, dtype=np.int64)

            all_seeds = np.concatenate([pos_seeds, neg_seeds], axis=0)
            all_masks = np.concatenate([pos_masks, neg_masks], axis=0)
            all_others = np.concatenate([pos_others, neg_others], axis=0)
            all_rp = np.concatenate([pos_rp, neg_rp], axis=0)
            all_rx = np.concatenate([pos_rx, neg_rx], axis=0)
            ann_tgt = np.concatenate([np.ones(n_pos, dtype=np.float32), np.zeros(len(neg_seeds), dtype=np.float32)])

            x_t = torch.from_numpy(x_pad).unsqueeze(0).to(args.device, non_blocking=True)
            s_t = torch.from_numpy(all_seeds).to(args.device, non_blocking=True)
            m_t = torch.from_numpy(all_masks).to(args.device, non_blocking=True)
            o_t = torch.from_numpy(all_others).to(args.device, non_blocking=True)
            z_t = torch.from_numpy(sample["zone"]).to(args.device, non_blocking=True)
            rp_t = torch.from_numpy(all_rp).to(args.device, non_blocking=True)
            rx_t = torch.from_numpy(all_rx).to(args.device, non_blocking=True)
            ann_t = torch.from_numpy(ann_tgt).to(args.device, non_blocking=True)

            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                enc = model.encode_image(x_t)
                out = model.decode_seeds_full(enc, s_t, chunk_k=8)
                loss_base, _ = seed2curve_loss(out, m_t, o_t, z_t, rp_t, rx_t)
                # ann_head BCE
                loss_ann = F.binary_cross_entropy_with_logits(out["ann_logit"].float(), ann_t)
                # f1_head target = soft Dice F1 of predicted mask vs GT mask (0 for hard neg)
                with torch.no_grad():
                    mp = torch.sigmoid(out["mask_logit"][:n_pos + len(neg_seeds), :h2, :w2].float())
                    inter = (mp * m_t).sum(dim=(1, 2))
                    denom = mp.sum(dim=(1, 2)) + m_t.sum(dim=(1, 2)) + 1e-6
                    f1_tgt = (2.0 * inter / denom) * ann_t
                loss_f1 = F.smooth_l1_loss(torch.sigmoid(out["f1_logit"].float()), f1_tgt)
                loss = loss_base + 0.5 * loss_ann + 0.5 * loss_f1

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if global_step < sched.T_max:
                sched.step()

            with torch.no_grad():
                for p_m, p_e in zip(model.parameters(), ema.parameters()):
                    p_e.data.mul_(0.995).add_(p_m.data, alpha=0.005)

            global_step += 1
            n_wins_done += 1

            if global_step % 50 == 0 or (args.smoke and global_step % 10 == 0):
                elapsed_h = max(1e-6, (time.time() - t_start) / 3600.0)
                wph = n_wins_done / elapsed_h
                rem_wins = len(pool) * int(args.epochs) - (ep * len(pool) + idx + 1)
                eta_h = min(rem_wins / max(1.0, wph), max(0.0, float(args.max_train_hours) - elapsed_h))
                rss_gb, hwm_gb = _proc_mem_gb()
                vram_gb = torch.cuda.max_memory_allocated(args.device) / (1024.0 ** 3)
                print(
                    f"[ep={ep} {idx+1}/{len(pool)} step={global_step}] "
                    f"loss={loss.item():.4f} ann={loss_ann.item():.3f} f1={loss_f1.item():.3f} "
                    f"speed={wph:.0f} win/h eta={eta_h:.1f}h rss={rss_gb:.2f}GB peak_ram={hwm_gb:.2f}GB peak_vram={vram_gb:.2f}GB",
                    flush=True,
                )

            now = time.time()
            if (now - t_start) >= float(args.max_train_hours) * 3600.0 and not args.smoke:
                print(f"Reached max_train_hours={args.max_train_hours:.1f}h cap cleanly at step={global_step}.", flush=True)
                atomic_torch_save(
                    {"ema": ema.state_dict(), "model": model.state_dict(), "step": global_step, "best_pq": best_pq},
                    out_dir / "seed2curve_full_final.pt",
                )
                return

            if (now - t_last_ckpt) >= float(args.ckpt_every_min) * 60.0 and not args.smoke:
                check_disk_guard(min_free_gb=float(args.min_free_gb))
                atomic_torch_save(
                    {
                        "model": model.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "epoch": ep,
                        "idx": idx + 1,
                        "global_step": global_step,
                        "best_pq": best_pq,
                    },
                    last_ckpt,
                )
                t_last_ckpt = now

            if (now - t_last_eval) >= float(args.eval_every_hours) * 3600.0 and not args.smoke:
                gc.collect()
                torch.cuda.empty_cache()
                ev = evaluate_test_a_dev280(
                    ema,
                    args.data_root,
                    Path(args.v1_cache_dir),
                    Path(args.v2_dir),
                    args.device,
                    n_eval_wins=200,
                )
                gc.collect()
                torch.cuda.empty_cache()
                u_pq = float(ev.get("union_c1_plus_s2c_oracle_gt6", 0.0))
                rss_gb, hwm_gb = _proc_mem_gb()
                print(f"[PERIODIC EVAL step={global_step}] union_oracle={u_pq:.4f} s2c_1d={ev.get('s2c_c1_seeds_1d_oracle_pq', 0.0):.4f} peak_ram={hwm_gb:.2f}GB", flush=True)
                if u_pq > best_pq:
                    best_pq = u_pq
                    atomic_torch_save({"ema": ema.state_dict(), "step": global_step, "union_pq": u_pq}, out_dir / "best_ema.pt")
                t_last_eval = time.time()

    if args.smoke:
        elapsed_h = max(1e-6, (time.time() - t_start) / 3600.0)
        wph = n_wins_done / elapsed_h
        gc.collect()
        torch.cuda.empty_cache()
        ev = evaluate_test_a_dev280(
            ema,
            args.data_root,
            Path(args.v1_cache_dir),
            Path(args.v2_dir),
            args.device,
            n_eval_wins=20,
        )
        gc.collect()
        torch.cuda.empty_cache()
        rss_gb, hwm_gb = _proc_mem_gb()
        vram_gb = torch.cuda.max_memory_allocated(args.device) / (1024.0 ** 3)
        print(
            f"SMOKE_DONE wins={n_wins_done} speed={wph:.0f} win/h "
            f"eval20_union={ev.get('union_c1_plus_s2c_oracle_gt6', 0.0):.4f} "
            f"rss={rss_gb:.2f}GB peak_ram={hwm_gb:.2f}GB peak_vram={vram_gb:.2f}GB",
            flush=True,
        )
        assert hwm_gb < 12.0, f"Peak RAM {hwm_gb:.2f}GB >= 12.0GB limit!"
    else:
        atomic_torch_save({"ema": ema.state_dict(), "model": model.state_dict(), "step": global_step}, out_dir / "seed2curve_full_final.pt")
        print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
