"""v3-B 12D Discriminative Embedding Head Training (`b01..b10` ONLY, warm-started from `v2`).

Conscious exception to Branch A ("no new backbone"):
  - Warm-starts from frozen `convnext_tiny_v2_b01_b10_ema.pt` (`c4987bd4`).
  - Trains under `torch.autocast("cuda", dtype=torch.float16)` + `GradScaler` + `clip_grad_norm_(2.0)`.
  - Differential LR (`emb_head=1e-3`, `v2_body=1e-4`) + `--freeze-v2-steps` warmup.
  - Loss = `discriminative_embedding_loss_v3b` + `0.25 * zone_loss_v2`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import multiprocessing as mp
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import shutil
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_a100_convnext_v2 import (
    CROP_H,
    CROP_W,
    CROPS_PER_WELL,
    CURVE_CROPS,
    DEFAULT_BATCHES,
    EMA_DECAY,
    HARD_CROPS,
    OUT_CHANNELS,
    SEED,
    WELL_CHUNK,
    _extract_hard_sample_points,
    _safe_randint,
    atomic_torch_save,
    build_epoch_orders,
    compute_ema_vs_raw_max_diff,
    compute_total_optimizer_steps,
    find,
    flip_active_crops_v2_np,
    resolve_resume_checkpoint,
    sha256_file,
    split_parts,
    validate_train_batches,
    zone_loss_v2,
)
from src.ckpt_resume import (
    DEFAULT_SAVE_EVERY_MIN,
    DEFAULT_SAVE_EVERY_STEPS,
    build_ckpt_payload,
    chunks_to_run,
    resolve_resume_cursor,
    should_checkpoint,
)
from src.v3b_embedding import (
    EMB_DIM,
    build_convnext_v3b_unet,
    build_crop_instance_targets_v3b,
    discriminative_embedding_loss_v3b,
    load_v2_weights_into_v3b,
)

EXPECTED_V2_SHA_PREFIX = "c4987bd4"
FINAL_V3B_EMA_NAME = "convnext_tiny_v3b_emb12_ema.pt"


def worker_sample_well_v3b(args):
    img_path, curves_str, zone_str, wid, ep_seed = args
    rng = np.random.default_rng((zlib.crc32(wid.encode("utf-8")) + ep_seed * 1_000_003) & 0xFFFFFFFF)
    img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]
    parsed_curves = [split_parts(c) for c in json.loads(curves_str)]
    z_arr = np.asarray(json.loads(zone_str), dtype=np.float64)
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)

    all_pts = [p for parts in parsed_curves for p in parts]
    pts_cat = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 2))
    hard_pts = _extract_hard_sample_points(parsed_curves)

    xs = np.full((CROPS_PER_WELL, CROP_H, CROP_W, 4), 255, dtype=np.uint8)
    tg = np.zeros((CROPS_PER_WELL, OUT_CHANNELS, CROP_H, CROP_W), dtype=np.float16)
    zm = np.zeros((CROPS_PER_WELL, 3, CROP_H, CROP_W), dtype=np.uint8)
    inst_id = np.zeros((CROPS_PER_WELL, CROP_H, CROP_W), dtype=np.uint16)
    ov_mask = np.zeros((CROPS_PER_WELL, CROP_H, CROP_W), dtype=np.uint8)
    hw = np.zeros((CROPS_PER_WELL, 2), dtype=np.int16)
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)

    for k in range(CROPS_PER_WELL):
        if k < HARD_CROPS and (len(hard_pts) > 0 or len(pts_cat) > 0):
            pool_pts = hard_pts if len(hard_pts) > 0 else pts_cat
            pt = pool_pts[rng.integers(len(pool_pts))]
            off_x = _safe_randint(rng, 64, max(65, CROP_W - 64))
            off_y = _safe_randint(rng, 64, max(65, CROP_H - 64))
            x0 = int(pt[0]) - off_x if W > CROP_W else 0
            y0 = int(pt[1]) - off_y if H > CROP_H else 0
        elif k < HARD_CROPS + CURVE_CROPS and len(pts_cat) > 0:
            pt = pts_cat[rng.integers(len(pts_cat))]
            off_x = _safe_randint(rng, 64, max(65, CROP_W - 64))
            off_y = _safe_randint(rng, 64, max(65, CROP_H - 64))
            x0 = int(pt[0]) - off_x if W > CROP_W else 0
            y0 = int(pt[1]) - off_y if H > CROP_H else 0
        else:
            x0 = _safe_randint(rng, 0, max(1, W - CROP_W + 1)) if W > CROP_W else 0
            y0 = _safe_randint(rng, 0, max(1, H - CROP_H + 1)) if H > CROP_H else 0

        x0 = max(0, min(x0, max(0, W - CROP_W)))
        y0 = max(0, min(y0, max(0, H - CROP_H)))
        hh, ww = min(CROP_H, H - y0), min(CROP_W, W - x0)
        hw[k, 0] = hh
        hw[k, 1] = ww
        crop_rgb = img[y0:y0 + hh, x0:x0 + ww]
        xs[k, :hh, :ww, :3] = crop_rgb
        xs[k, :, :ww, 3] = gx_lut[x0:x0 + ww][None, :]
        tg[k], zm[k], inst_id[k], ov_mask[k] = build_crop_instance_targets_v3b(
            crop_rgb, parsed_curves, z_arr, x0, y0, hh, ww
        )
    del img
    return xs, tg, zm, inst_id, ov_mask, hw


def flip_active_crops_v3b_np(
    x_batch: np.ndarray,
    tg_batch: np.ndarray,
    zm_batch: np.ndarray,
    inst_batch: np.ndarray,
    ov_batch: np.ndarray,
    hw_batch: np.ndarray,
    do_vflip: bool = False,
    do_hflip: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x, tg, zm = flip_active_crops_v2_np(x_batch, tg_batch, zm_batch, hw_batch, do_vflip=do_vflip, do_hflip=do_hflip)
    inst_out = np.array(inst_batch, copy=True)
    ov_out = np.array(ov_batch, copy=True)
    if not do_vflip and not do_hflip:
        return x, tg, zm, inst_out, ov_out
    B, H, W = x.shape[:3]
    for i in range(B):
        hh = min(H, max(0, int(hw_batch[i, 0])))
        ww = min(W, max(0, int(hw_batch[i, 1])))
        if hh == 0 or ww == 0:
            continue
        if do_vflip:
            inst_out[i, :hh, :ww] = inst_out[i, :hh, :ww][::-1, :]
            ov_out[i, :hh, :ww] = ov_out[i, :hh, :ww][::-1, :]
        if do_hflip:
            inst_out[i, :hh, :ww] = inst_out[i, :hh, :ww][:, ::-1]
            ov_out[i, :hh, :ww] = ov_out[i, :hh, :ww][:, ::-1]
    return x, tg, zm, inst_out, ov_out


def train_v3b_embedding(
    data_root: str | Path,
    out_dir: str | Path,
    v2_weights: str | Path | None = None,
    batches: tuple[str, ...] = DEFAULT_BATCHES,
    epochs: int = 2,
    wells_per_epoch: int = 400,
    micro_batch: int = 4,
    grad_accum: int = 2,
    lr_emb: float = 1e-3,
    lr_body: float = 1e-4,
    freeze_v2_steps: int = 100,
    v2_aux_weight: float = 0.25,
    emb_dim: int = EMB_DIM,
    auto_resume: bool = True,
    resume_ckpt: str = "",
    skip_sha_check: bool = False,
    save_every_steps: int = DEFAULT_SAVE_EVERY_STEPS,
    save_every_min: float = DEFAULT_SAVE_EVERY_MIN,
) -> Path:
    import torch

    train_batches = validate_train_batches(batches)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    data_root_str = str(data_root)

    v2_path = Path(v2_weights) if v2_weights else Path(find("convnext_tiny_v2_b01_b10_ema.pt", data_root_str))
    v2_sha = sha256_file(v2_path)
    if not skip_sha_check:
        assert v2_sha.startswith(EXPECTED_V2_SHA_PREFIX), f"v2 SHA mismatch: {v2_sha}"

    rows = []
    for b in train_batches:
        csv_p = find(f"train_curves_{b}.csv", data_root_str)
        img_d = find(f"train_images_{b}", data_root_str)
        df = pd.read_csv(csv_p, dtype={"id": str})
        for r in df.itertuples(index=False):
            p = os.path.join(img_d, f"{r.id}.tif")
            if os.path.isfile(p):
                rows.append((p, r.curves, r.zone, str(r.id)))
    assert len(rows) > 0, f"No training wells found in batches {train_batches}"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_amp = bool(torch.cuda.is_available())
    if use_amp:
        torch.backends.cudnn.benchmark = True

    raw_model = build_convnext_v3b_unet(pretrained=False, emb_dim=emb_dim)
    load_info = load_v2_weights_into_v3b(raw_model, v2_path)
    print(f"Loaded v2 weights ({v2_sha[:12]}): {load_info}", flush=True)
    raw_model = raw_model.to(device)
    ema_model = copy.deepcopy(raw_model).eval()

    emb_params = list(raw_model.emb_head.parameters())
    emb_param_ids = {id(p) for p in emb_params}
    body_params = [p for p in raw_model.parameters() if id(p) not in emb_param_ids]

    opt = torch.optim.AdamW(
        [
            {"params": emb_params, "lr": float(lr_emb), "weight_decay": 1e-2},
            {"params": body_params, "lr": float(lr_body), "weight_decay": 1e-2},
        ]
    )
    total_steps, steps_per_ep = compute_total_optimizer_steps(
        len(rows), int(wells_per_epoch), int(epochs), WELL_CHUNK, CROPS_PER_WELL, int(micro_batch), int(grad_accum), n_gpus=1
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=1e-6)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_ep, start_chunk, global_step = 0, 0, 0
    ckpt_p, ckpt = resolve_resume_checkpoint(out_p, explicit_resume=resume_ckpt, auto_resume=auto_resume)
    if ckpt is not None:
        raw_model.load_state_dict(ckpt["raw_model"])
        ema_model.load_state_dict(ckpt["model"])
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        if "sched" in ckpt:
            sched.load_state_dict(ckpt["sched"])
        if "scaler" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        cursor = resolve_resume_cursor(ckpt)
        start_ep, start_chunk, global_step = cursor.epoch, cursor.chunk, cursor.global_step
        print(
            f"Resumed v3-B from {ckpt_p} (epoch={start_ep}, chunk={start_chunk}, step={global_step})",
            flush=True,
        )

    ep_orders = build_epoch_orders(len(rows), int(epochs), seed=SEED + 3)
    rng_aug = np.random.default_rng(SEED + 103)
    log_hist: list[dict[str, Any]] = []
    try:
        log_hist = json.loads((out_p / "v3b_train_log.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        log_hist = []
    n_cpu = min(8, max(1, (os.cpu_count() or 2) - 1))
    last_save_step, last_save_s = global_step, time.time()

    def _save_ckpt(epoch_index: int, chunk_pos: int, total_chunks: int, in_epoch: bool, write_epoch_file: bool = False) -> None:
        payload = build_ckpt_payload(
            {
                "model": ema_model.state_dict(),
                "raw_model": raw_model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "v2_sha": v2_sha,
                "emb_dim": emb_dim,
            },
            epoch_index=epoch_index,
            chunk_pos=chunk_pos,
            global_step=global_step,
            in_epoch=in_epoch,
            total_chunks=total_chunks,
        )
        atomic_torch_save(payload, out_p / "last.pt")
        if write_epoch_file:
            atomic_torch_save(payload, out_p / f"epoch_{epoch_index + 1}.pt")

        (out_p / "v3b_heartbeat.json").write_text(
            json.dumps(
                {
                    "epoch_index": int(epoch_index),
                    "chunk_pos": int(chunk_pos),
                    "total_chunks": int(total_chunks),
                    "global_step": int(global_step),
                    "in_epoch": bool(in_epoch),
                    "updated_unix": time.time(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    for ep in range(start_ep, int(epochs)):
        t_ep = time.time()
        order = ep_orders[ep]
        if int(wells_per_epoch) > 0:
            order = order[:min(int(wells_per_epoch), len(order))]
        chunks = [order[c0:c0 + WELL_CHUNK] for c0 in range(0, len(order), WELL_CHUNK)]
        ep_losses: list[float] = []
        ep_emb_losses: list[float] = []

        for ci in chunks_to_run(len(chunks), start_chunk if ep == start_ep else 0):
            sel_idxs = chunks[ci]
            c0 = ci * WELL_CHUNK
            tasks = [(rows[i][0], rows[i][1], rows[i][2], rows[i][3], ep * 10_000 + c0 + k) for k, i in enumerate(sel_idxs)]
            with mp.get_context("spawn").Pool(processes=min(n_cpu, len(tasks))) as pool:
                outs = pool.map(worker_sample_well_v3b, tasks)

            xs_c = np.concatenate([o[0] for o in outs], axis=0)
            tg_c = np.concatenate([o[1] for o in outs], axis=0)
            zm_c = np.concatenate([o[2] for o in outs], axis=0)
            inst_c = np.concatenate([o[3] for o in outs], axis=0)
            ov_c = np.concatenate([o[4] for o in outs], axis=0)
            hw_c = np.concatenate([o[5] for o in outs], axis=0)
            del outs

            perm = rng_aug.permutation(len(xs_c))
            xs_c, tg_c, zm_c, inst_c, ov_c, hw_c = (
                xs_c[perm], tg_c[perm], zm_c[perm], inst_c[perm], ov_c[perm], hw_c[perm]
            )

            raw_model.train()
            opt.zero_grad(set_to_none=True)
            accum_cnt = 0
            for s0 in range(0, len(xs_c), int(micro_batch)):
                s1 = min(len(xs_c), s0 + int(micro_batch))
                do_vf = bool(rng_aug.random() < 0.5)
                do_hf = bool(rng_aug.random() < 0.5)
                xb, tgb, zmb, instb, ovb = flip_active_crops_v3b_np(
                    xs_c[s0:s1], tg_c[s0:s1], zm_c[s0:s1], inst_c[s0:s1], ov_c[s0:s1], hw_c[s0:s1],
                    do_vflip=do_vf, do_hflip=do_hf,
                )
                x_t = torch.from_numpy(xb).to(device).permute(0, 3, 1, 2).float() * (1.0 / 255.0)
                tg_t = torch.from_numpy(tgb).to(device)
                zm_t = torch.from_numpy(zmb).to(device)
                inst_t = torch.from_numpy(instb.astype(np.int64)).to(device)
                ov_t = torch.from_numpy(ovb).to(device)

                freeze_body = global_step < int(freeze_v2_steps)
                for p in body_params:
                    p.requires_grad_(not freeze_body)

                ctx_cm = torch.autocast("cuda", dtype=torch.float16) if use_amp else torch.enable_grad()
                with ctx_cm:
                    logits_10, emb_12 = raw_model(x_t, return_emb=True)
                    loss_emb, emb_m = discriminative_embedding_loss_v3b(emb_12, inst_t, ov_t, zm_t[:, 0])
                    loss_v2 = zone_loss_v2(logits_10, tg_t, zm_t)
                    loss = (loss_emb + float(v2_aux_weight) * loss_v2) / float(grad_accum)

                scaler.scale(loss).backward()
                ep_losses.append(float(loss.detach().item()) * float(grad_accum))
                ep_emb_losses.append(float(loss_emb.detach().item()))
                accum_cnt += 1

                if accum_cnt == int(grad_accum) or s1 == len(xs_c):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    global_step += 1
                    accum_cnt = 0

                    with torch.no_grad():
                        for p_ema, p_raw in zip(ema_model.parameters(), raw_model.parameters()):
                            p_ema.mul_(EMA_DECAY).add_(p_raw.detach(), alpha=1.0 - EMA_DECAY)
                        for b_ema, b_raw in zip(ema_model.buffers(), raw_model.buffers()):
                            b_ema.copy_(b_raw)

            del xs_c, tg_c, zm_c, inst_c, ov_c, hw_c
            gc.collect()

            if should_checkpoint(
                global_step,
                last_save_step,
                time.time(),
                last_save_s,
                int(save_every_steps),
                float(save_every_min),
            ):
                _save_ckpt(ep, ci + 1, len(chunks), True)
                last_save_step, last_save_s = global_step, time.time()
                print(
                    f"[v3-B ckpt] mid-epoch save ep={ep} chunk={ci + 1}/{len(chunks)} step={global_step}",
                    flush=True,
                )

        ema_diff = compute_ema_vs_raw_max_diff(ema_model.state_dict(), raw_model.state_dict())
        ep_stat = {
            "epoch": ep + 1,
            "global_step": global_step,
            "mean_loss": float(np.mean(ep_losses)) if ep_losses else 0.0,
            "mean_emb_loss": float(np.mean(ep_emb_losses)) if ep_emb_losses else 0.0,
            "ema_vs_raw_max_diff": ema_diff,
            "elapsed_min": round((time.time() - t_ep) / 60.0, 2),
        }
        log_hist.append(ep_stat)
        print(
            f"[v3-B Epoch {ep + 1}/{epochs}] step={global_step} loss={ep_stat['mean_loss']:.4f} "
            f"emb_loss={ep_stat['mean_emb_loss']:.4f} ({ep_stat['elapsed_min']:.1f} min)",
            flush=True,
        )
        _save_ckpt(ep, len(chunks), len(chunks), False, write_epoch_file=True)
        last_save_step, last_save_s = global_step, time.time()
        (out_p / "v3b_train_log.json").write_text(json.dumps(log_hist, indent=2) + "\n", encoding="utf-8")

    final_p = out_p / FINAL_V3B_EMA_NAME
    atomic_torch_save({"model": ema_model.state_dict(), "v2_sha": v2_sha, "emb_dim": emb_dim}, final_p)
    (out_p / "v3b_train_log.json").write_text(json.dumps(log_hist, indent=2) + "\n", encoding="utf-8")
    print(f"Saved final v3-B EMA weights -> {final_p}", flush=True)
    return final_p


def main() -> None:
    ap = argparse.ArgumentParser(description="Train v3-B 12D Embedding Head on b01..b10")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--v2-weights", default="")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--wells-per-epoch", type=int, default=400)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-emb", type=float, default=1e-3)
    ap.add_argument("--lr-body", type=float, default=1e-4)
    ap.add_argument("--freeze-v2-steps", type=int, default=100)
    ap.add_argument("--v2-aux-weight", type=float, default=0.25)
    ap.add_argument("--resume", default="")
    ap.add_argument("--no-auto-resume", action="store_true")
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--save-every-steps", type=int, default=DEFAULT_SAVE_EVERY_STEPS)
    ap.add_argument("--save-every-min", type=float, default=DEFAULT_SAVE_EVERY_MIN)
    args = ap.parse_args()
    train_v3b_embedding(
        data_root=args.data_root,
        out_dir=args.out_dir,
        v2_weights=args.v2_weights or None,
        epochs=args.epochs,
        wells_per_epoch=args.wells_per_epoch,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        lr_emb=args.lr_emb,
        lr_body=args.lr_body,
        freeze_v2_steps=args.freeze_v2_steps,
        v2_aux_weight=args.v2_aux_weight,
        auto_resume=not args.no_auto_resume,
        resume_ckpt=args.resume,
        skip_sha_check=bool(args.skip_sha_check),
        save_every_steps=int(args.save_every_steps),
        save_every_min=float(args.save_every_min),
    )


if __name__ == "__main__":
    main()
