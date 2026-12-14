"""Step 0: 1-Bit / Palette / Grayscale Domain Fine-Tune of `v2` (`convnext_tiny.fb_in1k`, 10-ch).

Motivation (`Test 0` empirical finding):
  - `b01..b10` contains only 9.54% non-RGB TIFFs (252 `'1'`, 218 `'P'`, 7 `'L'`), whereas
    test images contain ~37.6% non-RGB scans.
  - Frozen `v2` (`c4987bd4`) drops from 96.75% (`RGB`) / 98.85% (`RGBA`) GT recall@0.45
    down to 88.73% on `'P'` (palette, narrow ~909px DPI) and 90.52% on `'1'` (1-bit B&W).

Strategy:
  - Strictly trains on `b01..b10` ONLY (`b11` and `b12` forbidden).
  - Initializes BOTH `net` and `ema_net` from frozen `convnext_tiny_v2_b01_b10_ema.pt`
    without modifying the source weights.
  - Oversamples real `'1'` (3x), `'P'` (3x), `'L'` (6x) wells alongside a rotating slice
    of `RGB`/`RGBA` wells (covering 100% of `b01..b10` RGB/RGBA across 3 epochs).
  - Applies 40% targeted synthetic domain augmentation (`1-bit`, `palette+lowDPI`, `gray`)
    to `RGB`/`RGBA` crops while keeping 60% of `RGB`/`RGBA` crops clean color (~31% of all
    crops) to guarantee zero regression on `RGB`/`RGBA`.
  - Uses exact `zone_loss_v2` (all 10 channels) and `torch.autocast("cuda", dtype=torch.float16)`
    + `GradScaler` + `clip_grad_norm_(2.0)` so Kaggle `2x T4` `fp16` inference stays overflow-free.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import json
import math
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path
import sys
import time
import zlib

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_a100_convnext_v2 import (
    BACKBONE,
    CROP_H,
    CROP_W,
    CROPS_PER_WELL,
    CURVE_CROPS,
    DEFAULT_BATCHES,
    HARD_CROPS,
    OUT_CHANNELS,
    WELL_CHUNK,
    _extract_hard_sample_points,
    _safe_randint,
    atomic_torch_save,
    build_convnext_v2_unet,
    build_crop_targets_v2_f16,
    compute_ema_vs_raw_max_diff,
    find,
    flip_active_crops_v2_np,
    log_reproducibility_manifest,
    resolve_resume_checkpoint,
    select_devices,
    sha256_file,
    split_parts,
    validate_train_batches,
    zone_loss_v2,
)

FINAL_FT_EMA_NAME = "convnext_tiny_v2_bilevel_ema.pt"


def _read_crops_from_well(
    img_path: str,
    width: int,
    height: int,
    boxes: list[tuple[int, int, int, int]],
) -> list[np.ndarray]:
    """Read `(x0, y0, ww, hh)` RGB uint8 crops from a TIFF with bit-exact PIL parity.

    Uses `tifffile + zarr` strip reading for plain 3/4-channel uint8 TIFFs so huge
    `65000 x 2000` wells never decode into RAM; uses a single open Pillow handle for
    compact `'1'`/`'P'`/`'L'` TIFFs.
    """
    try:
        import tifffile
        import zarr

        with tifffile.TiffFile(img_path) as tf:
            if len(tf.series) >= 1:
                ser = tf.series[0]
                shape = tuple(ser.shape)
                if (
                    len(shape) == 3
                    and shape[2] in (3, 4)
                    and shape[0] == int(height)
                    and shape[1] == int(width)
                    and str(ser.dtype) == "uint8"
                ):
                    store = ser.aszarr()
                    try:
                        arr = zarr.open(store, mode="r")
                        if hasattr(arr, "shape") and len(arr.shape) != 3:
                            arr = arr["0"]
                        out = []
                        for x0, y0, ww, hh in boxes:
                            c = np.ascontiguousarray(arr[y0:y0 + hh, x0:x0 + ww, :3])
                            if c.dtype != np.uint8 or c.shape != (hh, ww, 3):
                                raise ValueError("unexpected zarr slice shape")
                            out.append(c)
                        return out
                    finally:
                        close = getattr(store, "close", None)
                        if close is not None:
                            close()
    except Exception:
        pass

    with Image.open(img_path) as im:
        out = []
        for x0, y0, ww, hh in boxes:
            crop = np.asarray(im.crop((x0, y0, x0 + ww, y0 + hh)).convert("RGB"), dtype=np.uint8)
            out.append(np.ascontiguousarray(crop))
        return out


def augment_domain_crop_rgb(
    crop_rgb: np.ndarray,
    src_mode: str,
    rng: np.random.Generator,
    p_domain_aug: float = 0.40,
) -> tuple[np.ndarray, int]:
    """Apply realistic 1-bit / palette+low-DPI / grayscale domain augmentation to RGB/RGBA crops.

    Returns `(aug_rgb_u8, domain_tag)` where `domain_tag` is:
      0 = native/clean color (RGB/RGBA/P),
      1 = 1-bit bilevel (real `'1'` or synthetic 1-bit),
      2 = palette/quantized (real `'P'` or synthetic palette),
      3 = grayscale (real `'L'` or synthetic gray).
    """
    if src_mode == "1":
        return crop_rgb, 1
    if src_mode == "P":
        return crop_rgb, 2
    if src_mode == "L":
        return crop_rgb, 3

    if p_domain_aug <= 0.0 or rng.random() >= p_domain_aug:
        return crop_rgb, 0

    hh, ww = crop_rgb.shape[:2]
    u = float(rng.random())

    if u < 0.45:
        # Synthetic 1-bit bilevel scan: preserve colored curves as dark ink half the time
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        if rng.random() < 0.50:
            min_ch = crop_rgb.min(axis=2)
            base = ((gray.astype(np.uint16) + min_ch.astype(np.uint16)) >> 1).astype(np.uint8)
        else:
            base = gray

        mode_t = float(rng.random())
        if mode_t < 0.40:
            otsu_t, _ = cv2.threshold(base, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thr = int(np.clip(round(otsu_t + float(rng.uniform(-16.0, 16.0))), 110, 238))
            bw = np.where(base >= thr, np.uint8(255), np.uint8(0))
        elif mode_t < 0.75:
            thr = int(rng.integers(150, 226))
            bw = np.where(base >= thr, np.uint8(255), np.uint8(0))
        else:
            blk = int(rng.choice([21, 31, 41]))
            c_val = int(rng.integers(8, 22))
            bw = cv2.adaptiveThreshold(
                base, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk, c_val
            )

        morph_u = float(rng.random())
        if morph_u < 0.25:
            # Slightly thicker black ink (erode white background)
            bw = cv2.erode(bw, np.ones((2, 2), dtype=np.uint8), iterations=1)
        elif morph_u < 0.50:
            # Slightly thinner / broken black ink (dilate white background)
            bw = cv2.dilate(bw, np.ones((2, 2), dtype=np.uint8), iterations=1)

        if rng.random() < 0.20:
            # Subtle 1-bit scan speckle (~0.15% pixels)
            sp = rng.random((hh, ww))
            bw = bw.copy()
            bw[sp < 0.0008] = 0
            bw[sp > 0.9992] = 255

        out = np.repeat(bw[:, :, None], 3, axis=2)
        return np.ascontiguousarray(out), 1

    if u < 0.75:
        # Synthetic palette + optional low-DPI blocky rendering (matches narrow mode='P' logs)
        work = crop_rgb
        if rng.random() < 0.50 and hh >= 32 and ww >= 32:
            scale = float(rng.uniform(0.50, 0.78))
            sh = max(16, int(round(hh * scale)))
            sw = max(16, int(round(ww * scale)))
            small = cv2.resize(work, (sw, sh), interpolation=cv2.INTER_AREA)
            work = cv2.resize(small, (ww, hh), interpolation=cv2.INTER_NEAREST)
        n_col = int(rng.choice([12, 16, 20, 24, 32]))
        pal_im = Image.fromarray(work, mode="RGB").quantize(
            colors=n_col, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
        )
        out = np.asarray(pal_im.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(out), 2

    # Synthetic grayscale (`mode='L'`) with mild gamma/contrast variation
    if rng.random() < 0.65:
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    else:
        w3 = rng.dirichlet([1.5, 1.5, 1.5]).astype(np.float32)
        gray = (
            crop_rgb[:, :, 0].astype(np.float32) * w3[0]
            + crop_rgb[:, :, 1].astype(np.float32) * w3[1]
            + crop_rgb[:, :, 2].astype(np.float32) * w3[2]
        )
    gamma = float(rng.uniform(0.75, 1.35))
    gray = np.clip(((gray / 255.0) ** gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
    out = np.repeat(gray[:, :, None], 3, axis=2)
    return np.ascontiguousarray(out), 3


def worker_sample_well_v2_ft(args):
    """Sample 6 crops from a well with fast strip-reading and domain augmentation."""
    img_path, curves_str, zone_str, wid, src_mode, W_hint, H_hint, draw_seed, p_domain_aug = args
    rng = np.random.default_rng((zlib.crc32(wid.encode("utf-8")) + int(draw_seed) * 1_000_003) & 0xFFFFFFFF)

    W, H = int(W_hint), int(H_hint)
    if W <= 0 or H <= 0:
        with Image.open(img_path) as im:
            W, H = im.size

    parsed_curves = [split_parts(c) for c in json.loads(curves_str)]
    z_arr = np.asarray(json.loads(zone_str), dtype=np.float64)
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)

    all_pts = [p for parts in parsed_curves for p in parts]
    pts_cat = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 2))
    hard_pts = _extract_hard_sample_points(parsed_curves)

    boxes: list[tuple[int, int, int, int]] = []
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
        boxes.append((x0, y0, ww, hh))

    crops_rgb = _read_crops_from_well(img_path, W, H, boxes)

    xs = np.full((CROPS_PER_WELL, CROP_H, CROP_W, 4), 255, dtype=np.uint8)
    tg = np.zeros((CROPS_PER_WELL, OUT_CHANNELS, CROP_H, CROP_W), dtype=np.float16)
    zm = np.zeros((CROPS_PER_WELL, 3, CROP_H, CROP_W), dtype=np.uint8)
    hw = np.zeros((CROPS_PER_WELL, 2), dtype=np.int16)
    dtag = np.zeros((CROPS_PER_WELL,), dtype=np.uint8)
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)

    for k, ((x0, y0, ww, hh), crop_raw) in enumerate(zip(boxes, crops_rgb)):
        crop_aug, tag = augment_domain_crop_rgb(crop_raw, src_mode, rng, p_domain_aug=p_domain_aug)
        hw[k, 0] = hh
        hw[k, 1] = ww
        dtag[k] = tag
        xs[k, :hh, :ww, :3] = crop_aug
        xs[k, :, :ww, 3] = gx_lut[x0:x0 + ww][None, :]
        # Compute targets AFTER domain aug so `hard_neg_ink` matches exact visible ink/gridlines
        tg[k], zm[k] = build_crop_targets_v2_f16(crop_aug, parsed_curves, z_arr, x0, y0, hh, ww)

    return xs, tg, zm, hw, dtag


def build_stratified_epoch_schedule(
    train_jobs: list[tuple],
    epochs: int,
    mode_1_mult: int = 3,
    mode_p_mult: int = 3,
    mode_l_mult: int = 6,
    rgb_per_epoch: int = 1548,
    seed: int = 20261214,
) -> list[list[int]]:
    """Build deterministic mode-oversampled well index schedules for each epoch.

    Covers 100% of real `'1'`/`'P'`/`'L'` wells multiple times per epoch and cycles
    through all `RGB`/`RGBA` wells without replacement across epochs.
    """
    rng = np.random.default_rng(seed)
    idx_1 = [i for i, j in enumerate(train_jobs) if j[4] == "1"]
    idx_p = [i for i, j in enumerate(train_jobs) if j[4] == "P"]
    idx_l = [i for i, j in enumerate(train_jobs) if j[4] == "L"]
    idx_rgb = [i for i, j in enumerate(train_jobs) if j[4] not in ("1", "P", "L")]

    # Build a long rotating queue over all RGB/RGBA wells so every epoch sees fresh ones
    rgb_pool: list[int] = []
    target_rgb_total = max(1, rgb_per_epoch) * epochs
    while len(rgb_pool) < target_rgb_total and idx_rgb:
        perm = rng.permutation(idx_rgb).tolist()
        rgb_pool.extend(perm)

    schedules: list[list[int]] = []
    rgb_cursor = 0
    for _ in range(epochs):
        ep_list: list[int] = []
        ep_list.extend(idx_1 * max(1, mode_1_mult))
        ep_list.extend(idx_p * max(1, mode_p_mult))
        ep_list.extend(idx_l * max(1, mode_l_mult))
        if idx_rgb and rgb_per_epoch > 0:
            take = min(rgb_per_epoch, len(rgb_pool) - rgb_cursor)
            ep_list.extend(rgb_pool[rgb_cursor:rgb_cursor + take])
            rgb_cursor += take
        ep_arr = np.asarray(ep_list, dtype=np.int64)
        rng.shuffle(ep_arr)
        schedules.append(ep_arr.tolist())
    return schedules


def load_train_jobs_with_modes(
    data_root: str,
    batches: list[str],
    mode_manifest_path: str = "",
) -> list[tuple[str, str, str, str, str, int, int]]:
    """Discover `b01..b10` wells with cached or freshly-read `(mode, width, height)`."""
    manifest_wells: dict[str, dict] = {}
    if mode_manifest_path and Path(mode_manifest_path).is_file():
        raw = json.loads(Path(mode_manifest_path).read_text(encoding="utf-8"))
        manifest_wells = raw.get("wells", raw) if isinstance(raw, dict) else {}

    jobs: list[tuple[str, str, str, str, str, int, int]] = []
    for b_name in batches:
        csv_p = find(f"train_curves_{b_name}.csv", data_root)
        img_d = find(f"train_images_{b_name}", data_root)
        df_b = pd.read_csv(csv_p, dtype={"id": str})
        for r in df_b.itertuples(index=False):
            wid = str(r.id)
            p = os.path.join(img_d, f"{wid}.tif")
            if not os.path.isfile(p):
                continue
            info = manifest_wells.get(wid)
            if info is not None and "mode" in info and "w" in info and "h" in info:
                mode_s, w_i, h_i = str(info["mode"]), int(info["w"]), int(info["h"])
            else:
                with Image.open(p) as im:
                    mode_s = str(im.mode)
                    w_i, h_i = im.size
            jobs.append((p, r.curves, r.zone, wid, mode_s, w_i, h_i))
    return jobs


def compute_schedule_steps(
    schedules: list[list[int]],
    wells_per_epoch_cap: int,
    well_chunk: int,
    crops_per_well: int,
    micro_batch: int,
    grad_accum: int,
) -> tuple[int, list[int]]:
    per_ep = []
    for ep_list in schedules:
        n_w = len(ep_list) if wells_per_epoch_cap <= 0 else min(wells_per_epoch_cap, len(ep_list))
        steps_ep = 0
        for c0 in range(0, n_w, well_chunk):
            n_crops = min(well_chunk, n_w - c0) * crops_per_well
            n_micro = (n_crops + micro_batch - 1) // micro_batch
            steps_ep += (n_micro + grad_accum - 1) // grad_accum
        per_ep.append(max(1, steps_ep))
    return max(1, sum(per_ep)), per_ep


def run_finetune(args) -> Path:
    import torch

    batches = validate_train_batches(args.batches.split(","))
    dev0, gpu_ids, _, _, _ = select_devices(args.gpus)
    log_reproducibility_manifest(args, dev0, gpu_ids)

    init_w = Path(args.init_weights)
    if not init_w.is_file():
        raise FileNotFoundError(f"Init weights not found: {init_w}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if init_w.resolve().parent == out_dir.resolve():
        raise ValueError("Refusing to write fine-tune outputs into the frozen weights directory.")

    train_jobs = load_train_jobs_with_modes(args.data_root, batches, args.mode_manifest)
    if not train_jobs:
        raise RuntimeError(f"No training wells found for batches {batches}")

    mode_counts: dict[str, int] = {}
    for j in train_jobs:
        mode_counts[j[4]] = mode_counts.get(j[4], 0) + 1
    print(f"Loaded {len(train_jobs)} wells across {batches} | modes={mode_counts}", flush=True)

    schedules = build_stratified_epoch_schedule(
        train_jobs,
        epochs=args.epochs,
        mode_1_mult=args.mode_1_mult,
        mode_p_mult=args.mode_p_mult,
        mode_l_mult=args.mode_l_mult,
        rgb_per_epoch=args.rgb_per_epoch,
        seed=args.seed,
    )
    ep0_modes: dict[str, int] = {}
    for idx in schedules[0]:
        m = train_jobs[idx][4]
        ep0_modes[m] = ep0_modes.get(m, 0) + 1
    print(
        f"Stratified epoch-0 schedule: {len(schedules[0])} well-draws ({len(schedules[0])*CROPS_PER_WELL} crops/ep) "
        f"| real modes={ep0_modes} | p_domain_aug={args.p_domain_aug:.2f} on RGB/RGBA",
        flush=True,
    )

    micro_batch = int(args.micro_batch)
    grad_accum = int(args.grad_accum)
    well_chunk = int(args.well_chunk)
    total_steps, steps_per_ep = compute_schedule_steps(
        schedules, args.wells_per_epoch, well_chunk, CROPS_PER_WELL, micro_batch, grad_accum
    )

    torch.manual_seed(args.seed)
    if dev0 != "cpu":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(args.seed)

    net = build_convnext_v2_unet(pretrained=False).to(dev0)
    ck_init = torch.load(init_w, map_location="cpu", weights_only=False)
    init_sd = ck_init["model"] if (isinstance(ck_init, dict) and "model" in ck_init) else ck_init
    net.load_state_dict(init_sd, strict=True)
    del ck_init, init_sd

    ema_net = copy.deepcopy(net).eval()
    for pe in ema_net.parameters():
        pe.requires_grad_(False)

    enc_decay, enc_nodecay, head_decay, head_nodecay = [], [], [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = n.startswith("encoder.")
        is_dec = p.ndim >= 2
        if is_enc and is_dec:
            enc_decay.append(p)
        elif is_enc and not is_dec:
            enc_nodecay.append(p)
        elif not is_enc and is_dec:
            head_decay.append(p)
        else:
            head_nodecay.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": enc_decay, "lr": args.lr_enc, "weight_decay": 1e-2},
            {"params": enc_nodecay, "lr": args.lr_enc, "weight_decay": 0.0},
            {"params": head_decay, "lr": args.lr_head, "weight_decay": 1e-2},
            {"params": head_nodecay, "lr": args.lr_head, "weight_decay": 0.0},
        ]
    )

    warmup_steps = max(10, int(round(0.05 * total_steps)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev0 != "cpu"))

    ema_decay = float(args.ema_decay)
    sched_steps, start_epoch, start_chunk = 0, 0, 0
    last_ckpt = out_dir / "last.pt"
    ema_final_path = out_dir / FINAL_FT_EMA_NAME
    init_sha = sha256_file(init_w)

    resume_p, ckpt = resolve_resume_checkpoint(out_dir, explicit_resume=args.resume, auto_resume=args.auto_resume)
    if resume_p is not None and ckpt is not None:
        if int(ckpt["total_steps"]) != total_steps:
            raise ValueError(f"total_steps mismatch on resume: {ckpt['total_steps']} != {total_steps}")
        schedules = ckpt["schedules"]
        net.load_state_dict(ckpt["raw_model"])
        ema_net.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        sched_steps = int(ckpt["sched_steps"])
        start_epoch = int(ckpt["epoch"])
        start_chunk = int(ckpt["next_chunk"])
        rng.bit_generator.state = ckpt["np_rng_state"]
        torch.set_rng_state(ckpt["torch_rng_state"])
        if dev0 != "cpu" and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"], device=gpu_ids[0])
        print(
            f"Resumed v2 bilevel FT from {resume_p} -> ep={start_epoch}/{args.epochs}, "
            f"chunk={start_chunk}, step={sched_steps}/{total_steps}",
            flush=True,
        )
        del ckpt
    else:
        print(
            f"Initialized v2 bilevel FT from {init_w.name} (sha256={init_sha[:12]}) on {dev0} | "
            f"micro={micro_batch}, accum={grad_accum}, lr_enc={args.lr_enc:.1e}, lr_head={args.lr_head:.1e}, "
            f"ema={ema_decay}, total_steps={total_steps} ({steps_per_ep})",
            flush=True,
        )

    @torch.no_grad()
    def update_ema():
        for pe, p in zip(ema_net.parameters(), net.parameters()):
            pe.lerp_(p.detach(), 1.0 - ema_decay)
        for be, b in zip(ema_net.buffers(), net.buffers()):
            be.copy_(b)

    def _optimizer_step():
        nonlocal sched_steps
        scale_before = scaler.get_scale() if dev0 != "cpu" else 1.0
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        update_ema()
        if (dev0 == "cpu" or scaler.get_scale() >= scale_before) and (sched_steps < total_steps):
            sched.step()
            sched_steps += 1

    def _save_state(ckpt_path: Path, ep_val: int, next_ch_val: int):
        ema_sd = ema_net.state_dict()
        raw_sd = net.state_dict()
        atomic_torch_save(
            {
                "arch": BACKBONE,
                "version": "v2_bilevel_ft",
                "init_weights": str(init_w),
                "init_weights_sha256": init_sha,
                "out_channels": OUT_CHANNELS,
                "is_ema": True,
                "ema_decay": ema_decay,
                "ema_vs_raw_max_diff": compute_ema_vs_raw_max_diff(ema_sd, raw_sd),
                "epoch": ep_val,
                "next_chunk": next_ch_val,
                "sched_steps": sched_steps,
                "total_steps": total_steps,
                "seed": args.seed,
                "schedules": schedules,
                "model": ema_sd,
                "raw_model": raw_sd,
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "np_rng_state": rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(gpu_ids[0]) if dev0 != "cpu" else None,
            },
            ckpt_path,
        )

    cpu_pool = ThreadPoolExecutor(max_workers=args.num_workers)
    prefetch_exec = ThreadPoolExecutor(max_workers=1)

    def _fetch_chunk(sub_jobs):
        sampled = list(cpu_pool.map(worker_sample_well_v2_ft, sub_jobs))
        return (
            np.concatenate([s[0] for s in sampled], axis=0),
            np.concatenate([s[1] for s in sampled], axis=0),
            np.concatenate([s[2] for s in sampled], axis=0),
            np.concatenate([s[3] for s in sampled], axis=0),
            np.concatenate([s[4] for s in sampled], axis=0),
        )

    chunks_run_this_call = 0
    consec_nonfinite = 0
    t_run0 = time.time()

    try:
        for ep in range(start_epoch, args.epochs):
            net.train()
            ep_t0 = time.time()
            ep_list = schedules[ep]
            ep_n = len(ep_list) if args.wells_per_epoch <= 0 else min(args.wells_per_epoch, len(ep_list))
            order_w = ep_list[:ep_n]
            chunk_starts = list(range(0, len(order_w), well_chunk))
            ch0 = start_chunk if ep == start_epoch else 0

            def _jobs_for(c0: int):
                out_j = []
                for offset, idx in enumerate(order_w[c0:c0 + well_chunk]):
                    draw_seed = ep * 100_000 + c0 + offset + 1
                    out_j.append((*train_jobs[int(idx)], draw_seed, float(args.p_domain_aug)))
                return out_j

            ep_loss, ep_steps, wait_t, gpu_t = 0.0, 0, 0.0, 0.0
            tag_counts = np.zeros(4, dtype=np.int64)
            next_fut = prefetch_exec.submit(_fetch_chunk, _jobs_for(chunk_starts[ch0])) if ch0 < len(chunk_starts) else None

            for ch_idx in range(ch0, len(chunk_starts)):
                t_w0 = time.time()
                Xc, Tc, Zc, HWc, Dtc = next_fut.result()
                wait_t += time.time() - t_w0
                if ch_idx + 1 < len(chunk_starts):
                    next_fut = prefetch_exec.submit(_fetch_chunk, _jobs_for(chunk_starts[ch_idx + 1]))
                else:
                    next_fut = None

                tag_counts += np.bincount(Dtc, minlength=4)
                t_g0 = time.time()
                perm = rng.permutation(len(Xc))
                opt.zero_grad(set_to_none=True)
                accum_cnt = 0

                for s_idx in range(0, len(perm), micro_batch):
                    b_id = perm[s_idx:s_idx + micro_batch]
                    xb, tb, zb = flip_active_crops_v2_np(
                        Xc[b_id], Tc[b_id], Zc[b_id], HWc[b_id],
                        do_vflip=(rng.random() < 0.5),
                        do_hflip=(rng.random() < 0.5),
                    )
                    db = Dtc[b_id]
                    x = torch.from_numpy(xb).to(dev0, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                    tg = torch.from_numpy(tb).to(dev0, non_blocking=True)
                    zm = torch.from_numpy(zb).to(dev0, non_blocking=True)

                    # Apply RGB channel permutation + mild brightness/contrast ONLY to color/gray crops,
                    # preserving exact {0.0, 1.0} binary levels on 70% of 1-bit crops so train == test!
                    is_color = (db == 0) | (db == 2)
                    if is_color.any() and rng.random() < 0.5:
                        ch_perm = torch.tensor(rng.permutation(3), device=dev0, dtype=torch.long)
                        c_idx = torch.from_numpy(np.flatnonzero(is_color)).to(dev0)
                        x[c_idx, :3] = x[c_idx][:, ch_perm]

                    apply_bc = (db != 1) | (rng.random(len(db)) < 0.30)
                    if apply_bc.any():
                        bc_idx = torch.from_numpy(np.flatnonzero(apply_bc)).to(dev0)
                        alpha = 0.85 + 0.30 * torch.rand(len(bc_idx), 1, 1, 1, device=dev0)
                        beta = torch.empty(len(bc_idx), 1, 1, 1, device=dev0).uniform_(-0.08, 0.08)
                        x[bc_idx, :3] = (x[bc_idx, :3] * alpha + beta).clamp_(0.0, 1.0)

                    with torch.autocast("cuda", dtype=torch.float16, enabled=(dev0 != "cpu")):
                        loss = zone_loss_v2(net(x), tg, zm)
                    if not torch.isfinite(loss):
                        consec_nonfinite += 1
                        print(
                            f"  WARN: Non-finite loss #{consec_nonfinite} ({loss.item()}) at ep={ep+1} ch={ch_idx+1}",
                            flush=True,
                        )
                        if consec_nonfinite >= 8:
                            raise FloatingPointError(f"Repeated non-finite loss: {loss.item()}")
                        continue
                    consec_nonfinite = 0
                    ep_loss += float(loss.item())
                    ep_steps += 1
                    scaler.scale(loss / grad_accum).backward()
                    accum_cnt += 1
                    if accum_cnt == grad_accum:
                        _optimizer_step()
                        accum_cnt = 0
                if accum_cnt > 0:
                    _optimizer_step()

                gpu_t += time.time() - t_g0
                chunks_run_this_call += 1
                elapsed_ep = time.time() - ep_t0
                sec_per_chunk = elapsed_ep / max(1, (ch_idx - ch0) + 1)
                est_ep_min = (sec_per_chunk * len(chunk_starts)) / 60.0
                rem_chunks = (len(chunk_starts) - (ch_idx + 1)) + (args.epochs - (ep + 1)) * len(chunk_starts)
                if (ch_idx + 1) % args.log_every == 0 or (ch_idx + 1) == len(chunk_starts) or chunks_run_this_call == 1:
                    peak_gb = (torch.cuda.max_memory_allocated(dev0) / (1024.0 ** 3)) if dev0 != "cpu" else 0.0
                    tc_sum = max(1, int(tag_counts.sum()))
                    tc_pct = [round(100.0 * int(v) / tc_sum, 1) for v in tag_counts]
                    print(
                        f"  [Ep {ep+1}/{args.epochs} ch {ch_idx+1}/{len(chunk_starts)}] "
                        f"loss={ep_loss/max(1,ep_steps):.4f} lr={opt.param_groups[0]['lr']:.2e}/{opt.param_groups[2]['lr']:.2e} "
                        f"step={sched_steps}/{total_steps} wait={wait_t:.1f}s gpu={gpu_t:.1f}s "
                        f"vram={peak_gb:.2f}GB mix(rgb/1/P/L)={tc_pct} | "
                        f"est_ep={est_ep_min:.1f}m rem={(sec_per_chunk*rem_chunks)/60.0:.1f}m",
                        flush=True,
                    )
                del Xc, Tc, Zc, HWc, Dtc

                if args.stop_after_chunks > 0 and chunks_run_this_call >= args.stop_after_chunks:
                    if (ch_idx + 1) < len(chunk_starts):
                        _save_state(last_ckpt, ep, ch_idx + 1)
                        if next_fut is not None:
                            _ = next_fut.result()
                    else:
                        _save_state(last_ckpt, ep + 1, 0)
                    print(f"Stopped cleanly at --stop-after-chunks={args.stop_after_chunks}", flush=True)
                    return last_ckpt

                if args.save_every_chunks > 0 and (ch_idx + 1) % args.save_every_chunks == 0 and (ch_idx + 1) < len(chunk_starts):
                    _save_state(last_ckpt, ep, ch_idx + 1)
                    print(f"  [Checkpoint] Saved {last_ckpt} (ep={ep+1}, next_chunk={ch_idx+1})", flush=True)

            _save_state(last_ckpt, ep + 1, 0)
            ema_ep_path = out_dir / f"convnext_tiny_v2_bilevel_ema_ep{ep+1}.pt"
            ema_diff_val = compute_ema_vs_raw_max_diff(ema_net.state_dict(), net.state_dict())
            atomic_torch_save(
                {
                    "arch": BACKBONE,
                    "version": "v2_bilevel_ft",
                    "init_weights": str(init_w),
                    "init_weights_sha256": init_sha,
                    "out_channels": OUT_CHANNELS,
                    "is_ema": True,
                    "ema_vs_raw_max_diff": ema_diff_val,
                    "epoch": ep + 1,
                    "model": ema_net.state_dict(),
                },
                ema_ep_path,
            )
            print(
                f"Epoch {ep+1}/{args.epochs} DONE | loss={ep_loss/max(1,ep_steps):.4f} | "
                f"{(time.time()-ep_t0)/60.0:.1f} min | ema_diff={ema_diff_val:.5f} | saved {ema_ep_path.name}",
                flush=True,
            )
            gc.collect()

        ema_final_diff = compute_ema_vs_raw_max_diff(ema_net.state_dict(), net.state_dict())
        atomic_torch_save(
            {
                "arch": BACKBONE,
                "version": "v2_bilevel_ft",
                "init_weights": str(init_w),
                "init_weights_sha256": init_sha,
                "out_channels": OUT_CHANNELS,
                "is_ema": True,
                "ema_vs_raw_max_diff": ema_final_diff,
                "epoch": args.epochs,
                "model": ema_net.state_dict(),
            },
            ema_final_path,
        )
        print(
            f"=== V2 BILEVEL FT COMPLETE ({(time.time()-t_run0)/60.0:.1f} min) ===\n"
            f"Final EMA -> {ema_final_path} (sha256={sha256_file(ema_final_path)}, ema_diff={ema_final_diff:.5f})",
            flush=True,
        )
        return ema_final_path
    finally:
        prefetch_exec.shutdown(wait=True)
        cpu_pool.shutdown(wait=True)
        if dev0 != "cpu":
            torch.cuda.empty_cache()


def parse_args():
    ap = argparse.ArgumentParser(description="Step 0: 1-bit/palette/grayscale domain fine-tune of v2 convnext_tiny")
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--init-weights", default="/home/adamp/rogii_weights/convnext_tiny_v2_b01_b10_ema.pt")
    ap.add_argument("--out-dir", default="/home/adamp/rogii_runs/v2_bilevel_ft")
    ap.add_argument("--mode-manifest", default="/home/adamp/rogii_runs/b01_b10_tiff_modes.json")
    ap.add_argument("--batches", default=",".join(DEFAULT_BATCHES))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--mode-1-mult", type=int, default=3)
    ap.add_argument("--mode-p-mult", type=int, default=3)
    ap.add_argument("--mode-l-mult", type=int, default=6)
    ap.add_argument("--rgb-per-epoch", type=int, default=1548)
    ap.add_argument("--p-domain-aug", type=float, default=0.40)
    ap.add_argument("--wells-per-epoch", type=int, default=0)
    ap.add_argument("--well-chunk", type=int, default=WELL_CHUNK)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr-enc", type=float, default=1.0e-4)
    ap.add_argument("--lr-head", type=float, default=2.0e-4)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every-chunks", type=int, default=30)
    ap.add_argument("--stop-after-chunks", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--seed", type=int, default=20261214)
    return ap.parse_args()


if __name__ == "__main__":
    run_finetune(parse_args())
