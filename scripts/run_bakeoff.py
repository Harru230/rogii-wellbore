"""Unified 1-Hour Bake-Off Harness: Contender #1 (Click-to-Trace) vs Contender #2 (DenseFlux + 16D Emb).

Apples-to-apples comparison on:
  - Identical Step-0 upgraded `v2` 4-map cache (`[c10, valley, mult2, in_zone]`) on `E:`
  - Identical stratified `b01..b10` training pool (`2,400` windows, ~35% non-RGB `'1'/'P'/'L'` + crowded bias)
  - Identical 8-window overfit gate (`b01`)
  - Identical wall-clock budget (`--max-minutes 50`, `convnext_base.fb_in1k` [MIT], `bf16`, `grad_accum=4`)
  - Identical fixed `80` held-out `b11` evaluation windows (`configs/b11_standalone_eval_windows.json`)
    scored with unmodified `src/curve_pq.score_well(..., details=True)`.

Modes:
  - `build-cache`: precomputes compact `uint8` `v2` 4-map `.npz` caches for `b11_eval80` & `train_pool`
  - `oracle`: verifies decoder upper bound on the 8 overfit windows (`click2trace` or `denseflux`)
  - `overfit`: mandatory hard gate on 8 stratified real windows before any bake-off train
  - `train`: time-boxed (`--max-minutes`) training with atomic checkpoints + EMA + Trap-1 `v2` dropout
  - `eval`: evaluates checkpoint(s) on `b11_eval80`, reports overall/per-bucket/per-TIFF-mode `Curve-PQ`,
            and saves per-window predictions for direct `#1 + #2` Router/Ensemble evaluation
  - `compare`: compares saved `eval` reports from `#1` and `#2` (+ oracle/crowding router synergy).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timedelta
import gc
import json
import math
import os
import shutil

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
    DEFAULT_BATCHES,
    atomic_torch_save,
    build_convnext_v2_unet,
    find,
    sha256_file,
    split_parts,
    validate_train_batches,
)
from scripts.train_phase5_query_inst import _read_rgb_crop
from src.click_to_trace import (
    build_8ch_window_input,
    build_click_to_trace_net,
    click_to_trace_loss,
    compute_v2_4maps_window,
    infer_window_click_to_trace,
    pad_to_multiple,
    sample_training_prompts,
)
from src.curve_pq import score_well
from src.dense_flux_emb import (
    build_dense_flux_emb_net,
    build_dense_flux_emb_targets,
    decode_flux_emb_window,
    dense_flux_emb_loss,
)
from src.window_query_segmenter import (
    CONTEXT_PX,
    MASK_STRIDE,
    WINDOW_H,
    ScoringWindow,
    _normalize_metric_curves,
    build_window_instance_targets,
    decode_masks_to_curves,
    local_zone_rects,
    plan_scoring_windows,
)

DEFAULT_B11_WINDOWS_JSON = str(REPO_ROOT / "configs" / "b11_standalone_eval_windows.json")


def check_disk_guard(min_free_gb: float = 15.0, paths: tuple[str, ...] = ("/mnt/e", "/mnt/c")) -> dict[str, float]:
    """Ensure every mounted drive stays strictly above `min_free_gb` free space."""
    free_map: dict[str, float] = {}
    for p in paths:
        if os.path.exists(p):
            gb = shutil.disk_usage(p).free / (1024.0 ** 3)
            free_map[p] = round(gb, 2)
            if gb < float(min_free_gb):
                raise RuntimeError(
                    f"Disk guard triggered on {p}: {gb:.2f} GB free < {min_free_gb:.1f} GB minimum!"
                )
    return free_map


def parse_stop_hhmm_deadline(hhmm: str) -> float:
    """Return unix timestamp for next occurrence of local `HH:MM` (within 24h), or `inf` if empty."""
    s = str(hhmm or "").strip()
    if not s:
        return float("inf")
    hh, mm = [int(x) for x in s.split(":", 1)]
    now = datetime.now()
    tgt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if tgt <= now + timedelta(minutes=2):
        tgt = tgt + timedelta(days=1)
    return float(tgt.timestamp())


def _parse_zone(zone_str: Any, w: int, h: int) -> np.ndarray:
    if isinstance(zone_str, str) and zone_str.strip():
        z = np.asarray(json.loads(zone_str), dtype=np.float64)
        if z.ndim == 2 and len(z) > 0 and z.shape[1] == 4:
            return z
    return np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)


def _clip_gt_for_score_well(parsed_curves: list[list[np.ndarray]], win: ScoringWindow) -> list[list[np.ndarray]]:
    """Convert global parsed GT curves to window-local coordinates for `score_well`."""
    out = []
    for parts in parsed_curves:
        loc_parts = []
        for p in parts:
            a = np.asarray(p, dtype=np.float64)
            if a.ndim == 2 and len(a) >= 2:
                if float(a[:, 1].max()) < win.y_ctx0 - 16 or float(a[:, 1].min()) > win.y_ctx1 + 16:
                    continue
                b = a.copy()
                b[:, 1] -= float(win.y_ctx0)
                loc_parts.append(b)
        if loc_parts:
            out.append(loc_parts)
    return out


def _score_window_details(
    parsed_curves: list[list[np.ndarray]],
    pred_curves: list[list[Any]],
    z_arr: np.ndarray,
    win: ScoringWindow,
    width: int,
) -> tuple[float, int, int, int] | None:
    """Return `(pq, matched, missed, spurious)` using unmodified `src/curve_pq.score_well`."""
    gt_loc = _clip_gt_for_score_well(parsed_curves, win)
    z_loc = local_zone_rects(z_arr, win, width)
    if z_loc.size == 0:
        return None
    det = score_well(_normalize_metric_curves(gt_loc), _normalize_metric_curves(pred_curves), z_loc, details=True)
    if det is None:
        return None
    return float(det[0]), int(det[1]), int(det[2]), int(det[3])


def _cache_key(wid: str, y_score0: int) -> str:
    return f"{wid}_y{int(y_score0):06d}.npz"


def _load_or_compute_v2_4maps(
    cache_dir: Path | None,
    wid: str,
    win: ScoringWindow,
    rgb: np.ndarray,
    width: int,
    v2_model: Any,
    device: Any,
) -> np.ndarray:
    """Return `(4, H, W)` float32 `v2` maps from compact uint8 cache or live `v2_model`."""
    if cache_dir is not None:
        p = cache_dir / _cache_key(wid, win.y_score0)
        if p.is_file():
            with np.load(p) as z:
                arr = z["v2_u8"]
            if arr.shape == (4, rgb.shape[0], rgb.shape[1]):
                return arr.astype(np.float32) * (1.0 / 255.0)
    if v2_model is None:
        raise RuntimeError(f"Cache miss for {wid}@{win.y_score0} and no v2_model loaded")
    rel_u8 = np.rint(np.linspace(0.0, 255.0, max(2, width))).astype(np.uint8)
    maps = compute_v2_4maps_window(v2_model, rgb, rel_u8, device)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        p = cache_dir / _cache_key(wid, win.y_score0)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp.npz")
        u8 = np.clip(np.rint(maps * 255.0), 0.0, 255.0).astype(np.uint8)
        np.savez_compressed(tmp, v2_u8=u8)
        os.replace(tmp, p)
    return maps


def apply_flip_aug_c2t(
    x8: np.ndarray,
    gt_masks: np.ndarray,
    overlap: np.ndarray,
    valid_zone: np.ndarray,
    do_hflip: bool,
    do_vflip: bool,
):
    """Exact equivariant H/V flip for Click-to-Trace tensors (`x8` full-res, targets at `stride=4`)."""
    if do_hflip:
        x8 = np.ascontiguousarray(x8[:, :, ::-1])
        x8[3] = 1.0 - x8[3]
        gt_masks = np.ascontiguousarray(gt_masks[:, :, ::-1])
        overlap = np.ascontiguousarray(overlap[:, ::-1])
        valid_zone = np.ascontiguousarray(valid_zone[:, ::-1])
    if do_vflip:
        x8 = np.ascontiguousarray(x8[:, ::-1, :])
        gt_masks = np.ascontiguousarray(gt_masks[:, ::-1, :])
        overlap = np.ascontiguousarray(overlap[::-1, :])
        valid_zone = np.ascontiguousarray(valid_zone[::-1, :])
    return x8, gt_masks, overlap, valid_zone


def apply_flip_aug_denseflux(
    x8: np.ndarray,
    tg: dict[str, Any],
    do_hflip: bool,
    do_vflip: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact equivariant H/V flip for DenseFlux + 16D Emb (negating `flux_x` on H-flip, `flux_y` on V-flip!)."""
    out_tg = dict(tg)
    if do_hflip:
        x8 = np.ascontiguousarray(x8[:, :, ::-1])
        x8[3] = 1.0 - x8[3]
        for k in ("fg_gt", "flux_mask", "inst_id", "mult2_gt", "overlap_mask", "zone_mask", "hard_neg_ink"):
            out_tg[k] = np.ascontiguousarray(out_tg[k][:, ::-1])
        fg_fl = np.ascontiguousarray(out_tg["flux_gt"][:, :, ::-1]).copy()
        fg_fl[0] = -fg_fl[0]
        out_tg["flux_gt"] = fg_fl
    if do_vflip:
        x8 = np.ascontiguousarray(x8[:, ::-1, :])
        for k in ("fg_gt", "flux_mask", "inst_id", "mult2_gt", "overlap_mask", "zone_mask", "hard_neg_ink"):
            out_tg[k] = np.ascontiguousarray(out_tg[k][::-1, :])
        fg_fl = np.ascontiguousarray(out_tg["flux_gt"][:, ::-1, :]).copy()
        fg_fl[1] = -fg_fl[1]
        out_tg["flux_gt"] = fg_fl
    return x8, out_tg


def apply_v2_trap1_dropout(x8: np.ndarray, rng: np.random.Generator, p_drop: float = 0.25) -> np.ndarray:
    """Trap 1 mitigation: drop/degrade `v2` `[c10, valley, mult2]` channels so models never blindly copy `v2`."""
    if p_drop <= 0.0 or rng.random() >= p_drop:
        return x8
    x = x8.copy()
    u = float(rng.random())
    if u < 0.45:
        # Full dropout of v2 curve/valley/mult2 maps (keep RGB + rel_x + in_zone!)
        x[4:7] = 0.0
    else:
        # Multiplicative attenuation + mild noise (simulates partial v2 dropout on faint 1-bit scans)
        scale = float(rng.uniform(0.15, 0.65))
        x[4:7] = np.clip(x[4:7] * scale + rng.normal(0.0, 0.04, size=x[4:7].shape).astype(np.float32), 0.0, 1.0)
    return x


def build_stratified_train_pool(
    data_root: str,
    mode_manifest_path: str,
    pool_size: int = 2400,
    non_rgb_frac: float = 0.35,
    seed: int = 20261214,
) -> list[dict[str, Any]]:
    """Build deterministic stratified `b01..b10` window pool (`~35%` non-RGB `'1'/'P'/'L'`, `50%` crowded)."""
    batches = validate_train_batches(list(DEFAULT_BATCHES))
    mdata = json.loads(Path(mode_manifest_path).read_text(encoding="utf-8"))["wells"]

    non_rgb_cands: list[dict[str, Any]] = []
    rgb_crowded: list[dict[str, Any]] = []
    rgb_normal: list[dict[str, Any]] = []

    for b in batches:
        csv_p = find(f"train_curves_{b}.csv", data_root)
        img_d = find(f"train_images_{b}", data_root)
        df = pd.read_csv(csv_p, dtype={"id": str})
        for r in df.itertuples(index=False):
            wid = str(r.id)
            info = mdata.get(wid)
            if info is None:
                continue
            img_p = os.path.join(img_d, f"{wid}.tif")
            if not os.path.isfile(img_p):
                continue
            w, h, mode = int(info["w"]), int(info["h"]), str(info["mode"])
            if w > 3840:  # skip extreme outlier widths > 3840px in fast 1h bake-off
                continue
            z_arr = _parse_zone(r.zone, w, h)
            wins = plan_scoring_windows(h, z_arr, window_h=WINDOW_H, context=CONTEXT_PX)
            if not wins:
                continue
            # Estimate curve density cheaply from raw curve count in well
            n_curves_well = r.curves.count("[[")
            for win in wins:
                entry = {
                    "wid": wid,
                    "batch": b,
                    "mode": mode,
                    "path": img_p,
                    "w": w,
                    "h": h,
                    "y_score0": win.y_score0,
                    "y_score1": win.y_score1,
                    "y_ctx0": win.y_ctx0,
                    "y_ctx1": win.y_ctx1,
                    "n_curves_est": n_curves_well,
                }
                if mode in ("1", "P", "L"):
                    non_rgb_cands.append(entry)
                elif n_curves_well >= 5:
                    rgb_crowded.append(entry)
                else:
                    rgb_normal.append(entry)

    rng = np.random.default_rng(seed)
    n_non_rgb = min(len(non_rgb_cands), int(round(pool_size * non_rgb_frac)))
    rem = pool_size - n_non_rgb
    n_crowd = min(len(rgb_crowded), rem // 2)
    n_norm = min(len(rgb_normal), rem - n_crowd)

    def _sample(lst: list[dict], k: int) -> list[dict]:
        if k <= 0 or not lst:
            return []
        idx = rng.choice(len(lst), size=min(k, len(lst)), replace=False)
        return [lst[int(i)] for i in idx]

    pool = _sample(non_rgb_cands, n_non_rgb) + _sample(rgb_crowded, n_crowd) + _sample(rgb_normal, n_norm)
    rng.shuffle(pool)
    return pool


def load_b11_eval_windows(data_root: str, b11_json_path: str) -> list[dict[str, Any]]:
    """Load the exact fixed 80 held-out `b11` windows from `configs/b11_standalone_eval_windows.json`."""
    spec = json.loads(Path(b11_json_path).read_text(encoding="utf-8"))
    csv_p = find("train_curves_b11.csv", data_root)
    img_d = find("train_images_b11", data_root)
    df = pd.read_csv(csv_p, dtype={"id": str}).set_index("id")

    out: list[dict[str, Any]] = []
    for item in spec["windows"]:
        wid = str(item.get("well_id", item.get("wid")))
        row = df.loc[wid]
        img_p = os.path.join(img_d, f"{wid}.tif")
        with Image.open(img_p) as im:
            w, h = im.size
            mode = str(im.mode)
        y_s0 = int(item["y_score0"])
        y_s1 = int(item.get("y_score1", min(h, y_s0 + WINDOW_H)))
        y_c0 = int(item.get("y_ctx0", max(0, y_s0 - CONTEXT_PX)))
        y_c1 = int(item.get("y_ctx1", min(h, y_s1 + CONTEXT_PX)))
        out.append(
            {
                "wid": wid,
                "mode": mode,
                "path": img_p,
                "w": int(w),
                "h": int(h),
                "win": ScoringWindow(index=len(out), y_score0=y_s0, y_score1=y_s1, y_ctx0=y_c0, y_ctx1=y_c1),
                "parsed_curves": [split_parts(c) for c in json.loads(row["curves"])],
                "z_arr": _parse_zone(row["zone"], w, h),
            }
        )
    return out


def select_8_overfit_windows(data_root: str, mode_manifest_path: str, seed: int = 20261214) -> list[dict[str, Any]]:
    """Pick 8 diverse real `b01` windows (2 `'1'`, 2 `'P'`, 2 crowded RGB, 2 normal RGB) with GT curves."""
    mdata = json.loads(Path(mode_manifest_path).read_text(encoding="utf-8"))["wells"]
    csv_p = find("train_curves_b01.csv", data_root)
    img_d = find("train_images_b01", data_root)
    df = pd.read_csv(csv_p, dtype={"id": str})

    buckets: dict[str, list[dict[str, Any]]] = {"1": [], "P": [], "rgb_crowd": [], "rgb_norm": []}
    for r in df.itertuples(index=False):
        wid = str(r.id)
        info = mdata.get(wid)
        if info is None or int(info["w"]) > 2400:
            continue
        m = str(info["mode"])
        if m not in ("1", "P", "RGB", "RGBA"):
            continue
        img_p = os.path.join(img_d, f"{wid}.tif")
        w, h = int(info["w"]), int(info["h"])
        z_arr = _parse_zone(r.zone, w, h)
        wins = plan_scoring_windows(h, z_arr, window_h=WINDOW_H, context=CONTEXT_PX)
        if not wins:
            continue
        parsed = [split_parts(c) for c in json.loads(r.curves)]
        mid_win = wins[len(wins) // 2]
        tg = build_window_instance_targets(parsed, z_arr, mid_win, w, stride=MASK_STRIDE)
        nc = int(tg["n_curves"])
        if nc < 1 or nc > 20:
            continue
        rec = {
            "wid": wid,
            "mode": m,
            "path": img_p,
            "w": w,
            "h": h,
            "win": mid_win,
            "parsed_curves": parsed,
            "z_arr": z_arr,
            "n_curves": nc,
        }
        if m == "1" and len(buckets["1"]) < 2:
            buckets["1"].append(rec)
        elif m == "P" and len(buckets["P"]) < 2:
            buckets["P"].append(rec)
        elif m in ("RGB", "RGBA") and nc >= 5 and len(buckets["rgb_crowd"]) < 2:
            buckets["rgb_crowd"].append(rec)
        elif m in ("RGB", "RGBA") and 1 <= nc <= 3 and len(buckets["rgb_norm"]) < 2:
            buckets["rgb_norm"].append(rec)
        if all(len(v) >= 2 for v in buckets.values()):
            break
    return buckets["1"] + buckets["P"] + buckets["rgb_crowd"] + buckets["rgb_norm"]


def _load_v2_model(v2_weights: str, device: str):
    import torch

    ck = torch.load(v2_weights, map_location="cpu", weights_only=False)
    sd = ck["model"] if (isinstance(ck, dict) and "model" in ck) else ck
    net = build_convnext_v2_unet(pretrained=False).to(device).eval()
    net.load_state_dict(sd, strict=True)
    return net


def cmd_build_cache(args):
    """Precompute shared Step-0 upgraded `v2` 4-map caches on `E:` for `b11_eval80` & `train_pool`."""
    import torch

    free_info = check_disk_guard(args.min_free_gb)
    print(f"Disk guard OK: {free_info} (min={args.min_free_gb:.1f} GB)", flush=True)

    cache_root = Path(args.cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    v2_model = _load_v2_model(args.v2_weights, args.device)
    v2_sha = sha256_file(Path(args.v2_weights))

    # 1. b11_eval80 cache
    b11_dir = cache_root / "b11_eval80"
    b11_wins = load_b11_eval_windows(args.data_root, args.b11_windows_json)
    t0 = time.time()
    for i, item in enumerate(b11_wins):
        rgb = _read_rgb_crop(item["path"], item["win"].y_ctx0, item["win"].y_ctx1, item["w"])
        _ = _load_or_compute_v2_4maps(b11_dir, item["wid"], item["win"], rgb, item["w"], v2_model, args.device)
        if (i + 1) % 20 == 0 or (i + 1) == len(b11_wins):
            print(f"  [cache b11_eval80] {i+1}/{len(b11_wins)} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Stratified train_pool cache (supports expanding existing manifest up to --pool-size)
    pool_json = cache_root / "train_pool_manifest.json"
    if pool_json.is_file() and not args.rebuild_pool:
        existing = json.loads(pool_json.read_text(encoding="utf-8"))
        pool = list(existing["windows"])
        if len(pool) < args.pool_size:
            full_pool = build_stratified_train_pool(
                args.data_root, args.mode_manifest, pool_size=args.pool_size, non_rgb_frac=0.35, seed=args.seed
            )
            seen_keys = {(p["wid"], int(p["y_score0"])) for p in pool}
            for p in full_pool:
                k = (p["wid"], int(p["y_score0"]))
                if k not in seen_keys:
                    seen_keys.add(k)
                    pool.append(p)
                if len(pool) >= args.pool_size:
                    break
            mc: dict[str, int] = {}
            for p in pool:
                mc[p["mode"]] = mc.get(p["mode"], 0) + 1
            pool_json.write_text(
                json.dumps({"v2_weights": args.v2_weights, "v2_sha256": v2_sha, "mode_counts": mc, "windows": pool}, indent=2),
                encoding="utf-8",
            )
            print(f"Expanded train pool manifest -> {len(pool)} windows (modes={mc})", flush=True)
        else:
            print(f"Loaded existing train pool manifest ({len(pool)} windows) -> {pool_json}", flush=True)
    else:
        pool = build_stratified_train_pool(
            args.data_root, args.mode_manifest, pool_size=args.pool_size, non_rgb_frac=0.35, seed=args.seed
        )
        mc = {}
        for p in pool:
            mc[p["mode"]] = mc.get(p["mode"], 0) + 1
        pool_json.write_text(
            json.dumps({"v2_weights": args.v2_weights, "v2_sha256": v2_sha, "mode_counts": mc, "windows": pool}, indent=2),
            encoding="utf-8",
        )
        print(f"Created stratified train pool ({len(pool)} windows, modes={mc}) -> {pool_json}", flush=True)

    tr_dir = cache_root / "train_pool"
    t1 = time.time()
    n_new = 0
    for i, p in enumerate(pool):
        win = ScoringWindow(i, p["y_score0"], p["y_score1"], p["y_ctx0"], p["y_ctx1"])
        if (tr_dir / _cache_key(p["wid"], win.y_score0)).is_file():
            continue
        if n_new % 100 == 0:
            check_disk_guard(args.min_free_gb)
        rgb = _read_rgb_crop(p["path"], win.y_ctx0, win.y_ctx1, p["w"])
        _ = _load_or_compute_v2_4maps(tr_dir, p["wid"], win, rgb, p["w"], v2_model, args.device)
        n_new += 1
        if n_new % 100 == 0 or (i + 1) == len(pool):
            el = time.time() - t1
            rem = sum(1 for q in pool[i + 1:] if not (tr_dir / _cache_key(q["wid"], q["y_score0"])).is_file())
            eta = (el / max(1, n_new)) * rem / 60.0
            print(f"  [cache train_pool] {i+1}/{len(pool)} (new={n_new}, {el/60:.1f}m elapsed, eta={eta:.1f}m)", flush=True)

    del v2_model
    torch.cuda.empty_cache()
    print(f"=== BAKE-OFF CACHE READY at {cache_root} (v2 sha256={v2_sha[:12]}, free={check_disk_guard(args.min_free_gb)}) ===", flush=True)


def cmd_oracle(args):
    """Verify real-data decoder upper bound on the 8 stratified `b01` windows."""
    wins = select_8_overfit_windows(args.data_root, args.mode_manifest, seed=args.seed)
    v2_model = _load_v2_model(args.v2_weights, args.device)
    pqs = []
    for item in wins:
        win = item["win"]
        rgb = _read_rgb_crop(item["path"], win.y_ctx0, win.y_ctx1, item["w"])
        v2_4 = _load_or_compute_v2_4maps(None, item["wid"], win, rgb, item["w"], v2_model, args.device)
        if args.arch == "click2trace":
            tg = build_window_instance_targets(item["parsed_curves"], item["z_arr"], win, item["w"], stride=MASK_STRIDE)
            pred = decode_masks_to_curves(
                [m > 0.5 for m in tg["masks"]], v2_4[0], mask_stride=MASK_STRIDE, mask_thr=0.5, tau=2.5, min_prob=0.18
            )
        else:
            tg = build_dense_flux_emb_targets(item["parsed_curves"], item["z_arr"], win, item["w"], rgb)
            fg = tg["fg_gt"].astype(np.float32)
            flux = tg["flux_gt"].astype(np.float32)
            h2, w2 = fg.shape
            emb = np.zeros((16, h2, w2), dtype=np.float32)
            rng = np.random.default_rng(7)
            k_n = max(1, tg["n_curves"])
            # Random well-separated unit vectors on S^15 (or basis vectors when <=16)
            vecs = np.eye(16, dtype=np.float32) if k_n <= 16 else rng.normal(size=(k_n, 16)).astype(np.float32)
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
            for k in range(tg["n_curves"]):
                emb[:, tg["inst_id"] == (k + 1)] = vecs[k][:, None]
            pred = decode_flux_emb_window(fg, flux, emb, v2_4[0])
        det = _score_window_details(item["parsed_curves"], pred, item["z_arr"], win, item["w"])
        pq = det[0] if det is not None else 0.0
        pqs.append(pq)
        print(f"  [oracle {args.arch}] {item['wid']}@{win.y_score0} mode={item['mode']} gt={item['n_curves']} pred={len(pred)} PQ={pq:.4f}", flush=True)
    print(f"=== ORACLE MEAN PQ ({args.arch}, n={len(pqs)}): {float(np.mean(pqs)):.4f} ===", flush=True)


def _eval_model_on_windows(args, model, items: list[dict[str, Any]], cache_dir: Path | None, v2_model: Any, tag: str) -> dict[str, Any]:
    import torch

    model.eval()
    rows = []
    t0 = time.time()
    for item in items:
        win = item["win"]
        rgb = _read_rgb_crop(item["path"], win.y_ctx0, win.y_ctx1, item["w"])
        v2_4 = _load_or_compute_v2_4maps(cache_dir, item["wid"], win, rgb, item["w"], v2_model, args.device)
        x8 = build_8ch_window_input(rgb, v2_4)

        if args.arch == "click2trace":
            pred, info = infer_window_click_to_trace(
                model, x8, v2_4[0], win, args.device, valid_thr=args.valid_thr, mask_thr=args.mask_thr
            )
        else:
            x_pad, oh, ow = pad_to_multiple(x8, multiple=32, pad_val=0.0)
            h2, w2 = int(math.ceil(oh / 2)), int(math.ceil(ow / 2))
            x_t = torch.from_numpy(x_pad[None]).to(args.device, dtype=torch.float32)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                out = model(x_t)
            fg_p = torch.sigmoid(out["fg_logit"][0, 0, :h2, :w2].float()).cpu().numpy()
            flux = out["flux_xy"][0, :, :h2, :w2].float().cpu().numpy()
            emb = out["emb_16"][0, :, :h2, :w2].float().cpu().numpy()
            pred = decode_flux_emb_window(fg_p, flux, emb, v2_4[0])
            info = {"n_curves": len(pred)}

        det = _score_window_details(item["parsed_curves"], pred, item["z_arr"], win, item["w"])
        if det is None:
            continue
        pq, matched, missed, spur = det
        n_gt = matched + missed
        rows.append(
            {
                "wid": item["wid"],
                "y_score0": win.y_score0,
                "mode": item["mode"],
                "pq": pq,
                "matched": matched,
                "missed": missed,
                "spur": spur,
                "n_gt": n_gt,
                "n_pred": len(pred),
            }
        )

    pqs = [r["pq"] for r in rows]
    mean_pq = float(np.mean(pqs)) if pqs else 0.0
    med_pq = float(np.median(pqs)) if pqs else 0.0
    pq0 = sum(1 for v in pqs if v <= 1e-9)
    spur_w = float(np.mean([r["spur"] for r in rows])) if rows else 0.0
    miss_w = float(np.mean([r["missed"] for r in rows])) if rows else 0.0

    buckets = {}
    for b_lbl, fn in (
        ("gt_1_2", lambda r: 1 <= r["n_gt"] <= 2),
        ("gt_3_5", lambda r: 3 <= r["n_gt"] <= 5),
        ("gt_6p", lambda r: r["n_gt"] >= 6),
    ):
        sub = [r["pq"] for r in rows if fn(r)]
        buckets[b_lbl] = {"n": len(sub), "pq": round(float(np.mean(sub)), 4) if sub else None}

    by_mode = {}
    for m in ("RGBA", "RGB", "P", "1", "L"):
        sub = [r["pq"] for r in rows if r["mode"] == m]
        if sub:
            by_mode[m] = {"n": len(sub), "pq": round(float(np.mean(sub)), 4)}

    rep = {
        "tag": tag,
        "arch": args.arch,
        "n_windows": len(rows),
        "elapsed_s": round(time.time() - t0, 1),
        "mean_pq": round(mean_pq, 4),
        "median_pq": round(med_pq, 4),
        "pq0": int(pq0),
        "spur_per_win": round(spur_w, 3),
        "miss_per_win": round(miss_w, 3),
        "buckets": buckets,
        "by_mode": by_mode,
        "windows": rows,
    }
    print(
        f"[{tag}] n={len(rows)} mean_pq={mean_pq:.4f} med={med_pq:.4f} pq0={pq0} "
        f"spur/w={spur_w:.2f} miss/w={miss_w:.2f} ({rep['elapsed_s']}s)\n"
        f"  buckets={buckets}\n  by_mode={by_mode}",
        flush=True,
    )
    return rep


def _build_model_and_opt(args, total_steps: int):
    import torch

    if args.arch == "click2trace":
        net = build_click_to_trace_net(
            backbone=args.backbone, pretrained=True, grad_checkpointing=True
        ).to(args.device)
    else:
        net = build_dense_flux_emb_net(
            backbone=args.backbone, pretrained=True, emb_dim=16, grad_checkpointing=True
        ).to(args.device)

    enc_d, enc_nd, dec_d, dec_nd = [], [], [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = n.startswith("encoder.")
        is_d = p.ndim >= 2
        if is_enc and is_d:
            enc_d.append(p)
        elif is_enc and not is_d:
            enc_nd.append(p)
        elif not is_enc and is_d:
            dec_d.append(p)
        else:
            dec_nd.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": enc_d, "lr": args.lr_enc, "weight_decay": 1e-2},
            {"params": enc_nd, "lr": args.lr_enc, "weight_decay": 0.0},
            {"params": dec_d, "lr": args.lr_dec, "weight_decay": 1e-2},
            {"params": dec_nd, "lr": args.lr_dec, "weight_decay": 0.0},
        ]
    )
    warm = max(5, int(round(0.05 * total_steps)))

    def _lr_lam(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(max(1, warm))
        prog = min(1.0, max(0.0, float(step - warm) / float(max(1, total_steps - warm))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lam)
    return net, opt, sched


def _train_step_one_window(
    args,
    net,
    x8: np.ndarray,
    parsed_curves: list[list[np.ndarray]],
    z_arr: np.ndarray,
    win: ScoringWindow,
    width: int,
    rgb: np.ndarray,
    src_mode: str,
    rng: np.random.Generator,
    augment: bool,
):
    import torch

    do_h = augment and (rng.random() < 0.5)
    do_v = augment and (rng.random() < 0.5)

    if augment:
        if src_mode not in ("1", "L") and rng.random() < 0.40:
            perm = rng.permutation(3)
            x8 = x8.copy()
            x8[:3] = x8[perm]
        x8 = apply_v2_trap1_dropout(x8, rng, p_drop=args.p_v2_drop)

    use_amp = args.device.startswith("cuda") and torch.cuda.is_available()

    if args.arch == "click2trace":
        tg = build_window_instance_targets(parsed_curves, z_arr, win, width, stride=MASK_STRIDE)
        gt_m = tg["masks"].astype(np.float32)
        ov = tg["overlap"].astype(np.float32)
        vz = tg["valid"].astype(np.float32)
        x8, gt_m, ov, vz = apply_flip_aug_c2t(x8, gt_m, ov, vz, do_h, do_v)

        h4, w4 = vz.shape
        b0, b1 = tg["score_band"]
        if do_v:
            b0, b1 = max(0, h4 - b1), min(h4, h4 - b0)
        v2_c10_s4 = cv2.resize(x8[4], (w4, h4), interpolation=cv2.INTER_AREA)
        rgb_u8 = np.clip(np.rint(x8[:3].transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        rgb_s4 = cv2.resize(rgb_u8, (w4, h4), interpolation=cv2.INTER_AREA)

        ps = sample_training_prompts(
            gt_m, ov, vz, (b0, b1), v2_c10_s4, rgb_s4, rng, max_pos=args.max_pos_prompts, n_neg=args.n_neg_prompts
        )
        all_u = (gt_m.max(axis=0) > 0.5).astype(np.float32) if len(gt_m) > 0 else np.zeros((h4, w4), dtype=np.float32)

        x_pad, _, _ = pad_to_multiple(x8, multiple=32, pad_val=0.0)
        x_t = torch.from_numpy(x_pad[None]).to(args.device, dtype=torch.float32)
        pts_t = torch.from_numpy(ps["prompt_xy"]).to(args.device, dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = net(x_t, pts_t)
            loss, met = click_to_trace_loss(
                out,
                torch.from_numpy(ps["gt_masks"]).to(args.device),
                torch.from_numpy(ps["gt_valid"]).to(args.device),
                torch.from_numpy(all_u).to(args.device),
                torch.from_numpy(ov).to(args.device),
                torch.from_numpy(vz).to(args.device),
            )
        return loss, met

    # DenseFlux + 16D Embedding
    tg = build_dense_flux_emb_targets(parsed_curves, z_arr, win, width, rgb)
    x8, tg = apply_flip_aug_denseflux(x8, tg, do_h, do_v)
    x_pad, _, _ = pad_to_multiple(x8, multiple=32, pad_val=0.0)
    x_t = torch.from_numpy(x_pad[None]).to(args.device, dtype=torch.float32)
    tg_t = {k: torch.from_numpy(v).to(args.device) for k, v in tg.items() if isinstance(v, np.ndarray)}

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        out = net(x_t)
        loss, met = dense_flux_emb_loss(out, tg_t)
    return loss, met


def cmd_overfit(args):
    """Mandatory hard overfit gate on 8 diverse real `b01` windows (augmentations OFF)."""
    import torch

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    wins = select_8_overfit_windows(args.data_root, args.mode_manifest, seed=args.seed)
    v2_model = _load_v2_model(args.v2_weights, args.device)

    # Preload 8 windows into RAM so overfit runs at max GPU speed (~3-4 min)
    preloaded = []
    for item in wins:
        win = item["win"]
        rgb = _read_rgb_crop(item["path"], win.y_ctx0, win.y_ctx1, item["w"])
        v2_4 = _load_or_compute_v2_4maps(None, item["wid"], win, rgb, item["w"], v2_model, args.device)
        x8 = build_8ch_window_input(rgb, v2_4)
        preloaded.append((item, rgb, v2_4, x8))
    del v2_model
    torch.cuda.empty_cache()

    net, opt, sched = _build_model_and_opt(args, total_steps=args.overfit_steps)
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    losses = []

    for step in range(1, args.overfit_steps + 1):
        net.train()
        item, rgb, _, x8 = preloaded[(step - 1) % len(preloaded)]
        loss, met = _train_step_one_window(
            args, net, x8, item["parsed_curves"], item["z_arr"], item["win"], item["w"], rgb, item["mode"], rng, augment=False
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        losses.append(met["loss"])

        if step % 40 == 0 or step == args.overfit_steps:
            vram = torch.cuda.max_memory_allocated(args.device) / (1024.0 ** 3) if args.device.startswith("cuda") else 0.0
            print(
                f"  [overfit {args.arch} step {step}/{args.overfit_steps}] "
                f"loss={np.mean(losses[-40:]):.4f} last={met} vram={vram:.2f}GB ({(time.time()-t0)/60:.1f}m)",
                flush=True,
            )

    # Evaluate on the 8 windows directly from preloaded v2_4 maps
    net.eval()
    pqs = []
    for item, rgb, v2_4, x8 in preloaded:
        win = item["win"]
        if args.arch == "click2trace":
            pred, info = infer_window_click_to_trace(net, x8, v2_4[0], win, args.device, valid_thr=args.valid_thr, mask_thr=args.mask_thr)
        else:
            x_pad, oh, ow = pad_to_multiple(x8, multiple=32, pad_val=0.0)
            h2, w2 = int(math.ceil(oh / 2)), int(math.ceil(ow / 2))
            x_t = torch.from_numpy(x_pad[None]).to(args.device, dtype=torch.float32)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                out = net(x_t)
            pred = decode_flux_emb_window(
                torch.sigmoid(out["fg_logit"][0, 0, :h2, :w2].float()).cpu().numpy(),
                out["flux_xy"][0, :, :h2, :w2].float().cpu().numpy(),
                out["emb_16"][0, :, :h2, :w2].float().cpu().numpy(),
                v2_4[0],
            )
            info = {"n_curves": len(pred)}
        det = _score_window_details(item["parsed_curves"], pred, item["z_arr"], win, item["w"])
        pq = det[0] if det is not None else 0.0
        pqs.append(pq)
        print(f"  [overfit eval {args.arch}] {item['wid']} mode={item['mode']} gt={item['n_curves']} pred={len(pred)} PQ={pq:.4f} info={info}", flush=True)
    mean_pq = float(np.mean(pqs))
    print(f"=== OVERFIT GATE ({args.arch}): mean_pq={mean_pq:.4f} in {(time.time()-t0)/60:.2f}m ===", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"overfit_{args.arch}.json").write_text(
        json.dumps({"arch": args.arch, "steps": args.overfit_steps, "mean_pq": round(mean_pq, 4), "pqs": pqs}, indent=2) + "\n"
    )


def cmd_train(args):
    """Time-boxed bake-off training over the shared Step-0 cached `train_pool`."""
    import torch

    cache_root = Path(args.cache_dir)
    pool_manifest = json.loads((cache_root / "train_pool_manifest.json").read_text(encoding="utf-8"))
    pool = pool_manifest["windows"]
    tr_cache_dir = cache_root / "train_pool"

    # Load curve/zone lookup for all wells in pool once
    needed_batches = sorted({p["batch"] for p in pool})
    validate_train_batches(needed_batches)
    well_meta: dict[str, tuple[list[list[np.ndarray]], np.ndarray]] = {}
    wh_by_wid = {p["wid"]: (p["w"], p["h"]) for p in pool}
    needed_wids = set(wh_by_wid.keys())
    for b in needed_batches:
        df = pd.read_csv(find(f"train_curves_{b}.csv", args.data_root), dtype={"id": str})
        for r in df.itertuples(index=False):
            wid = str(r.id)
            if wid in needed_wids:
                w_hint, h_hint = wh_by_wid[wid]
                well_meta[wid] = ([split_parts(c) for c in json.loads(r.curves)], _parse_zone(r.zone, w_hint, h_hint))
    print(f"Loaded curve metadata for {len(well_meta)} unique wells covering {len(pool)} pool windows.", flush=True)

    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
        # Keep cudnn.benchmark=False on variable-width well windows; otherwise cuDNN
        # re-autotunes on every new well width (~10s/win stall & 38GB VRAM bloat).
        torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(args.seed)

    total_opt_steps = max(1, (len(pool) * args.epochs) // max(1, args.grad_accum))
    net, opt, sched = _build_model_and_opt(args, total_steps=total_opt_steps)
    if args.init_weights and Path(args.init_weights).is_file():
        ck_i = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        sd_i = ck_i.get("raw_model", ck_i.get("model", ck_i))
        net.load_state_dict(sd_i, strict=True)
        print(f"Warm-started {args.arch} from {args.init_weights}", flush=True)
        del ck_i, sd_i
    ema_net = copy.deepcopy(net).eval()
    for pe in ema_net.parameters():
        pe.requires_grad_(False)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_disk_guard(args.min_free_gb)
    t_start = time.time()
    d_min = t_start + float(args.max_minutes) * 60.0 if args.max_minutes > 0 else float("inf")
    d_wall = parse_stop_hhmm_deadline(args.stop_at_hhmm)
    deadline = min(d_min, d_wall)
    if math.isfinite(deadline):
        print(f"Training deadline locked at {datetime.fromtimestamp(deadline).strftime('%Y-%m-%d %H:%M:%S')} ({(deadline-t_start)/60.0:.1f}m)", flush=True)

    global_step = 0
    win_seen = 0
    accum = 0
    oom_skips = 0
    last_save_t = t_start
    opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def _update_ema():
        d = float(args.ema_decay)
        for pe, p in zip(ema_net.parameters(), net.parameters()):
            pe.lerp_(p.detach(), 1.0 - d)
        for be, b in zip(ema_net.buffers(), net.buffers()):
            be.copy_(b)

    def _save_ckpts(tag: str = "last"):
        check_disk_guard(args.min_free_gb)
        atomic_torch_save(
            {
                "arch": args.arch,
                "backbone": args.backbone,
                "global_step": global_step,
                "win_seen": win_seen,
                "model": ema_net.state_dict(),
                "raw_model": net.state_dict(),
                "v2_sha256": pool_manifest.get("v2_sha256", ""),
            },
            out_dir / f"{args.arch}_{tag}.pt",
        )

    def _load_item(idx: int):
        p = pool[idx]
        win = ScoringWindow(idx, p["y_score0"], p["y_score1"], p["y_ctx0"], p["y_ctx1"])
        rgb = _read_rgb_crop(p["path"], win.y_ctx0, win.y_ctx1, p["w"])
        v2_4 = _load_or_compute_v2_4maps(tr_cache_dir, p["wid"], win, rgb, p["w"], None, args.device)
        x8 = build_8ch_window_input(rgb, v2_4)
        return p, win, rgb, x8

    prefetch = ThreadPoolExecutor(max_workers=2)
    stop_time = False
    try:
        for ep in range(args.epochs):
            if stop_time:
                break
            order = rng.permutation(len(pool)).tolist()
            ep_losses = []
            fut_q = [prefetch.submit(_load_item, idx) for idx in order[:2]]
            next_sub = 2
            for pos in range(len(order)):
                if time.time() >= deadline:
                    print(f"Reached training deadline cleanly at ep={ep+1} pos={pos} step={global_step}", flush=True)
                    stop_time = True
                    break
                p, win, rgb, x8 = fut_q.pop(0).result()
                if next_sub < len(order):
                    fut_q.append(prefetch.submit(_load_item, order[next_sub]))
                    next_sub += 1
                parsed_c, z_arr = well_meta[p["wid"]]

                net.train()
                try:
                    loss, met = _train_step_one_window(
                        args, net, x8, parsed_c, z_arr, win, p["w"], rgb, p["mode"], rng, augment=True
                    )
                    if not torch.isfinite(loss):
                        opt.zero_grad(set_to_none=True)
                        accum = 0
                        continue
                    (loss / float(args.grad_accum)).backward()
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        oom_skips += 1
                        opt.zero_grad(set_to_none=True)
                        accum = 0
                        torch.cuda.empty_cache()
                        continue
                    raise

                if p["w"] > 3072:
                    torch.cuda.empty_cache()

                ep_losses.append(met["loss"])
                win_seen += 1
                accum += 1
                if accum >= args.grad_accum:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    _update_ema()
                    sched.step()
                    global_step += 1
                    accum = 0

                if win_seen % 40 == 0:
                    vram = torch.cuda.max_memory_allocated(args.device) / (1024.0 ** 3) if args.device.startswith("cuda") else 0.0
                    el_m = (time.time() - t_start) / 60.0
                    s_per_w = (time.time() - t_start) / max(1, win_seen)
                    print(
                        f"  [{args.arch} ep={ep+1} w={win_seen} step={global_step}] "
                        f"loss={np.mean(ep_losses[-40:]):.4f} last={met} s/win={s_per_w:.2f} "
                        f"vram={vram:.2f}GB oom={oom_skips} el={el_m:.1f}m",
                        flush=True,
                    )

                if time.time() - last_save_t >= 840.0:  # <= 14 min atomic checkpoint
                    _save_ckpts("last")
                    last_save_t = time.time()

            _save_ckpts(f"ep{ep+1}")
    finally:
        prefetch.shutdown(wait=False)

    _save_ckpts("final")
    print(f"=== TRAIN DONE ({args.arch}): win_seen={win_seen} steps={global_step} elapsed={(time.time()-t_start)/60:.1f}m ===", flush=True)


def cmd_eval_test0(args):
    """Evaluate a `#1` or `#2` checkpoint across `b12-dev280` 4 TIFF modes (`RGBA/RGB/P/1`, holdout135 untouched)."""
    import torch
    from scripts.eval_v2_test0 import select_dev280_stratified_windows

    raw_wins = select_dev280_stratified_windows(args.data_root, wells_per_mode=18, windows_per_well=2, seed=args.seed)
    items = []
    for rw in raw_wins:
        h, w = int(rw["h"]), int(rw["w"])
        y_s0, y_s1 = int(rw["y0"]), int(rw["y1"])
        y_c0, y_c1 = max(0, y_s0 - CONTEXT_PX), min(h, y_s1 + CONTEXT_PX)
        items.append(
            {
                "wid": rw["wid"],
                "mode": rw["mode"],
                "path": rw["path"],
                "w": w,
                "h": h,
                "win": ScoringWindow(len(items), y_s0, y_s1, y_c0, y_c1),
                "parsed_curves": [split_parts(c) for c in rw["curves"]],
                "z_arr": rw["z_arr"],
            }
        )

    v2_model = _load_v2_model(args.v2_weights, args.device)
    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    if args.arch == "click2trace":
        net = build_click_to_trace_net(backbone=args.backbone, pretrained=False, grad_checkpointing=False).to(args.device)
    else:
        net = build_dense_flux_emb_net(backbone=args.backbone, pretrained=False, emb_dim=16, grad_checkpointing=False).to(args.device)

    key = "model" if ("model" in ck and not args.eval_raw_only) else "raw_model"
    net.load_state_dict(ck[key], strict=True)
    rep = _eval_model_on_windows(args, net, items, None, v2_model, f"{args.arch}_test0_{key}")
    out_p = Path(args.out_json) if args.out_json else (Path(args.weights).with_suffix(".test0_eval.json"))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Test 0 eval report -> {out_p}", flush=True)


def cmd_eval(args):
    """Evaluate `raw` and `ema` checkpoints on fixed `80` `b11` standalone windows."""
    import torch

    b11_wins = load_b11_eval_windows(args.data_root, args.b11_windows_json)
    b11_cache = Path(args.cache_dir) / "b11_eval80"
    ck = torch.load(args.weights, map_location="cpu", weights_only=False)

    if args.arch == "click2trace":
        net = build_click_to_trace_net(backbone=args.backbone, pretrained=False, grad_checkpointing=False).to(args.device)
    else:
        net = build_dense_flux_emb_net(backbone=args.backbone, pretrained=False, emb_dim=16, grad_checkpointing=False).to(args.device)

    reports = {}
    for key in ("model", "raw_model"):
        if key not in ck:
            continue
        net.load_state_dict(ck[key], strict=True)
        lbl = f"{args.arch}_{'ema' if key == 'model' else 'raw'}"
        reports[lbl] = _eval_model_on_windows(args, net, b11_wins, b11_cache, None, lbl)

    out_p = Path(args.out_json) if args.out_json else (Path(args.weights).with_suffix(".b11_eval.json"))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(f"Saved b11 eval report -> {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="1-Hour Bake-Off: Click-to-Trace (#1) vs DenseFlux+16D Emb (#2)")
    ap.add_argument("--mode", choices=["build-cache", "oracle", "overfit", "train", "eval", "eval-test0"], required=True)
    ap.add_argument("--arch", choices=["click2trace", "denseflux"], default="click2trace")
    ap.add_argument("--backbone", default="convnext_base.fb_in1k")
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--v2-weights", default="/home/adamp/rogii_runs/v2_bilevel_ft/convnext_tiny_v2_bilevel_ema.pt")
    ap.add_argument("--mode-manifest", default="/home/adamp/rogii_runs/b01_b10_tiff_modes.json")
    ap.add_argument("--b11-windows-json", default=DEFAULT_B11_WINDOWS_JSON)
    ap.add_argument("--cache-dir", default="/mnt/e/rogii_cache/bakeoff_v2_ft")
    ap.add_argument("--out-dir", default="/mnt/e/rogii_cache/bakeoff_runs")
    ap.add_argument("--init-weights", default="")
    ap.add_argument("--weights", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--eval-raw-only", action="store_true")
    ap.add_argument("--pool-size", type=int, default=2400)
    ap.add_argument("--rebuild-pool", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-minutes", type=float, default=50.0)
    ap.add_argument("--stop-at-hhmm", default="")
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--overfit-steps", type=int, default=280)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-enc", type=float, default=5.0e-5)
    ap.add_argument("--lr-dec", type=float, default=3.0e-4)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--p-v2-drop", type=float, default=0.25)
    ap.add_argument("--max-pos-prompts", type=int, default=8)
    ap.add_argument("--n-neg-prompts", type=int, default=4)
    ap.add_argument("--valid-thr", type=float, default=0.50)
    ap.add_argument("--mask-thr", type=float, default=0.45)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    if args.mode == "build-cache":
        cmd_build_cache(args)
    elif args.mode == "oracle":
        cmd_oracle(args)
    elif args.mode == "overfit":
        cmd_overfit(args)
    elif args.mode == "train":
        cmd_train(args)
    elif args.mode == "eval":
        cmd_eval(args)
    elif args.mode == "eval-test0":
        cmd_eval_test0(args)


if __name__ == "__main__":
    main()
