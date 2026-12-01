"""Colab A100 6-epoch 10-channel Multi-Task `convnext_tiny.fb_in1k` (`v2`) Training & Isolated `b12-dev280` Eval.

Strictly isolates training onto `b01..b10` (`b11` reserved for Ranker, `b12` held out; `holdout135` 100% locked).
Trains strictly under `torch.autocast("cuda", dtype=torch.float16)` + `GradScaler` + `clip_grad_norm_(2.0)` so
Kaggle `2x T4` `fp16` inference never hits `bf16` overflow.

10 output channels:
  ch[0] center_10   (sigma=0.95)
  ch[1] center_15   (sigma=1.50, logit-blendable with v1)
  ch[2] valley_sep  (9x9 multi-curve Voronoi saddle, 0 on isolated curves)
  ch[3] mult2_prob  (>=2 curve overlap probability)
  ch[4] in_zone_prob(unmasked plot-zone mask inside active crop)
  ch[5] jump_prob   (wrap/horizontal jump segment probability)
  ch[6:8] (ux_left_dn,  uy_left_dn)  (ordered downward macro tangent, smaller ux)
  ch[8:10](ux_right_dn, uy_right_dn) (ordered downward macro tangent, larger ux)
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import pickle
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None

BACKBONE = "convnext_tiny.fb_in1k"
V1_BACKBONE = "resnet34d"
OUT_CHANNELS = 10
CROP_H, CROP_W = 768, 1792
OVERLAP = 64
CORE_H, CORE_W = CROP_H - 2 * OVERLAP, CROP_W - 2 * OVERLAP  # 640, 1664
RAMP_PX = 2 * OVERLAP  # 128

DEFAULT_BATCHES = tuple(f"b{i:02d}" for i in range(1, 11))  # b01..b10 ONLY
FORBIDDEN_TRAIN_BATCHES = {"b11", "b12"}
CROPS_PER_WELL = 6
HARD_CROPS, CURVE_CROPS = 3, 2  # 3 hard + 2 curve + 1 full-canvas = 6
EPOCHS = 6
WELL_CHUNK = 16
LR = 6e-4
WEIGHT_DECAY = 1e-2
EMA_DECAY = 0.9985
SEED = 2026
SEEN80_LIMIT = 80
FRESH200_LIMIT = 200
FINAL_EMA_NAME = "convnext_tiny_v2_b01_b10_ema.pt"

MAX_CURVES, MAX_POINTS, INF = 300, 4_800_000, 1e6
EVAL_MASK_CONFIGS = [
    (0.45, 0.25),
    (0.55, 0.35),
    (0.60, 0.42),
    (0.65, 0.42),
]
EVAL_CAND_CONFS = [0.60, 0.68, 0.74, 0.80, 0.85]


def find(name: str, root: str) -> str:
    for dp, dns, fns in os.walk(root, followlinks=True):
        if name in dns or name in fns:
            return os.path.join(dp, name)
    raise FileNotFoundError(f"{name} not found under {root}")


def validate_train_batches(batches: list[str] | tuple[str, ...]) -> list[str]:
    cleaned = [b.strip().lower() for b in batches if b.strip()]
    if not cleaned:
        raise ValueError("No training batches specified.")
    bad = [b for b in cleaned if b in FORBIDDEN_TRAIN_BATCHES]
    if bad:
        raise ValueError(f"Forbidden training batch(es) {bad}: b11 is reserved for Ranker and b12 for OOF.")
    return cleaned


def split_b12_cohorts(sol_full: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic 3-way partition matching v1: seen80 + fresh200 = dev280; holdout135 untouched."""
    seen80 = sol_full.sample(min(SEEN80_LIMIT, len(sol_full)), random_state=seed).reset_index(drop=True)
    seen_ids = set(seen80["id"].astype(str))
    pool = sol_full[~sol_full["id"].astype(str).isin(seen_ids)]
    fresh200 = pool.sample(min(FRESH200_LIMIT, len(pool)), random_state=seed).reset_index(drop=True)
    dev280 = pd.concat([seen80, fresh200], ignore_index=True)
    dev_ids = set(dev280["id"].astype(str))
    holdout135 = sol_full[~sol_full["id"].astype(str).isin(dev_ids)].reset_index(drop=True)
    return seen80, fresh200, dev280, holdout135


def build_epoch_orders(n_wells: int, epochs: int, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n_wells) for _ in range(epochs)], axis=0).astype(np.int64)


def _copy_and_fsync(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as sfp, open(dst, "wb") as dfp:
        shutil.copyfileobj(sfp, dfp, length=4 * 1024 * 1024)
        dfp.flush()
        os.fsync(dfp.fileno())


def _atomic_write_bytes(data: bytes, path: Path) -> None:
    stage_tmp = Path(tempfile.gettempdir()) / f".rogii_v2_stage_{os.getpid()}_{threading.get_ident()}_{path.name}.tmp"
    dst_tmp = Path(f"{path}.tmp")
    try:
        stage_tmp.write_bytes(data)
        if stage_tmp.stat().st_size <= 0:
            raise RuntimeError(f"Empty staging file for {path}")
        _copy_and_fsync(stage_tmp, dst_tmp)
        os.replace(dst_tmp, path)
    finally:
        stage_tmp.unlink(missing_ok=True)
        dst_tmp.unlink(missing_ok=True)


def atomic_torch_save(payload: dict, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    stage_tmp = Path(tempfile.gettempdir()) / f".rogii_v2_stage_{os.getpid()}_{threading.get_ident()}_{path.name}.tmp"
    dst_tmp = Path(f"{path}.tmp")
    prev_tmp = path.with_name("last_prev.pt.tmp")
    try:
        torch.save(payload, stage_tmp)
        if not stage_tmp.is_file() or stage_tmp.stat().st_size <= 0:
            raise RuntimeError(f"Staging checkpoint empty or missing: {stage_tmp}")
        if path.name == "last.pt" and path.is_file() and path.stat().st_size > 0:
            try:
                _copy_and_fsync(path, prev_tmp)
                os.replace(prev_tmp, path.with_name("last_prev.pt"))
            except Exception:
                prev_tmp.unlink(missing_ok=True)
                raise
        _copy_and_fsync(stage_tmp, dst_tmp)
        os.replace(dst_tmp, path)
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        stage_tmp.unlink(missing_ok=True)
        dst_tmp.unlink(missing_ok=True)


def _epoch_ckpt_sort_key(p: Path) -> int:
    m = re.match(r"^epoch_(\d+)\.pt$", p.name)
    return int(m.group(1)) if m else -1


def resolve_resume_checkpoint(
    out_dir: Path,
    explicit_resume: str = "",
    auto_resume: bool = False,
) -> tuple[Path | None, dict | None]:
    import torch

    cands: list[Path] = []
    if explicit_resume:
        exp_p = Path(explicit_resume)
        cands.append(exp_p)
        if exp_p.name == "last.pt":
            cands.append(exp_p.with_name("last_prev.pt"))
            cands.extend(sorted(exp_p.parent.glob("epoch_*.pt"), key=_epoch_ckpt_sort_key, reverse=True))
    elif auto_resume:
        cands.append(out_dir / "last.pt")
        cands.append(out_dir / "last_prev.pt")
        cands.extend(sorted(out_dir.glob("epoch_*.pt"), key=_epoch_ckpt_sort_key, reverse=True))
    else:
        return None, None

    dedup: list[Path] = []
    seen: set[Path] = set()
    for c in cands:
        if c not in seen:
            seen.add(c)
            if c.is_file() and c.stat().st_size > 0:
                dedup.append(c)

    if not dedup:
        if explicit_resume:
            raise FileNotFoundError(f"Resume checkpoint not found or empty: {explicit_resume}")
        return None, None

    failures: list[tuple[Path, Exception]] = []
    for cand in dedup:
        try:
            ckpt = torch.load(cand, map_location="cpu", weights_only=False)
            if not isinstance(ckpt, dict) or "model" not in ckpt or "raw_model" not in ckpt:
                raise ValueError(f"Invalid checkpoint structure in {cand}")
            if failures:
                prev_err = "; ".join(f"{p.name}: {e}" for p, e in failures)
                print(f"WARN: Failed loading primary checkpoint ({prev_err}); fell back cleanly to {cand}", flush=True)
            return cand, ckpt
        except Exception as exc:
            failures.append((cand, exc))

    if explicit_resume:
        raise failures[0][1]
    prev_err = "; ".join(f"{p.name}: {e}" for p, e in failures)
    raise RuntimeError(f"All auto-resume checkpoint candidates in {out_dir} failed ({prev_err})")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def compute_ema_vs_raw_max_diff(ema_sd: dict, raw_sd: dict) -> float:
    max_diff = 0.0
    for k, v_ema in ema_sd.items():
        if k not in raw_sd:
            continue
        v_raw = raw_sd[k]
        if hasattr(v_ema, "is_floating_point"):
            if not v_ema.is_floating_point():
                continue
            d = float((v_ema.detach().float() - v_raw.detach().float()).abs().max().item())
        elif isinstance(v_ema, np.ndarray) and np.issubdtype(v_ema.dtype, np.floating):
            d = float(np.max(np.abs(v_ema.astype(np.float64) - v_raw.astype(np.float64))))
        else:
            continue
        if d > max_diff:
            max_diff = d
    return max_diff


def compute_nested_split_ids(
    ordered_wids: list[str],
    seen80_ids: list[str],
    fresh200_ids: list[str],
    eval_limit: int = 0,
) -> tuple[set[str], set[str]]:
    if eval_limit > 0:
        if len(ordered_wids) < 2:
            raise ValueError(f"Need at least 2 wells for nested split, got {len(ordered_wids)}")
        mid = max(1, len(ordered_wids) // 2)
        return set(ordered_wids[:mid]), set(ordered_wids[mid:])
    half_a = set(seen80_ids[:40]) | set(fresh200_ids[:100])
    half_b = set(ordered_wids) - half_a
    return half_a, half_b


def log_reproducibility_manifest(args, dev0: str, gpu_ids: list[int]) -> Path:
    import scipy
    import timm
    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]
    try:
        git_commit = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        git_dirty = bool(subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
    except Exception:
        git_commit, git_dirty = "unknown", None

    gpus_info = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus_info.append({"index": i, "name": p.name, "vram_gb": round(p.total_memory / (1024.0 ** 3), 2)})

    data_path = Path(args.data_root) if Path(args.data_root).exists() else repo_root
    disk_out_gb = shutil.disk_usage(out_dir).free / (1024.0 ** 3)
    disk_data_gb = shutil.disk_usage(data_path).free / (1024.0 ** 3)
    disk_tmp_gb = shutil.disk_usage("/tmp").free / (1024.0 ** 3)

    manifest = {
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "local_time": datetime.now().astimezone().isoformat(),
        "seed": int(args.seed),
        "backbone": BACKBONE,
        "out_channels": OUT_CHANNELS,
        "argv": sys.argv,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "timm": timm.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cv2": cv2.__version__,
            "PIL": Image.__version__,
            "pandas": pd.__version__,
        },
        "selected_dev0": dev0,
        "selected_gpu_ids": gpu_ids,
        "visible_gpus": gpus_info,
        "disk_free_gb": {
            "out_dir": round(disk_out_gb, 2),
            "data_root": round(disk_data_gb, 2),
            "tmp": round(disk_tmp_gb, 2),
        },
    }
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"=== V2 REPRO MANIFEST: {BACKBONE} ({OUT_CHANNELS}ch) | git={git_commit[:12]} | dev0={dev0} | free_out={disk_out_gb:.1f}GB ===", flush=True)
    if disk_out_gb < 6.0:
        raise RuntimeError(f"Insufficient disk space in {out_dir}: {disk_out_gb:.2f} GB free (need >= 6.0 GB).")
    if disk_tmp_gb < 3.0:
        raise RuntimeError(f"Insufficient disk space in /tmp: {disk_tmp_gb:.2f} GB free (need >= 3.0 GB).")
    return manifest_path


def select_devices(gpus_arg: str = "auto") -> tuple[str, list[int], int, int, int]:
    import torch

    if not torch.cuda.is_available():
        return "cpu", [], 2, 2, 4
    n_vis = torch.cuda.device_count()
    infos = []
    for i in range(n_vis):
        p = torch.cuda.get_device_properties(i)
        infos.append((i, p.name, p.total_memory / (1024.0 ** 3)))
    print("Visible CUDA GPUs: " + ", ".join(f"[{i}] {nm} ({gb:.1f} GB)" for i, nm, gb in infos), flush=True)
    if gpus_arg.strip().lower() == "auto":
        mems = [gb for _, _, gb in infos]
        if n_vis > 1 and min(mems) < 0.75 * max(mems):
            best_i = max(range(n_vis), key=lambda i: infos[i][2])
            sel = [best_i]
        else:
            sel = list(range(n_vis))
    else:
        sel = [int(x.strip()) for x in gpus_arg.split(",") if x.strip()]
    torch.cuda.set_device(sel[0])
    dev0 = f"cuda:{sel[0]}"
    if len(sel) == 1:
        vram_gb = infos[sel[0]][2]
        if vram_gb >= 32.0:
            micro_batch, grad_accum, tile_batch = 4, 1, 8
        else:
            micro_batch, grad_accum, tile_batch = 2, 2, 4
    else:
        micro_batch, grad_accum, tile_batch = 2 * len(sel), 1, 4
    return dev0, sel, micro_batch, grad_accum, tile_batch


def _safe_randint(rng, lo: int, hi: int) -> int:
    return int(lo) if hi <= lo else int(rng.integers(lo, hi))


def split_parts(c: list) -> list[np.ndarray]:
    parts, buf = [], []
    for pt in c:
        if pt is None:
            if len(buf) >= 2:
                parts.append(np.asarray(buf, dtype=np.float64))
            buf = []
        else:
            buf.append(pt)
    if len(buf) >= 2:
        parts.append(np.asarray(buf, dtype=np.float64))
    return parts


def _clip_seg_to_box(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    dx = bx - ax
    dy = by - ay
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, ax - xmin), (dx, xmax - ax), (-dy, ay - ymin), (dy, ymax - ay)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return None
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return None
                if t < t1:
                    t1 = t
    return (
        (int(round(ax + t0 * dx)), int(round(ay + t0 * dy))),
        (int(round(ax + t1 * dx)), int(round(ay + t1 * dy))),
    )


def build_crop_targets_v2_f16(
    img_crop: np.ndarray,
    parsed_curves: list[list[np.ndarray]],
    z_arr: np.ndarray,
    x0: int,
    y0: int,
    hh: int,
    ww: int,
    crop_w: int = CROP_W,
    crop_h: int = CROP_H,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast OpenCV 10-channel v2 target tensor `(10, H, W)` fp16 + `(3, H, W)` uint8 masks."""
    zone_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    for zx0, zy0, zx1, zy1 in z_arr:
        ix0, iy0 = max(0, int(np.floor(zx0 - x0))), max(0, int(np.floor(zy0 - y0)))
        ix1, iy1 = min(ww, int(np.ceil(zx1 - x0))), min(hh, int(np.ceil(zy1 - y0)))
        if ix1 > ix0 and iy1 > iy0:
            zone_mask[iy0:iy1, ix0:ix1] = 1

    active_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    active_mask[:hh, :ww] = 1

    raw_1px = np.zeros((crop_h, crop_w), dtype=np.uint8)
    jump_1px = np.zeros((crop_h, crop_w), dtype=np.uint8)
    curve_count_r3 = np.zeros((crop_h, crop_w), dtype=np.uint16)
    touched_j = np.zeros((crop_h, crop_w), dtype=np.uint8)
    curve_segs: list[tuple[int, list[tuple[tuple[int, int], tuple[int, int]]]]] = []
    tan_segs: list[tuple[float, float, tuple[int, int], tuple[int, int]]] = []

    x_lo, x_hi = float(x0) - 16.0, float(x0 + ww) + 16.0
    y_lo, y_hi = float(y0) - 16.0, float(y0 + hh) + 16.0
    bx_max, by_max = float(crop_w + 8), float(crop_h + 8)

    for c_idx, parts in enumerate(parsed_curves):
        cid1 = c_idx + 1
        touched_j.fill(0)
        c_clipped: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for part in parts:
            if (
                part[:, 0].max() < x_lo
                or part[:, 0].min() > x_hi
                or part[:, 1].max() < y_lo
                or part[:, 1].min() > y_hi
            ):
                continue
            p0, p1 = part[:-1], part[1:]
            in_box = (
                (np.maximum(p0[:, 1], p1[:, 1]) >= y_lo)
                & (np.minimum(p0[:, 1], p1[:, 1]) <= y_hi)
                & (np.maximum(p0[:, 0], p1[:, 0]) >= x_lo)
                & (np.minimum(p0[:, 0], p1[:, 0]) <= x_hi)
            )
            idxs = np.flatnonzero(in_box)
            if len(idxs) == 0:
                continue

            diffs = p1 - p0
            norms = np.hypot(diffs[:, 0], diffs[:, 1])
            s_arr = np.concatenate([[0.0], np.cumsum(norms)])
            s_tot = float(s_arr[-1])
            for s_idx in idxs.tolist():
                nrm = float(norms[s_idx])
                if nrm < 1e-6:
                    continue
                clipped = _clip_seg_to_box(
                    float(p0[s_idx, 0] - x0),
                    float(p0[s_idx, 1] - y0),
                    float(p1[s_idx, 0] - x0),
                    float(p1[s_idx, 1] - y0),
                    -8.0,
                    -8.0,
                    bx_max,
                    by_max,
                )
                if clipped is None:
                    continue
                pa, pb = clipped
                c_clipped.append((pa, pb))
                cv2.line(raw_1px, pa, pb, 1, thickness=1, lineType=cv2.LINE_8)
                cv2.line(touched_j, pa, pb, 1, thickness=5, lineType=cv2.LINE_8)

                dx_raw = float(diffs[s_idx, 0])
                dy_raw = float(diffs[s_idx, 1])
                if (abs(dx_raw) >= 120.0 and abs(dy_raw) <= 35.0) or (nrm >= 40.0 and abs(dx_raw) > 3.0 * abs(dy_raw)):
                    cv2.line(jump_1px, pa, pb, 1, thickness=1, lineType=cv2.LINE_8)

                # Dual macro (~12 px) downward unit tangent
                s_mid = 0.5 * float(s_arr[s_idx] + s_arr[s_idx + 1])
                s_a = max(0.0, s_mid - 6.0)
                s_b = min(s_tot, s_mid + 6.0)
                xa_m = float(np.interp(s_a, s_arr, part[:, 0]))
                ya_m = float(np.interp(s_a, s_arr, part[:, 1]))
                xb_m = float(np.interp(s_b, s_arr, part[:, 0]))
                yb_m = float(np.interp(s_b, s_arr, part[:, 1]))
                dx_m, dy_m = xb_m - xa_m, yb_m - ya_m
                L_m = math.hypot(dx_m, dy_m)
                if L_m > 1e-6:
                    if dy_m < 0.0:
                        dx_m, dy_m = -dx_m, -dy_m
                    uy_m = dy_m / L_m
                    if uy_m >= 0.08:
                        tan_segs.append((dx_m / L_m, uy_m, pa, pb))

        if c_clipped:
            curve_count_r3 += touched_j
            curve_segs.append((cid1, c_clipped))

    zf = zone_mask.astype(np.float32)
    if raw_1px.any():
        dc = cv2.distanceTransform(1 - raw_1px, cv2.DIST_L2, 5)
        c10 = (np.exp(-0.5 * (dc / 0.95) ** 2) * (dc <= 3.5 * 0.95)).astype(np.float32) * zf
        c15 = (np.exp(-0.5 * (dc / 1.50) ** 2) * (dc <= 3.5 * 1.50)).astype(np.float32) * zf
    else:
        dc = np.full((crop_h, crop_w), 1e4, dtype=np.float32)
        c10 = np.zeros((crop_h, crop_w), dtype=np.float32)
        c15 = np.zeros((crop_h, crop_w), dtype=np.float32)

    # Valley separation: 0 on any single isolated curve; high on 2-curve saddles <= 4 px L_inf apart
    if len(curve_segs) >= 2 and raw_1px.any():
        k_max = max(c_id for c_id, _ in curve_segs)
        lbl_first = np.zeros((crop_h, crop_w), dtype=np.uint16)
        lbl_last = np.zeros((crop_h, crop_w), dtype=np.uint16)
        for cid1, segs in curve_segs:
            for pa, pb in segs:
                cv2.line(lbl_last, pa, pb, int(cid1), thickness=1, lineType=cv2.LINE_8)
        for cid1, segs in reversed(curve_segs):
            for pa, pb in segs:
                cv2.line(lbl_first, pa, pb, int(cid1), thickness=1, lineType=cv2.LINE_8)
        k9 = np.ones((9, 9), dtype=np.uint8)
        lbl_hi = cv2.dilate(lbl_last, k9)
        inv_first = np.where(lbl_first > 0, (k_max + 1) - lbl_first, 0).astype(np.uint16)
        lbl_lo_inv = cv2.dilate(inv_first, k9)
        min_cid = (k_max + 1) - lbl_lo_inv
        multi_9x9 = (lbl_hi > 0) & (lbl_lo_inv > 0) & (lbl_hi != min_cid)
        valley_raw = (multi_9x9.astype(np.float32) * (1.0 - np.exp(-0.5 * (dc / 0.90) ** 2)) * (dc <= 4.5))
        valley_sep = np.clip(cv2.GaussianBlur(valley_raw, (3, 3), 0.7) * 1.25, 0.0, 1.0) * zf
    else:
        valley_sep = np.zeros((crop_h, crop_w), dtype=np.float32)

    js = (curve_count_r3 >= 2).astype(np.uint8)
    if js.any():
        dm = cv2.distanceTransform(1 - js, cv2.DIST_L2, 5)
        mult2_prob = (np.exp(-0.5 * (dm / 2.0) ** 2) * (dm <= 6.0)).astype(np.float32) * zf
    else:
        mult2_prob = np.zeros((crop_h, crop_w), dtype=np.float32)

    in_zone_prob = zf.copy()

    if jump_1px.any():
        dj = cv2.distanceTransform(1 - jump_1px, cv2.DIST_L2, 5)
        jump_prob = (np.exp(-0.5 * (dj / 2.0) ** 2) * (dj <= 6.0)).astype(np.float32) * zf
    else:
        jump_prob = np.zeros((crop_h, crop_w), dtype=np.float32)

    ux_l = np.zeros((crop_h, crop_w), dtype=np.float32)
    uy_l = np.zeros((crop_h, crop_w), dtype=np.float32)
    ux_r = np.zeros((crop_h, crop_w), dtype=np.float32)
    uy_r = np.zeros((crop_h, crop_w), dtype=np.float32)
    if tan_segs:
        for ux_v, uy_v, pa, pb in sorted(tan_segs, key=lambda s: -s[0]):
            cv2.line(ux_l, pa, pb, float(ux_v), thickness=3, lineType=cv2.LINE_8)
            cv2.line(uy_l, pa, pb, float(uy_v), thickness=3, lineType=cv2.LINE_8)
        for ux_v, uy_v, pa, pb in sorted(tan_segs, key=lambda s: s[0]):
            cv2.line(ux_r, pa, pb, float(ux_v), thickness=3, lineType=cv2.LINE_8)
            cv2.line(uy_r, pa, pb, float(uy_v), thickness=3, lineType=cv2.LINE_8)
        invalid_t = (curve_count_r3 == 0) | (curve_count_r3 >= 3) | (zone_mask == 0)
        ux_l[invalid_t] = 0.0
        uy_l[invalid_t] = 0.0
        ux_r[invalid_t] = 0.0
        uy_r[invalid_t] = 0.0

    # Hard-negative dark/colored ink mask inside plot zone away (> 5 px) from all GT curves
    hard_neg_ink = np.zeros((crop_h, crop_w), dtype=np.uint8)
    if hh > 0 and ww > 0:
        sub_img = img_crop[:hh, :ww]
        min_rgb = sub_img.min(axis=2)
        sat_rgb = sub_img.max(axis=2) - min_rgb
        ink_act = (min_rgb < 215) | (sat_rgb > 25)
        hard_neg_ink[:hh, :ww] = (ink_act & (zone_mask[:hh, :ww] > 0) & (dc[:hh, :ww] > 5.0)).astype(np.uint8)

    tg = np.stack(
        [c10, c15, valley_sep, mult2_prob, in_zone_prob, jump_prob, ux_l, uy_l, ux_r, uy_r],
        axis=0,
    ).astype(np.float16)
    zm = np.stack([zone_mask, hard_neg_ink, active_mask], axis=0).astype(np.uint8)
    return tg, zm


def _extract_hard_sample_points(parsed_curves: list[list[np.ndarray]]) -> np.ndarray:
    """Fast < 2 ms extraction of wrap midpoints & 8x8 multi-curve crossing/stem points."""
    hard: list[list[float]] = []
    bins: dict[tuple[int, int], int] = {}
    multi_bins: set[tuple[int, int]] = set()
    for cid, parts in enumerate(parsed_curves):
        c_tag = cid + 1
        for part in parts:
            if len(part) < 2:
                continue
            p0, p1 = part[:-1], part[1:]
            dx = p1[:, 0] - p0[:, 0]
            dy = p1[:, 1] - p0[:, 1]
            sl = np.hypot(dx, dy)
            is_j = ((np.abs(dx) >= 120.0) & (np.abs(dy) <= 35.0)) | ((sl >= 40.0) & (np.abs(dx) > 3.0 * np.abs(dy)))
            for idx in np.flatnonzero(is_j).tolist():
                hard.append([0.5 * float(p0[idx, 0] + p1[idx, 0]), 0.5 * float(p0[idx, 1] + p1[idx, 1])])
            stride = max(1, len(part) // 250)
            for pt in part[::stride]:
                key = (int(pt[0]) >> 3, int(pt[1]) >> 3)
                prev = bins.get(key)
                if prev is None:
                    bins[key] = c_tag
                elif prev != c_tag:
                    multi_bins.add(key)
                    hard.append([float(pt[0]), float(pt[1])])
    return np.asarray(hard, dtype=np.float64) if hard else np.zeros((0, 2), dtype=np.float64)


def worker_sample_well_v2(args):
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
            # 1 crop per well uniformly across the FULL unmasked [0..H, 0..W] canvas (headers/borders for in_zone_prob)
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
        tg[k], zm[k] = build_crop_targets_v2_f16(crop_rgb, parsed_curves, z_arr, x0, y0, hh, ww)
    del img
    return xs, tg, zm, hw


def flip_active_crops_v2_np(
    x_batch: np.ndarray,
    tg_batch: np.ndarray,
    zm_batch: np.ndarray,
    hw_batch: np.ndarray,
    do_vflip: bool = False,
    do_hflip: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact equivariant V/H flip on active [:hh, :ww] crop, keeping ordered downward `(u_left, u_right)` consistent."""
    x = np.array(x_batch, copy=True)
    tg = np.array(tg_batch, copy=True)
    zm = np.array(zm_batch, copy=True)
    if not do_vflip and not do_hflip:
        return x, tg, zm
    B, H, W = x.shape[:3]
    for i in range(B):
        hh = min(H, max(0, int(hw_batch[i, 0])))
        ww = min(W, max(0, int(hw_batch[i, 1])))
        if hh == 0 or ww == 0:
            continue
        if do_vflip:
            x[i, :hh, :ww, :3] = x[i, :hh, :ww, :3][::-1, :, :]
            tg[i, :, :hh, :ww] = tg[i, :, :hh, :ww][:, ::-1, :]
            zm[i, :, :hh, :ww] = zm[i, :, :hh, :ww][:, ::-1, :]
            # Downward reflection changes (ux, uy) -> (-ux, uy), reversing left/right ordering!
            l_tmp = tg[i, 6:8, :hh, :ww].copy()
            r_tmp = tg[i, 8:10, :hh, :ww].copy()
            tg[i, 6, :hh, :ww] = -r_tmp[0]
            tg[i, 7, :hh, :ww] = r_tmp[1]
            tg[i, 8, :hh, :ww] = -l_tmp[0]
            tg[i, 9, :hh, :ww] = l_tmp[1]
        if do_hflip:
            x[i, :hh, :ww, :3] = x[i, :hh, :ww, :3][:, ::-1, :]
            x[i, :, :ww, 3] = np.uint8(255) - x[i, :, :ww, 3][:, ::-1]
            tg[i, :, :hh, :ww] = tg[i, :, :hh, :ww][:, :, ::-1]
            zm[i, :, :hh, :ww] = zm[i, :, :hh, :ww][:, :, ::-1]
            # Horizontal reflection also changes (ux, uy) -> (-ux, uy) and swaps left/right!
            l_tmp = tg[i, 6:8, :hh, :ww].copy()
            r_tmp = tg[i, 8:10, :hh, :ww].copy()
            tg[i, 6, :hh, :ww] = -r_tmp[0]
            tg[i, 7, :hh, :ww] = r_tmp[1]
            tg[i, 8, :hh, :ww] = -l_tmp[0]
            tg[i, 9, :hh, :ww] = l_tmp[1]
    return x, tg, zm


def compute_total_optimizer_steps(
    n_train_wells: int,
    wells_per_epoch: int,
    epochs: int,
    well_chunk: int,
    crops_per_well: int,
    micro_batch: int,
    grad_accum: int,
    n_gpus: int = 1,
) -> tuple[int, int]:
    ep_n = n_train_wells if wells_per_epoch <= 0 else min(wells_per_epoch, n_train_wells)
    steps_per_ep = 0
    for c0 in range(0, ep_n, well_chunk):
        n_crops = min(well_chunk, ep_n - c0) * crops_per_well
        n_micro = 0
        for s_idx in range(0, n_crops, micro_batch):
            b_len = min(micro_batch, n_crops - s_idx)
            if n_gpus > 1 and b_len < n_gpus:
                continue
            n_micro += 1
        steps_per_ep += (n_micro + grad_accum - 1) // grad_accum
    return epochs * max(1, steps_per_ep), steps_per_ep


def build_convnext_v2_unet(pretrained: bool = True):
    """FullRes `convnext_tiny.fb_in1k` UNet with shallow BatchNorm+SiLU full-res stem and 10-ch head."""
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.skip = nn.Identity() if (in_ch == out_ch and stride == 1) else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)

        def forward(self, x):
            h = F.silu(self.bn1(self.conv1(x)), inplace=True)
            return F.silu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)

    class FullResConvNeXtV2UNet(nn.Module):
        def __init__(self, backbone: str = BACKBONE, is_pretrained: bool = True):
            super().__init__()
            self.encoder = timm.create_model(backbone, pretrained=is_pretrained, features_only=True, in_chans=3)
            enc_ch = self.encoder.feature_info.channels()  # [96, 192, 384, 768]
            self.stem_s1 = ResBlock(4, 32, stride=1)
            self.stem_s2 = ResBlock(32, 64, stride=2)
            dec_ch = (256, 160, 96)
            blocks, cur = [], enc_ch[-1]
            for k in range(len(enc_ch) - 2, -1, -1):
                out_c = dec_ch[min(len(dec_ch) - 1, len(enc_ch) - 2 - k)]
                blocks.append(ResBlock(cur + enc_ch[k], out_c))
                cur = out_c
            self.dec = nn.ModuleList(blocks)
            self.fuse_s2 = ResBlock(cur + 64, 64)
            self.fuse_s1 = ResBlock(64 + 32, 48)
            self.head = nn.Conv2d(48, OUT_CHANNELS, kernel_size=1)

        def forward(self, x4):
            rgb = x4[:, :3]
            s1 = self.stem_s1((x4 - 0.5) / 0.5)
            s2 = self.stem_s2(s1)
            mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            feats = [f.clamp(-1e4, 1e4) if f.dtype == torch.float16 else f for f in self.encoder((rgb - mean) / std)]
            h = feats[-1]
            for idx, blk in enumerate(self.dec):
                sk = feats[len(feats) - 2 - idx]
                h = blk(torch.cat([F.interpolate(h, size=sk.shape[-2:], mode="bilinear", align_corners=False), sk], dim=1))
            if h.shape[-2:] != s2.shape[-2:]:
                h = F.interpolate(h, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            h = self.fuse_s2(torch.cat([h, s2], dim=1))
            h = self.fuse_s1(torch.cat([F.interpolate(h, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
            return self.head(h)

    return FullResConvNeXtV2UNet(BACKBONE, is_pretrained=pretrained)


def build_resnet34d_unet(pretrained: bool = False):
    """v1 `resnet34d` UNet builder so eval can compute standalone v1 & 1x v1 + 1x v2 ensemble seamlessly."""
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResBlock(nn.Module):
        def __init__(self, in_ch, out_ch, stride=1):
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.skip = nn.Identity() if (in_ch == out_ch and stride == 1) else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)

        def forward(self, x):
            h = F.silu(self.bn1(self.conv1(x)), inplace=True)
            return F.silu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)

    class FullResTimmUNet(nn.Module):
        def __init__(self, backbone=V1_BACKBONE, is_pretrained=False):
            super().__init__()
            self.encoder = timm.create_model(backbone, pretrained=is_pretrained, features_only=True, in_chans=3)
            enc_ch = self.encoder.feature_info.channels()
            self.stem_s1 = ResBlock(4, 32, stride=1)
            self.stem_s2 = ResBlock(32, 48, stride=2)
            dec_ch = (256, 128, 96, 64)
            blocks, cur = [], enc_ch[-1]
            for k in range(len(enc_ch) - 2, -1, -1):
                out_c = dec_ch[min(len(dec_ch) - 1, len(enc_ch) - 2 - k)]
                blocks.append(ResBlock(cur + enc_ch[k], out_c))
                cur = out_c
            self.dec = nn.ModuleList(blocks)
            self.fuse_s2 = ResBlock(cur + 48, 48)
            self.fuse_s1 = ResBlock(48 + 32, 32)
            self.head = nn.Conv2d(32, 4, kernel_size=1)

        def forward(self, x4):
            rgb = x4[:, :3]
            s1 = self.stem_s1((x4 - 0.5) / 0.5)
            s2 = self.stem_s2(s1)
            mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            feats = [f.clamp(-1e4, 1e4) if f.dtype == torch.float16 else f for f in self.encoder((rgb - mean) / std)]
            h = feats[-1]
            for idx, blk in enumerate(self.dec):
                sk = feats[len(feats) - 2 - idx]
                h = blk(torch.cat([F.interpolate(h, size=sk.shape[-2:], mode="bilinear", align_corners=False), sk], dim=1))
            if h.shape[-2:] != s2.shape[-2:]:
                h = F.interpolate(h, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            h = self.fuse_s2(torch.cat([h, s2], dim=1))
            h = self.fuse_s1(torch.cat([F.interpolate(h, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
            return self.head(h)

    return FullResTimmUNet(V1_BACKBONE, is_pretrained=pretrained)


def zone_loss_v2(preds, targets, zm):
    """Multi-task 10-channel loss in float32 under plot zone / active crop masks."""
    import torch
    import torch.nn.functional as F

    preds = preds.float()
    targets = targets.float()
    z = zm[:, 0].float()
    hn = zm[:, 1].float()
    act = zm[:, 2].float()
    z_sum = z.sum().clamp_min(1.0)
    act_sum = act.sum().clamp_min(1.0)

    def _bce_dice(logit, gt, bce_w, mask, mask_sum):
        bce = (F.binary_cross_entropy_with_logits(logit, gt, reduction="none") * bce_w * mask).sum() / mask_sum
        prob = torch.sigmoid(logit) * mask
        gt_m = gt * mask
        dice = (1.0 - (2.0 * (prob * gt_m).sum(dim=(1, 2)) + 1.0) / (prob.square().sum(dim=(1, 2)) + gt_m.square().sum(dim=(1, 2)) + 1.0)).mean()
        return bce + dice

    w_c10 = 1.0 + 4.0 * targets[:, 0] + 1.5 * targets[:, 2] + 2.0 * hn
    loss_c10 = _bce_dice(preds[:, 0], targets[:, 0], w_c10, z, z_sum)

    w_c15 = 1.0 + 4.0 * targets[:, 1] + 2.0 * hn
    loss_c15 = _bce_dice(preds[:, 1], targets[:, 1], w_c15, z, z_sum)

    w_val = 1.0 + 8.0 * targets[:, 2]
    loss_val = _bce_dice(preds[:, 2], targets[:, 2], w_val, z, z_sum)

    loss_m2 = (
        F.binary_cross_entropy_with_logits(preds[:, 3], targets[:, 3], reduction="none")
        * (1.0 + 8.0 * targets[:, 3])
        * z
    ).sum() / z_sum

    loss_inzone = _bce_dice(preds[:, 4], targets[:, 4], torch.ones_like(targets[:, 4]), act, act_sum)

    loss_jmp = (
        F.binary_cross_entropy_with_logits(preds[:, 5], targets[:, 5], reduction="none")
        * (1.0 + 10.0 * targets[:, 5])
        * z
    ).sum() / z_sum

    d_l = F.normalize(preds[:, 6:8], dim=1, eps=1e-6)
    g_l = targets[:, 6:8]
    vl = ((g_l.square().sum(dim=1) > 0.25) & (z > 0.5)).float()
    loss_dl = ((1.0 - (d_l * g_l).sum(dim=1)) * vl).sum() / vl.sum().clamp_min(1.0)

    d_r = F.normalize(preds[:, 8:10], dim=1, eps=1e-6)
    g_r = targets[:, 8:10]
    vr = ((g_r.square().sum(dim=1) > 0.25) & (z > 0.5)).float()
    loss_dr = ((1.0 - (d_r * g_r).sum(dim=1)) * vr).sum() / vr.sum().clamp_min(1.0)

    return (
        loss_c10
        + 0.70 * loss_c15
        + 0.60 * loss_val
        + 0.50 * loss_m2
        + 0.40 * loss_inzone
        + 0.40 * loss_jmp
        + 0.30 * (loss_dl + loss_dr)
    )


# --- Tile Logit Blending & Fast Reeb Eval ---

def make_tile_blend_weights(
    hh: int, ww: int, top_ramp: bool, bot_ramp: bool, left_ramp: bool, right_ramp: bool, ramp_px: int = RAMP_PX, min_w: float = 0.05
) -> np.ndarray:
    wy = np.ones(hh, dtype=np.float64)
    if top_ramp and hh > 0:
        k = min(ramp_px, hh)
        wy[:k] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, k)))
    if bot_ramp and hh > 0:
        k = min(ramp_px, hh)
        wy[-k:] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(1.0, 0.0, k)))
    wx = np.ones(ww, dtype=np.float64)
    if left_ramp and ww > 0:
        k = min(ramp_px, ww)
        wx[:k] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, k)))
    if right_ramp and ww > 0:
        k = min(ramp_px, ww)
        wx[-k:] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(1.0, 0.0, k)))
    return np.outer(wy, wx)


class MultiMapStripAccumulator:
    """Simultaneous bounded-RAM strip accumulator across `M` uint8 logit-blended maps."""

    def __init__(self, H: int, W: int, n_maps: int, ov: int = OVERLAP, th: int = CORE_H, ramp_px: int = RAMP_PX):
        self.H, self.W, self.n_maps = int(H), int(W), int(n_maps)
        self.band_h = min(self.H, int(th) + 4 * int(ov))
        self.ramp_px = int(ramp_px)
        self.strip_y0 = 0
        self.acc = np.zeros((self.n_maps, self.band_h, self.W), dtype=np.float64)
        self.w_acc = np.zeros((self.band_h, self.W), dtype=np.float64)
        self.probs = np.zeros((self.n_maps, self.H, self.W), dtype=np.uint8)

    def add_tile(self, y0: int, x0: int, logits_mhw: np.ndarray, top_ramp: bool, bot_ramp: bool, left_ramp: bool, right_ramp: bool) -> None:
        _, hh, ww = logits_mhw.shape
        ry0 = y0 - self.strip_y0
        ry1 = ry0 + hh
        w = make_tile_blend_weights(hh, ww, top_ramp, bot_ramp, left_ramp, right_ramp, ramp_px=self.ramp_px)
        self.acc[:, ry0:ry1, x0:x0 + ww] += w[None, :, :] * logits_mhw
        self.w_acc[ry0:ry1, x0:x0 + ww] += w

    def flush_up_to(self, y_ready: int) -> None:
        y_ready = min(self.H, max(self.strip_y0, int(y_ready)))
        n_rows = y_ready - self.strip_y0
        if n_rows <= 0:
            return
        w_sub = np.maximum(self.w_acc[:n_rows], 1e-6)
        l_sub = np.clip(self.acc[:, :n_rows] / w_sub[None, :, :], -20.0, 20.0)
        p_sub = 1.0 / (1.0 + np.exp(-l_sub))
        self.probs[:, self.strip_y0:y_ready] = np.clip(np.rint(p_sub * 255.0), 0.0, 255.0).astype(np.uint8)
        tail = self.band_h - n_rows
        if tail > 0:
            self.acc[:, :tail] = self.acc[:, n_rows:]
            self.w_acc[:tail] = self.w_acc[n_rows:]
        self.acc[:, tail:] = 0.0
        self.w_acc[tail:] = 0.0
        self.strip_y0 = y_ready

    def finish(self) -> np.ndarray:
        self.flush_up_to(self.H)
        return self.probs


# --- Embedded Fast Reeb Extractor (matching v1 eval B0_v7 baseline for apples-to-apples model delta) ---

def cap_part_length(poly: list, max_len: float = 1_500_000.0) -> list:
    out, cur, cur_len = [], [], 0.0
    for pt in poly:
        if pt is None:
            if len(cur) >= 2:
                if out: out.append(None)
                out.extend(cur)
            cur, cur_len = [], 0.0
            continue
        if not cur:
            cur, cur_len = [pt], 0.0
            continue
        prev = cur[-1]
        seg = float(np.hypot(pt[0] - prev[0], pt[1] - prev[1]))
        if len(cur) >= 2 and cur_len + seg > max_len:
            if out: out.append(None)
            out.extend(cur)
            cur, cur_len = [prev, pt], seg
        else:
            cur.append(pt)
            cur_len += seg
    if len(cur) >= 2:
        if out: out.append(None)
        out.extend(cur)
    return out


def _arc_length(pts: np.ndarray) -> float:
    return 0.0 if len(pts) < 2 else float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())


def _simplify_poly(pts: np.ndarray, dp_tol: float) -> np.ndarray:
    if len(pts) <= 2 or dp_tol <= 0.0:
        return pts
    simp = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), epsilon=float(dp_tol), closed=False).reshape(-1, 2).astype(np.float64)
    return simp if len(simp) >= 2 else pts[[0, -1]]


def _extract_runs(fg: np.ndarray, chunk_rows: int = 16384):
    row_any = fg.any(axis=1)
    if not row_any.any():
        empty_i = np.zeros(0, dtype=np.int32)
        return empty_i, empty_i, empty_i, np.zeros(1, dtype=np.int32), 0, 0
    r_idx = np.flatnonzero(row_any)
    y_min, y_max = int(r_idx[0]), int(r_idx[-1]) + 1
    H_sub = y_max - y_min
    ry_c, x0_c, x1_c = [], [], []
    for y0 in range(y_min, y_max, chunk_rows):
        y1 = min(y_max, y0 + chunk_rows)
        padded = np.pad((fg[y0:y1] > 0).astype(np.uint8), ((0, 0), (1, 1)), constant_values=0)
        ys_s, x0_s = np.nonzero(padded[:, 1:] > padded[:, :-1])
        _, x1_ex = np.nonzero(padded[:, 1:] < padded[:, :-1])
        if len(ys_s) > 0:
            ry_c.append((ys_s + y0).astype(np.int32))
            x0_c.append(x0_s.astype(np.int32))
            x1_c.append((x1_ex - 1).astype(np.int32))
    run_y = np.concatenate(ry_c) if len(ry_c) > 1 else (ry_c[0] if ry_c else np.zeros(0, dtype=np.int32))
    run_x0 = np.concatenate(x0_c) if len(x0_c) > 1 else (x0_c[0] if x0_c else np.zeros(0, dtype=np.int32))
    run_x1 = np.concatenate(x1_c) if len(x1_c) > 1 else (x1_c[0] if x1_c else np.zeros(0, dtype=np.int32))
    counts = np.bincount(run_y - y_min, minlength=H_sub) if len(run_y) > 0 else np.zeros(H_sub, dtype=np.int64)
    return run_y, run_x0, run_x1, np.concatenate([[0], np.cumsum(counts)]).astype(np.int32), y_min, H_sub


def _build_overlap_dag(run_x0: np.ndarray, run_x1: np.ndarray, row_ptr: np.ndarray, H_sub: int):
    n_runs = len(run_x0)
    out_edges: list[list[int]] = [[] for _ in range(n_runs)]
    in_edges: list[list[int]] = [[] for _ in range(n_runs)]
    e_u, e_v = [], []
    for dy in range(H_sub - 1):
        a0, a1 = int(row_ptr[dy]), int(row_ptr[dy + 1])
        b0, b1 = int(row_ptr[dy + 1]), int(row_ptr[dy + 2])
        if a0 == a1 or b0 == b1:
            continue
        i, j = a0, b0
        while i < a1 and j < b1:
            xa0, xa1 = int(run_x0[i]), int(run_x1[i])
            xb0, xb1 = int(run_x0[j]), int(run_x1[j])
            if xb0 <= xa1 + 1 and xb1 >= xa0 - 1:
                out_edges[i].append(j); in_edges[j].append(i); e_u.append(i); e_v.append(j)
            if xa1 < xb1:
                i += 1
            elif xb1 < xa1:
                j += 1
            else:
                i += 1; j += 1
    return in_edges, out_edges, np.array([len(l) for l in in_edges], dtype=np.int32), np.array([len(l) for l in out_edges], dtype=np.int32), np.array(e_u, dtype=np.int32), np.array(e_v, dtype=np.int32)


def _runs_to_polyline_and_meta(runs, run_y, run_x0, run_x1, has_top_zone, has_bot_zone, vel_win, image):
    L = len(runs)
    ry = run_y[runs].astype(np.float64)
    rx0 = run_x0[runs].astype(np.float64)
    rx1 = run_x1[runs].astype(np.float64)
    rxm, rw = 0.5 * (rx0 + rx1), rx1 - rx0
    pts_list = []
    for k in range(L):
        xm_prev = rxm[k - 1] if k > 0 else rxm[0]
        xm_next = rxm[k + 1] if k + 1 < L else rxm[-1]
        if rw[k] <= 6.0 or (rw[k] <= 18.0 and abs(xm_next - xm_prev) <= 4.0):
            pts_list.append([rxm[k], ry[k]])
        elif xm_prev <= xm_next:
            pts_list.extend([[rx0[k], ry[k]], [rx1[k], ry[k]]])
        else:
            pts_list.extend([[rx1[k], ry[k]], [rx0[k], ry[k]]])
    pts = np.asarray(pts_list, dtype=np.float64)
    y_top, y_bot = ry[0], ry[-1]
    ins_t = 1.0 if (has_top_zone and L > 3) else 0.0
    ins_b = 1.0 if (has_bot_zone and L > 3) else 0.0
    pt_t = pts[(pts[:, 1] >= y_top + ins_t) & (pts[:, 1] <= y_top + ins_t + vel_win)]
    if len(pt_t) >= 2 and (pt_t[-1, 1] - pt_t[0, 1]) >= 1.0:
        vx_top = float(np.clip((pt_t[-1, 0] - pt_t[0, 0]) / (pt_t[-1, 1] - pt_t[0, 1]), -40.0, 40.0))
    else:
        vx_top = float(np.clip((pts[-1, 0] - pts[0, 0]) / max(0.5, float(pts[-1, 1] - pts[0, 1])), -40.0, 40.0))
    pt_b = pts[(pts[:, 1] <= y_bot - ins_b) & (pts[:, 1] >= y_bot - ins_b - vel_win)]
    if len(pt_b) >= 2 and (pt_b[-1, 1] - pt_b[0, 1]) >= 1.0:
        vx_bot = float(np.clip((pt_b[-1, 0] - pt_b[0, 0]) / (pt_b[-1, 1] - pt_b[0, 1]), -40.0, 40.0))
    else:
        vx_bot = float(np.clip((pts[-1, 0] - pts[0, 0]) / max(0.5, float(pts[-1, 1] - pts[0, 1])), -40.0, 40.0))
    if image is not None:
        med_w = float(np.median(rw))
        skip_t = 2 if (has_top_zone and L > 6) else 0
        if has_top_zone and L > 12:
            lim_t = min(50, L - 6)
            while skip_t < lim_t and rw[skip_t] > med_w + 1.5:
                skip_t += 1
        skip_b = 2 if (has_bot_zone and L > 6) else 0
        if has_bot_zone and L > 12:
            lim_b = min(50, L - skip_t - 6)
            while skip_b < lim_b and rw[L - 1 - skip_b] > med_w + 1.5:
                skip_b += 1
        clean_runs = runs[skip_t:L - skip_b if skip_b > 0 else L] or runs

        def _median_rgb(sel_runs):
            pix = [image[int(run_y[r]), int(run_x0[r]) + 1:int(run_x1[r])] if int(run_x1[r]) - int(run_x0[r]) >= 2 else image[int(run_y[r]), int(run_x0[r]):int(run_x1[r]) + 1] for r in sel_runs]
            return np.median(np.concatenate(pix, axis=0).astype(np.float64), axis=0)

        col_top = _median_rgb(clean_runs[:20])
        col_bot = _median_rgb(clean_runs[-20:])
        col_all = _median_rgb(clean_runs[::max(1, len(clean_runs) // 32)])
    else:
        z3 = np.zeros(3, dtype=np.float64)
        col_top, col_bot, col_all = z3, z3.copy(), z3.copy()
    return pts, vx_top, vx_bot, col_top, col_bot, col_all


def _build_zones_and_chains(is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr):
    j_nodes = np.flatnonzero(is_junc)
    n_zones, zone_of = 0, np.full(n_runs, -1, dtype=np.int32)
    if len(j_nodes) > 0:
        je = is_junc[eu_arr] & is_junc[ev_arr]
        ju, jv = eu_arr[je], ev_arr[je]
        j_adj = coo_matrix((np.ones(2 * len(ju), dtype=np.int8), (np.concatenate([ju, jv]), np.concatenate([jv, ju]))), shape=(n_runs, n_runs))
        _, raw_zc = connected_components(j_adj, directed=False)
        uniq_zc, z_comp = np.unique(raw_zc[j_nodes], return_inverse=True)
        n_zones = len(uniq_zc)
        zone_of[j_nodes] = z_comp.astype(np.int32)
    chains_runs, c_in_z, c_out_z = [], [], []
    z_in, z_out = [[] for _ in range(n_zones)], [[] for _ in range(n_zones)]
    visited = np.zeros(n_runs, dtype=bool)
    for r0 in range(n_runs):
        if is_junc[r0] or visited[r0] or (in_deg[r0] == 1 and not is_junc[in_edges[r0][0]]):
            continue
        runs, cur = [], r0
        while True:
            visited[cur] = True; runs.append(cur)
            if out_deg[cur] != 1: break
            nxt = out_edges[cur][0]
            if is_junc[nxt] or visited[nxt]: break
            cur = nxt
        iz = int(zone_of[in_edges[runs[0]][0]]) if in_deg[runs[0]] == 1 else -1
        oz = int(zone_of[out_edges[runs[-1]][0]]) if out_deg[runs[-1]] == 1 else -1
        cid = len(chains_runs)
        chains_runs.append(runs); c_in_z.append(iz); c_out_z.append(oz)
        if oz >= 0: z_in[oz].append(cid)
        if iz >= 0: z_out[iz].append(cid)
    return j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out


def hysteresis_mask(prob_u8: np.ndarray, hi_thr: float, lo_thr: float | None = None) -> np.ndarray:
    hi_m = prob_u8 >= int(round(hi_thr * 255))
    if lo_thr is None or lo_thr >= hi_thr or not hi_m.any():
        return hi_m
    lo_m = prob_u8 >= int(round(lo_thr * 255))
    r_idx = np.flatnonzero(lo_m.any(axis=1))
    y0, y1 = int(r_idx[0]), int(r_idx[-1]) + 1
    c_idx = np.flatnonzero(lo_m[y0:y1].any(axis=0))
    x0, x1 = int(c_idx[0]), int(c_idx[-1]) + 1
    n_cc, labels = cv2.connectedComponents(lo_m[y0:y1, x0:x1].astype(np.uint8), connectivity=8)
    keep = np.zeros(n_cc, dtype=bool)
    keep[labels[hi_m[y0:y1, x0:x1]]] = True
    keep[0] = False
    out = np.zeros(prob_u8.shape, dtype=bool)
    out[y0:y1, x0:x1] = keep[labels]
    return out


def format_curves_at_conf(scored_list: list[tuple[float, float, list]], min_conf: float) -> list:
    items = sorted((t for t in scored_list if t[0] >= min_conf), key=lambda t: -(t[0] * t[1]))
    out, total_pts = [], 0
    for _, _, poly in items:
        poly = cap_part_length(poly)
        n_pts = sum(1 for pt in poly if pt is not None)
        if n_pts < 2 or len(out) >= MAX_CURVES: continue
        if total_pts + n_pts > MAX_POINTS: break
        out.append(poly)
        total_pts += n_pts
    return out


def extract_scored_curves_reeb(prob_u8: np.ndarray, image: np.ndarray | None = None, pixel_thresh: float = 0.60, lo_thresh: float | None = 0.42) -> list[tuple[float, float, list]]:
    fg = hysteresis_mask(prob_u8, hi_thr=pixel_thresh, lo_thr=lo_thresh)
    run_y, run_x0, run_x1, row_ptr, _, H_sub = _extract_runs(fg)
    del fg
    n_runs = len(run_y)
    if n_runs < 10:
        return []
    in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr = _build_overlap_dag(run_x0, run_x1, row_ptr, H_sub)
    is_junc = (in_deg > 1) | (out_deg > 1)
    visited_init = np.zeros(n_runs, dtype=bool)
    for r0 in range(n_runs):
        if is_junc[r0] or visited_init[r0] or (in_deg[r0] == 1 and not is_junc[in_edges[r0][0]]):
            continue
        chain, cur = [], r0
        while True:
            visited_init[cur] = True; chain.append(cur)
            if out_deg[cur] != 1: break
            nxt = out_edges[cur][0]
            if is_junc[nxt] or visited_init[nxt]: break
            cur = nxt
        top_junc = (in_deg[chain[0]] == 1) and is_junc[in_edges[chain[0]][0]]
        bot_junc = (out_deg[chain[-1]] == 1) and is_junc[out_edges[chain[-1]][0]]
        if top_junc and bot_junc and len(chain) <= 8:
            is_junc[chain] = True
        elif (top_junc or bot_junc) and (in_deg[chain[0]] == 0 or out_deg[chain[-1]] == 0) and len(chain) <= 3:
            is_junc[chain] = True
    j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out = _build_zones_and_chains(
        is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr
    )
    if n_zones > 1:
        z_ymin, z_ymax = np.full(n_zones, 1 << 30, dtype=np.int32), np.full(n_zones, -1, dtype=np.int32)
        for r_id in j_nodes.tolist():
            z, y_val = int(zone_of[r_id]), int(run_y[r_id])
            if y_val < z_ymin[z]: z_ymin[z] = y_val
            if y_val > z_ymax[z]: z_ymax[z] = y_val
        mult = [1] * len(chains_runs)
        f_in, f_out = [len(z_in[z]) for z in range(n_zones)], [len(z_out[z]) for z in range(n_zones)]
        for z_src in sorted(range(n_zones), key=lambda z: int(z_ymin[z])):
            while f_in[z_src] > f_out[z_src]:
                q, best_path, visited_z = deque([(z_src, 0, [])]), None, {z_src}
                while q:
                    z_cur, hops, path = q.popleft()
                    if hops >= 8: continue
                    for cid in z_out[z_cur]:
                        if mult[cid] >= 4 or len(chains_runs[cid]) > 1200: continue
                        z_nxt = c_out_z[cid]
                        if z_nxt < 0 or z_nxt in visited_z or int(z_ymax[z_nxt]) - int(z_ymin[z_src]) > 1500: continue
                        new_path = path + [cid]
                        if f_out[z_nxt] > f_in[z_nxt]:
                            best_path = (z_nxt, new_path); break
                        visited_z.add(z_nxt); q.append((z_nxt, hops + 1, new_path))
                    if best_path is not None: break
                if best_path is None: break
                z_dst, path_cids = best_path
                involved_zs = {z_src, z_dst} | {c_out_z[c] for c in path_cids if c_out_z[c] >= 0}
                if sum(1 for z in involved_zs for c in z_in[z] if c not in path_cids) > 28 or sum(1 for z in involved_zs for c in z_out[z] if c not in path_cids) > 28:
                    break
                for cid in path_cids: mult[cid] += 1
                f_out[z_src] += 1; f_in[z_dst] += 1
        if any(m >= 2 for m in mult):
            for cid, m in enumerate(mult):
                if m >= 2: is_junc[chains_runs[cid]] = True
            j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out = _build_zones_and_chains(
                is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr
            )
    zone_row_runs: list[dict[int, list[int]]] = [{} for _ in range(n_zones)]
    for r_id in j_nodes.tolist():
        zone_row_runs[int(zone_of[r_id])].setdefault(int(run_y[r_id]), []).append(r_id)
    arcs, zone_in, zone_out = [], {}, {}
    for cid, runs in enumerate(chains_runs):
        in_z, out_z = c_in_z[cid], c_out_z[cid]
        pts, vx_t, vx_b, col_t, col_b, col_a = _runs_to_polyline_and_meta(
            runs, run_y, run_x0, run_x1, has_top_zone=(in_z >= 0), has_bot_zone=(out_z >= 0), vel_win=8, image=image
        )
        conf_sum = float(prob_u8[run_y[runs], (run_x0[runs] + run_x1[runs]) >> 1].astype(np.float64).sum()) / 255.0
        a_id = len(arcs)
        arcs.append({
            "pts": pts, "arc": _arc_length(pts), "vx_top": vx_t, "vx_bot": vx_b,
            "ang_top": float(np.arctan(vx_t)), "ang_bot": float(np.arctan(vx_b)),
            "col_top": col_t, "col_bot": col_b, "col_all": col_a,
            "conf_sum": conf_sum, "n_px": len(runs), "in_z": in_z, "out_z": out_z,
        })
        if out_z >= 0: zone_in.setdefault(out_z, []).append(a_id)
        if in_z >= 0: zone_out.setdefault(in_z, []).append(a_id)
    if not arcs:
        return []
    next_arc, prev_arc, same_side_caps = {}, {}, []
    for zid in range(n_zones):
        in_list, out_list = zone_in.get(zid, []), zone_out.get(zid, [])
        if len(in_list) == 2 and len(out_list) == 0:
            a0, a1 = in_list[0], in_list[1]
            if abs(float(arcs[a0]["pts"][-1, 0] - arcs[a1]["pts"][-1, 0])) <= 80.0 and (image is None or float(np.linalg.norm(arcs[a0]["col_bot"] - arcs[a1]["col_bot"])) <= 95.0):
                same_side_caps.append((zid, 0, a0, a1))
            continue
        if len(in_list) == 0 and len(out_list) == 2:
            b0, b1 = out_list[0], out_list[1]
            if abs(float(arcs[b0]["pts"][0, 0] - arcs[b1]["pts"][0, 0])) <= 80.0 and (image is None or float(np.linalg.norm(arcs[b0]["col_top"] - arcs[b1]["col_top"])) <= 95.0):
                same_side_caps.append((zid, 1, b0, b1))
            continue
        if not in_list or not out_list:
            continue
        ni, no = len(in_list), len(out_list)
        C = np.full((ni, no), INF, dtype=np.float64)
        for ii, a in enumerate(in_list):
            pa, vxa, anga, cola = arcs[a]["pts"][-1], arcs[a]["vx_bot"], arcs[a]["ang_bot"], arcs[a]["col_bot"]
            for jj, b in enumerate(out_list):
                if a == b: continue
                pb = arcs[b]["pts"][0]
                dy_raw = float(pb[1] - pa[1])
                if dy_raw < -2.0: continue
                dy, dx_raw = max(1.0, dy_raw), abs(float(pb[0] - pa[0]))
                cd = float(np.linalg.norm(cola - arcs[b]["col_top"])) if image is not None else 0.0
                if not (dx_raw <= max(200.0, 35.0 * dy) or (dx_raw <= 1600.0 and dy <= 35.0 and (image is None or cd <= 75.0))):
                    continue
                vxb, angb = arcs[b]["vx_top"], arcs[b]["ang_top"]
                dy_ext = min(dy, 6.0)
                err_f = min(abs(float(pb[0]) - (float(pa[0]) + vxa * dy_ext)), dx_raw)
                err_b = min(abs(float(pa[0]) - (float(pb[0]) - vxb * dy_ext)), dx_raw)
                pos_err = 0.5 * (err_f + err_b) / max(8.0, dy)
                ang_w = 1.4 * float(np.exp(-max(0.0, dy - 6.0) / 14.0))
                C[ii, jj] = ang_w * abs(anga - angb) + 0.55 * min(pos_err, 6.0) + (5.0 * cd / 255.0 if image is not None else 0.0)
        slack = np.full((ni, ni), INF, dtype=np.float64); np.fill_diagonal(slack, 12.0)
        ri, ci = linear_sum_assignment(np.hstack([C, slack]))
        for r_i, c_i in zip(ri.tolist(), ci.tolist()):
            if c_i < no and C[r_i, c_i] < 12.0:
                next_arc[in_list[r_i]] = out_list[c_i]; prev_arc[out_list[c_i]] = in_list[r_i]
        for side_list, is_top_cap, used_map, pt_idx, col_key in ((in_list, 0, next_arc, -1, "col_bot"), (out_list, 1, prev_arc, 0, "col_top")):
            unm = [u for u in side_list if u not in used_map]
            if len(unm) >= 2:
                cands = []
                for i0 in range(len(unm)):
                    u0 = unm[i0]
                    for i1 in range(i0 + 1, len(unm)):
                        u1 = unm[i1]
                        dx_c = abs(float(arcs[u0]["pts"][pt_idx, 0] - arcs[u1]["pts"][pt_idx, 0]))
                        if dx_c > 90.0: continue
                        cd_c = float(np.linalg.norm(arcs[u0][col_key] - arcs[u1][col_key])) if image is not None else 0.0
                        if image is not None and cd_c > 95.0: continue
                        cands.append((dx_c + 0.5 * cd_c, u0, u1))
                cands.sort(); used_res = set()
                for _, u0, u1 in cands:
                    if u0 not in used_res and u1 not in used_res:
                        used_res.add(u0); used_res.add(u1)
                        same_side_caps.append((zid, is_top_cap, u0, u1))

    def _zone_bridge_pts(zid, p_start, p_end):
        y_a, y_b = int(np.rint(p_start[1])), int(np.rint(p_end[1]))
        if y_b <= y_a + 1: return None
        row_dict = zone_row_runs[zid] if 0 <= zid < len(zone_row_runs) else {}
        out_p, span = [], float(y_b - y_a)
        for yr in range(y_a + 1, y_b):
            t = float(yr - y_a) / span
            x_lin = float(p_start[0]) * (1.0 - t) + float(p_end[0]) * t
            cands = row_dict.get(yr)
            if cands:
                best_x, best_d = x_lin, 1e18
                for r_id in cands:
                    x0_r, x1_r = float(run_x0[r_id]), float(run_x1[r_id])
                    xc = 0.5 * (x0_r + x1_r) if (len(cands) == 1 and x1_r - x0_r <= 6.0) else min(max(x_lin, x0_r), x1_r)
                    d = abs(xc - x_lin)
                    if d < best_d: best_d, best_x = d, xc
                out_p.append([best_x, float(yr)])
            else:
                out_p.append([x_lin, float(yr)])
        return np.asarray(out_p, dtype=np.float64) if out_p else None

    stitched_seqs, visited_s = [], set()
    for pass_u in (True, False):
        for a_i in range(len(arcs)):
            if a_i not in visited_s and ((a_i not in prev_arc) if pass_u else True):
                seq, cur = [], a_i
                while cur is not None and cur not in visited_s:
                    visited_s.add(cur); seq.append(cur); cur = next_arc.get(cur)
                stitched_seqs.append(seq)
    super_curves, arc_to_sc = [], {}
    for seq in stitched_seqs:
        pts_blocks, col_blocks = [], []
        for idx_s, a_id in enumerate(seq):
            if idx_s > 0:
                bp = _zone_bridge_pts(arcs[seq[idx_s - 1]]["out_z"], arcs[seq[idx_s - 1]]["pts"][-1], arcs[a_id]["pts"][0])
                if bp is not None: pts_blocks.append(bp)
            pts_blocks.append(arcs[a_id]["pts"]); col_blocks.append(arcs[a_id]["col_all"])
        cat_pts = np.concatenate(pts_blocks, axis=0) if len(pts_blocks) > 1 else pts_blocks[0]
        sc_idx = len(super_curves)
        super_curves.append({
            "pts": cat_pts, "arc": _arc_length(cat_pts), "col": np.mean(col_blocks, axis=0),
            "conf_sum": sum(arcs[a_id]["conf_sum"] for a_id in seq), "n_px": sum(arcs[a_id]["n_px"] for a_id in seq),
            "head_arc": seq[0], "tail_arc": seq[-1],
        })
        arc_to_sc[seq[0]] = sc_idx; arc_to_sc[seq[-1]] = sc_idx
    merged_alive = [True] * len(super_curves)
    for zid, is_top_cap, a0, a1 in same_side_caps:
        s0, s1 = arc_to_sc.get(a0, -1), arc_to_sc.get(a1, -1)
        if s0 < 0 or s1 < 0 or s0 == s1 or not (merged_alive[s0] and merged_alive[s1]): continue
        c0, c1 = super_curves[s0], super_curves[s1]
        if a0 not in (c0["head_arc"], c0["tail_arc"]) or a1 not in (c1["head_arc"], c1["tail_arc"]): continue
        a0_h = (c0["head_arc"] != c0["tail_arc"] and a0 == c0["head_arc"]) or (c0["head_arc"] == c0["tail_arc"] and is_top_cap == 1)
        a1_t = (c1["head_arc"] != c1["tail_arc"] and a1 == c1["tail_arc"]) or (c1["head_arc"] == c1["tail_arc"] and is_top_cap == 0)
        pts0, new_head = (c0["pts"][::-1], c0["tail_arc"]) if a0_h else (c0["pts"], c0["head_arc"])
        pts1, new_tail = (c1["pts"][::-1], c1["head_arc"]) if a1_t else (c1["pts"], c1["tail_arc"])
        comb = np.concatenate([pts0, pts1], axis=0)
        c0["pts"] = comb; c0["arc"] = _arc_length(comb); c0["col"] = 0.5 * (c0["col"] + c1["col"])
        c0["conf_sum"] += c1["conf_sum"]; c0["n_px"] += c1["n_px"]
        c0["head_arc"] = new_head; c0["tail_arc"] = new_tail
        arc_to_sc[new_head] = s0; arc_to_sc[new_tail] = s0; merged_alive[s1] = False
    active_sc = [sc for idx, sc in enumerate(super_curves) if merged_alive[idx]]
    n_sc = len(active_sc)
    if n_sc == 0: return []
    for sc in active_sc:
        pts = sc["pts"]
        if pts[0, 1] > pts[-1, 1] or (pts[0, 1] == pts[-1, 1] and pts[0, 0] > pts[-1, 0]):
            sc["pts"] = pts[::-1]
    parent = list(range(n_sc))
    def find_root(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    next_sc, prev_sc = {}, {}
    if n_sc > 1:
        ty, tx = np.array([sc["pts"][0, 1] for sc in active_sc]), np.array([sc["pts"][0, 0] for sc in active_sc])
        by, bx = np.array([sc["pts"][-1, 1] for sc in active_sc]), np.array([sc["pts"][-1, 0] for sc in active_sc])
        cols = np.array([sc["col"] for sc in active_sc], dtype=np.float64)
        by_top = np.argsort(ty); tys = ty[by_top]; cand = []
        for i in range(n_sc):
            js = by_top[np.searchsorted(tys, by[i] - 15.0, "left"):np.searchsorted(tys, by[i] + 2500.0, "right")]
            js = js[js != i]
            if len(js) == 0: continue
            gap, dx = np.maximum(ty[js] - by[i], 0.0), np.abs(tx[js] - bx[i])
            cd = np.linalg.norm(cols[js] - cols[i], axis=1)
            ok = (dx <= 20.0 + 0.08 * gap) & (image is None or cd <= 110.0)
            for j, g_, d_, c_ in zip(js[ok].tolist(), gap[ok].tolist(), dx[ok].tolist(), cd[ok].tolist()):
                cand.append((d_ + 0.05 * g_ + 0.3 * c_, i, int(j)))
        cand.sort()
        for _, i, j in cand:
            if i in next_sc or j in prev_sc: continue
            ri, rj = find_root(i), find_root(j)
            if ri == rj: continue
            parent[rj] = ri; next_sc[i] = j; prev_sc[j] = i
    tracks, visited_t = [], set()
    for pass_u in (True, False):
        for i in range(n_sc):
            if i not in visited_t and ((i not in prev_sc) if pass_u else True):
                seq, cur = [], i
                while cur is not None and cur not in visited_t:
                    visited_t.add(cur); seq.append(cur); cur = next_sc.get(cur)
                tracks.append(seq)
    scored_tracks = []
    for seq in tracks:
        total_arc = sum(active_sc[k]["arc"] for k in seq)
        if total_arc < 120.0: continue
        mean_conf = sum(active_sc[k]["conf_sum"] for k in seq) / max(1, sum(active_sc[k]["n_px"] for k in seq))
        poly = []
        for idx_s, k in enumerate(seq):
            if idx_s > 0: poly.append(None)
            poly.extend(np.rint(_simplify_poly(active_sc[k]["pts"], 1.0)).astype(int).tolist())
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            scored_tracks.append((mean_conf, total_arc, poly))
    scored_tracks.sort(key=lambda t: -(t[0] * np.log1p(t[1])))
    return scored_tracks


_WORKER_METRIC = None


def _init_eval_worker(metric_dir: str):
    global _WORKER_METRIC
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric as m_mod
    _WORKER_METRIC = m_mod


def _score_one(sol_1: pd.DataFrame, wid: str, curves_list: list) -> tuple[float, float, float, float] | None:
    sub_1 = pd.DataFrame({"id": [wid], "curves": [json.dumps(curves_list, separators=(",", ":"))]})
    det = _WORKER_METRIC.score_per_well(sol_1, sub_1, "id", details=True, n_jobs=1).get(wid)
    return tuple(float(v) for v in det) if det is not None else None


def _eval_grid_worker_v2(item: tuple) -> dict:
    wid, img_p, gt_curves_str, gt_zone_str, prob_paths, mask_configs, cand_confs = item
    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]
    z_ok = isinstance(gt_zone_str, str) and bool(gt_zone_str.strip())
    z_arr = np.asarray(json.loads(gt_zone_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]])
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    sol_1 = pd.DataFrame({"id": [wid], "curves": [gt_curves_str], "zone": [gt_zone_str if z_ok else json.dumps(z_arr.tolist())], "Usage": ["Public"]})

    scores_by_mode: dict[str, dict] = {}
    for mode_k, p_path in prob_paths.items():
        prob2x = np.load(p_path)
        g_scores: dict = {}
        for cfg in mask_configs:
            hi, lo = cfg
            sc_g = extract_scored_curves_reeb(prob2x, img, pixel_thresh=hi, lo_thresh=lo)
            for cf in cand_confs:
                curves_c = format_curves_at_conf(sc_g, cf)
                g_scores[(cfg, cf)] = _score_one(sol_1, wid, curves_c)
            del sc_g
        scores_by_mode[mode_k] = g_scores
        os.remove(p_path)
        del prob2x
    del img
    gc.collect()
    return {"wid": wid, "scores": scores_by_mode}


def _sample_single_gt_diag_pts(gt_curves: list, z_arr: np.ndarray, step_px: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return isolated GT points (x, y, ux_dn, uy_dn) away from crossings for clean neural head audits."""
    per_curve = []
    for c in gt_curves:
        bufs = []
        for arr in split_parts(c):
            diffs = arr[1:] - arr[:-1]
            sl = np.hypot(diffs[:, 0], diffs[:, 1])
            s_arr = np.concatenate([[0.0], np.cumsum(sl)])
            for si, L in enumerate(sl.tolist()):
                if L < 1e-6: continue
                s_mid = 0.5 * float(s_arr[si] + s_arr[si + 1])
                xa = float(np.interp(max(0.0, s_mid - 6.0), s_arr, arr[:, 0]))
                ya = float(np.interp(max(0.0, s_mid - 6.0), s_arr, arr[:, 1]))
                xb = float(np.interp(min(float(s_arr[-1]), s_mid + 6.0), s_arr, arr[:, 0]))
                yb = float(np.interp(min(float(s_arr[-1]), s_mid + 6.0), s_arr, arr[:, 1]))
                dx_m, dy_m = xb - xa, yb - ya
                Lm = math.hypot(dx_m, dy_m)
                if Lm < 1e-6: continue
                if dy_m < 0.0: dx_m, dy_m = -dx_m, -dy_m
                if dy_m / Lm < 0.08: continue
                n_s = max(2, int(np.ceil(L / step_px)) + 1)
                xs_s = np.linspace(arr[si, 0], arr[si + 1, 0], n_s)
                ys_s = np.linspace(arr[si, 1], arr[si + 1, 1], n_s)
                in_z = ((xs_s[:, None] >= z_arr[:, 0][None, :]) & (xs_s[:, None] <= z_arr[:, 2][None, :]) &
                        (ys_s[:, None] >= z_arr[:, 1][None, :]) & (ys_s[:, None] <= z_arr[:, 3][None, :])).any(axis=1)
                if in_z.any():
                    k = int(in_z.sum())
                    bufs.append(np.column_stack([xs_s[in_z], ys_s[in_z], np.full(k, dx_m / Lm), np.full(k, dy_m / Lm)]))
        if bufs:
            per_curve.append(np.vstack(bufs))
    if not per_curve:
        e = np.zeros(0, dtype=np.float64)
        return e, e, e, e
    trees = [cKDTree(a[:, :2]) for a in per_curve]
    iso = []
    for i, a in enumerate(per_curve):
        keep = np.ones(len(a), dtype=bool)
        for j, tr in enumerate(trees):
            if i != j:
                keep &= tr.query(a[:, :2], k=1)[0] > 6.0
        if keep.any():
            iso.append(a[keep])
    if not iso:
        e = np.zeros(0, dtype=np.float64)
        return e, e, e, e
    cat = np.vstack(iso)
    return cat[:, 0], cat[:, 1], cat[:, 2], cat[:, 3]


def _predict_well_v2(
    img_p: str,
    v2_net,
    v1_net,
    dev: str,
    tile_batch: int,
    gt_curves_str: str,
    gt_zone_str: str,
) -> tuple[dict[str, np.ndarray], dict]:
    import torch

    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)

    gt_curves = json.loads(gt_curves_str)
    z_ok = isinstance(gt_zone_str, str) and bool(gt_zone_str.strip())
    z_arr = np.asarray(json.loads(gt_zone_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]])
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)

    gx, gy, gux, guy = _sample_single_gt_diag_pts(gt_curves, z_arr)
    sort_y = np.argsort(gy) if len(gy) > 0 else np.zeros(0, dtype=np.int64)
    gy_sorted = gy[sort_y] if len(gy) > 0 else np.zeros(0, dtype=np.float64)

    map_names = ["v2_c10", "v2_c15"]
    if v1_net is not None:
        map_names.extend(["v1_ref", "ens_c15", "ens_c10"])
    acc = MultiMapStripAccumulator(H, W, n_maps=len(map_names), ov=OVERLAP, th=CORE_H, ramp_px=RAMP_PX)

    c10_gt_p, c15_gt_p, val_iso_p, tan_err = [], [], [], []
    ys = list(range(0, H, CORE_H))
    xs = list(range(0, W, CORE_W))
    with torch.inference_mode():
        for yi, y in enumerate(ys):
            row_tiles = [(xi, x) for xi, x in enumerate(xs)]
            for b0 in range(0, len(row_tiles), tile_batch):
                sel = row_tiles[b0:b0 + tile_batch]
                batch = np.full((len(sel), CROP_H, CROP_W, 4), 255, dtype=np.uint8)
                meta = []
                for j, (xi, x) in enumerate(sel):
                    y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
                    y1, x1 = min(H, y + CORE_H + OVERLAP), min(W, x + CORE_W + OVERLAP)
                    crop = img[y0:y1, x0:x1]
                    hh, ww = crop.shape[:2]
                    batch[j, :hh, :ww, :3] = crop
                    batch[j, :, :ww, 3] = gx_lut[x0:x0 + ww][None, :]
                    meta.append((xi, x, y0, x0, hh, ww))

                t = torch.from_numpy(batch).to(dev).permute(0, 3, 1, 2).float() / 255.0
                t_vf = t.clone()
                for j, (_, _, _, _, hh, ww) in enumerate(meta):
                    t_vf[j, :, :hh, :ww] = t[j, :, :hh, :ww].flip(1)

                with torch.autocast("cuda", dtype=torch.float16, enabled=(dev != "cpu")):
                    o2_1 = v2_net(t).float()
                    o2_vf = v2_net(t_vf)[:, :2].float()
                    if v1_net is not None:
                        o1_1 = v1_net(t)[:, 0].float().cpu().numpy()
                        o1_vf = v1_net(t_vf)[:, 0].float().cpu().numpy()
                o2_1_np = o2_1.cpu().numpy()
                o2_vf_np = o2_vf.cpu().numpy()

                for j, (xi, x, y0, x0, hh, ww) in enumerate(meta):
                    l2_c10 = 0.5 * (o2_1_np[j, 0, :hh, :ww] + o2_vf_np[j, 0, :hh, :ww][::-1, :])
                    l2_c15 = 0.5 * (o2_1_np[j, 1, :hh, :ww] + o2_vf_np[j, 1, :hh, :ww][::-1, :])
                    tile_maps = [l2_c10, l2_c15]
                    if v1_net is not None:
                        l1_v = 0.5 * (o1_1[j, :hh, :ww] + o1_vf[j, :hh, :ww][::-1, :])
                        tile_maps.extend([l1_v, 0.5 * (l1_v + l2_c15), 0.5 * (l1_v + l2_c10)])
                    acc.add_tile(
                        y0, x0, np.stack(tile_maps, axis=0),
                        top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)),
                        left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                    )

                    if len(gy_sorted) > 0:
                        hh_c, ww_c = min(CORE_H, H - y), min(CORE_W, W - x)
                        oy, ox = y - y0, x - x0
                        lo_i = np.searchsorted(gy_sorted, float(y), "left")
                        hi_i = np.searchsorted(gy_sorted, float(y + hh_c) - 1e-4, "right")
                        if hi_i > lo_i:
                            idxs = sort_y[lo_i:hi_i]
                            idxs = idxs[(gx[idxs] >= float(x)) & (gx[idxs] < float(x + ww_c) - 1e-4)]
                            if len(idxs) > 0:
                                py_l = np.clip(np.rint(gy[idxs] - y0).astype(np.int32), 0, hh - 1)
                                px_l = np.clip(np.rint(gx[idxs] - x0).astype(np.int32), 0, ww - 1)
                                py_c = np.clip(np.rint(gy[idxs] - y).astype(np.int32), 0, hh_c - 1)
                                px_c = np.clip(np.rint(gx[idxs] - x).astype(np.int32), 0, ww_c - 1)
                                c10_c = 1.0 / (1.0 + np.exp(-np.clip(l2_c10[oy:oy + hh_c, ox:ox + ww_c], -20.0, 20.0)))
                                c15_c = 1.0 / (1.0 + np.exp(-np.clip(l2_c15[oy:oy + hh_c, ox:ox + ww_c], -20.0, 20.0)))
                                val_c = 1.0 / (1.0 + np.exp(-np.clip(o2_1_np[j, 2, :hh, :ww], -20.0, 20.0)))
                                c10_gt_p.append(c10_c[py_c, px_c].astype(np.float32))
                                c15_gt_p.append(c15_c[py_c, px_c].astype(np.float32))
                                val_iso_p.append(val_c[py_l, px_l].astype(np.float32))
                                ulx, uly = o2_1_np[j, 6, py_l, px_l], o2_1_np[j, 7, py_l, px_l]
                                urx, ury = o2_1_np[j, 8, py_l, px_l], o2_1_np[j, 9, py_l, px_l]
                                ax = 0.5 * (ulx / np.maximum(np.hypot(ulx, uly), 1e-6) + urx / np.maximum(np.hypot(urx, ury), 1e-6))
                                ay = 0.5 * (uly / np.maximum(np.hypot(ulx, uly), 1e-6) + ury / np.maximum(np.hypot(urx, ury), 1e-6))
                                anrm = np.maximum(np.hypot(ax, ay), 1e-6)
                                dot = np.clip((ax / anrm) * gux[idxs] + (ay / anrm) * guy[idxs], -1.0, 1.0)
                                tan_err.append(np.degrees(np.arccos(dot)).astype(np.float32))

            acc.flush_up_to(y + CORE_H - OVERLAP if yi + 1 < len(ys) else H)

    probs = acc.finish()
    del img
    out_maps = {nm: probs[idx] for idx, nm in enumerate(map_names)}
    diag = {
        "c10_p": np.concatenate(c10_gt_p) if c10_gt_p else np.zeros(0, dtype=np.float32),
        "c15_p": np.concatenate(c15_gt_p) if c15_gt_p else np.zeros(0, dtype=np.float32),
        "val_iso": np.concatenate(val_iso_p) if val_iso_p else np.zeros(0, dtype=np.float32),
        "tan_deg": np.concatenate(tan_err) if tan_err else np.zeros(0, dtype=np.float32),
    }
    return out_maps, diag


def run_training(args, dev0: str, gpu_ids: list[int], micro_batch: int, grad_accum: int) -> tuple[Path, bool]:
    import torch
    import torch.nn as nn

    batches = validate_train_batches(args.batches.split(","))
    train_jobs = []
    for b_name in batches:
        csv_p = find(f"train_curves_{b_name}.csv", args.data_root)
        img_d = find(f"train_images_{b_name}", args.data_root)
        df_b = pd.read_csv(csv_p, dtype={"id": str})
        for r in df_b.itertuples(index=False):
            p = os.path.join(img_d, f"{r.id}.tif")
            if os.path.isfile(p):
                train_jobs.append((p, r.curves, r.zone, str(r.id)))
    if not train_jobs:
        raise RuntimeError(f"No training wells found for batches {batches}")
    print(f"Discovered {len(train_jobs)} v2 training wells across {batches} (b11 & b12 strictly excluded).", flush=True)

    torch.manual_seed(args.seed)
    if dev0 != "cpu":
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    order_epochs = build_epoch_orders(len(train_jobs), args.epochs, seed=args.seed)

    if dev0 != "cpu":
        torch.backends.cudnn.benchmark = True
    net = build_convnext_v2_unet(pretrained=True).to(dev0)
    ema_net = copy.deepcopy(net).eval()
    for p_e in ema_net.parameters():
        p_e.requires_grad_(False)

    n_gpus = len(gpu_ids) if dev0 != "cpu" else 1
    model = nn.DataParallel(net, device_ids=gpu_ids) if (dev0 != "cpu" and len(gpu_ids) > 1) else net
    total_steps, steps_per_ep = compute_total_optimizer_steps(
        len(train_jobs), args.wells_per_epoch, args.epochs, WELL_CHUNK, CROPS_PER_WELL, micro_batch, grad_accum, n_gpus=n_gpus
    )
    ep_n = len(train_jobs) if args.wells_per_epoch <= 0 else min(args.wells_per_epoch, len(train_jobs))

    decay_params = [p for n, p in net.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in net.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": WEIGHT_DECAY}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=LR,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=max(1, total_steps), pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev0 != "cpu"))
    sched_steps, start_epoch, start_chunk = 0, 0, 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = out_dir / "last.pt"
    ema_final_path = out_dir / FINAL_EMA_NAME

    resume_p, ckpt = resolve_resume_checkpoint(out_dir, explicit_resume=args.resume, auto_resume=args.auto_resume)
    if resume_p is not None and ckpt is not None:
        assert int(ckpt["total_steps"]) == total_steps, f"total_steps mismatch: {ckpt['total_steps']} != {total_steps}"
        assert tuple(ckpt["order_epochs"].shape) == (args.epochs, len(train_jobs)), "order_epochs shape mismatch"
        order_epochs = ckpt["order_epochs"]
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
        print(f"Resumed v2 cleanly from {resume_p} -> ep={start_epoch}/{args.epochs}, chunk={start_chunk}, step={sched_steps}/{total_steps}", flush=True)
        del ckpt
    else:
        print(
            f"Initialized {BACKBONE} (10-ch multi-task, fp16 autocast) + EMA({EMA_DECAY}) on {dev0} | "
            f"micro={micro_batch}, accum={grad_accum}, ep_n={ep_n}, total_steps={total_steps}",
            flush=True,
        )

    @torch.no_grad()
    def update_ema():
        for pe, p in zip(ema_net.parameters(), net.parameters()):
            pe.lerp_(p.detach(), 1.0 - EMA_DECAY)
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
        if (dev0 == "cpu" or scaler.get_scale() >= scale_before) and (sched_steps + 1 < total_steps):
            sched.step()
            sched_steps += 1

    def _save_state(ckpt_path: Path, ep_val: int, next_ch_val: int):
        ema_sd = ema_net.state_dict()
        raw_sd = net.state_dict()
        atomic_torch_save(
            {
                "arch": BACKBONE,
                "version": "v2",
                "out_channels": OUT_CHANNELS,
                "is_ema": True,
                "ema_vs_raw_max_diff": compute_ema_vs_raw_max_diff(ema_sd, raw_sd),
                "epoch": ep_val,
                "next_chunk": next_ch_val,
                "sched_steps": sched_steps,
                "total_steps": total_steps,
                "seed": args.seed,
                "order_epochs": order_epochs,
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
        sampled = list(cpu_pool.map(worker_sample_well_v2, sub_jobs))
        return (
            np.concatenate([s[0] for s in sampled], axis=0),
            np.concatenate([s[1] for s in sampled], axis=0),
            np.concatenate([s[2] for s in sampled], axis=0),
            np.concatenate([s[3] for s in sampled], axis=0),
        )

    chunks_run_this_call = 0
    consec_nonfinite = 0
    for ep in range(start_epoch, args.epochs):
        model.train()
        ep_t0 = time.time()
        order_w = order_epochs[ep, :ep_n]
        chunk_starts = list(range(0, len(order_w), WELL_CHUNK))
        ch0 = start_chunk if ep == start_epoch else 0

        def _jobs_for(c0):
            return [(*train_jobs[int(i)], ep * 1000 + c0) for i in order_w[c0:c0 + WELL_CHUNK]]

        ep_loss, ep_steps, wait_t, gpu_t = 0.0, 0, 0.0, 0.0
        next_fut = prefetch_exec.submit(_fetch_chunk, _jobs_for(chunk_starts[ch0])) if ch0 < len(chunk_starts) else None
        for ch_idx in range(ch0, len(chunk_starts)):
            c0 = chunk_starts[ch_idx]
            t_w0 = time.time()
            Xc, Tc, Zc, HWc = next_fut.result()
            wait_t += time.time() - t_w0
            next_fut = prefetch_exec.submit(_fetch_chunk, _jobs_for(chunk_starts[ch_idx + 1])) if (ch_idx + 1 < len(chunk_starts)) else None

            t_g0 = time.time()
            perm = rng.permutation(len(Xc))
            opt.zero_grad(set_to_none=True)
            accum_cnt = 0
            for s_idx in range(0, len(perm), micro_batch):
                b_id = perm[s_idx:s_idx + micro_batch]
                if dev0 != "cpu" and len(gpu_ids) > 1 and len(b_id) < len(gpu_ids):
                    continue
                xb, tb, zb = flip_active_crops_v2_np(
                    Xc[b_id], Tc[b_id], Zc[b_id], HWc[b_id],
                    do_vflip=(rng.random() < 0.5),
                    do_hflip=(rng.random() < 0.5),
                )
                x = torch.from_numpy(xb).to(dev0, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                tg = torch.from_numpy(tb).to(dev0, non_blocking=True)
                zm = torch.from_numpy(zb).to(dev0, non_blocking=True)
                if rng.random() < 0.5:
                    ch_perm = torch.tensor(rng.permutation(3), device=dev0, dtype=torch.long)
                    x[:, :3] = x[:, ch_perm]
                alpha = 0.85 + 0.30 * torch.rand(len(x), 1, 1, 1, device=dev0)
                beta = torch.empty(len(x), 1, 1, 1, device=dev0).uniform_(-0.08, 0.08)
                x[:, :3] = (x[:, :3] * alpha + beta).clamp_(0.0, 1.0)
                with torch.autocast("cuda", dtype=torch.float16, enabled=(dev0 != "cpu")):
                    loss = zone_loss_v2(model(x), tg, zm)
                if not torch.isfinite(loss):
                    consec_nonfinite += 1
                    print(f"  WARN: Non-finite v2 loss spike #{consec_nonfinite} ({loss.item()}) at ep={ep+1} chunk={ch_idx+1}; skipping micro-batch.", flush=True)
                    if consec_nonfinite >= 8:
                        raise FloatingPointError(f"Repeated non-finite v2 loss detected ({consec_nonfinite} consecutive): {loss.item()}")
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
            est_ep_h = (sec_per_chunk * len(chunk_starts)) / 3600.0
            est_total_h = est_ep_h * args.epochs
            rem_chunks = (len(chunk_starts) - (ch_idx + 1)) + (args.epochs - (ep + 1)) * len(chunk_starts)
            if (ch_idx + 1) % 25 == 0 or (ch_idx + 1) == len(chunk_starts) or chunks_run_this_call == 100:
                print(
                    f"  [Ep {ep+1}/{args.epochs} chunk {ch_idx+1}/{len(chunk_starts)}] "
                    f"loss={ep_loss/max(1,ep_steps):.4f} lr={opt.param_groups[0]['lr']:.2e} "
                    f"step={sched_steps}/{total_steps} wait={wait_t:.1f}s gpu={gpu_t:.1f}s | "
                    f"est_ep={est_ep_h:.2f}h est_{args.epochs}ep={est_total_h:.2f}h rem_eta={(sec_per_chunk*rem_chunks)/3600:.2f}h",
                    flush=True,
                )
            if chunks_run_this_call == 100:
                print(f"=== [V2 SPEED CHECK @ 100 CHUNKS] 1 ep={est_ep_h:.2f}h | {args.epochs} ep={est_total_h:.2f}h ===", flush=True)
            del Xc, Tc, Zc, HWc
            gc.collect()

            if args.stop_after_chunks > 0 and chunks_run_this_call >= args.stop_after_chunks:
                if (ch_idx + 1) < len(chunk_starts):
                    _save_state(last_ckpt, ep, ch_idx + 1)
                    if next_fut is not None: _ = next_fut.result()
                else:
                    _save_state(last_ckpt, ep + 1, 0)
                    _save_state(out_dir / f"epoch_{ep+1}.pt", ep + 1, 0)
                prefetch_exec.shutdown(wait=True)
                cpu_pool.shutdown(wait=True)
                print(f"Stopped cleanly at --stop-after-chunks={args.stop_after_chunks} -> saved {last_ckpt}", flush=True)
                if dev0 != "cpu": torch.cuda.empty_cache()
                return last_ckpt, True

            if args.save_every_chunks > 0 and (ch_idx + 1) % args.save_every_chunks == 0 and (ch_idx + 1) < len(chunk_starts):
                _save_state(last_ckpt, ep, ch_idx + 1)
                print(f"  [Checkpoint] Saved mid-epoch -> {last_ckpt} (ep={ep+1}, next_chunk={ch_idx+1})", flush=True)

        _save_state(last_ckpt, ep + 1, 0)
        _save_state(out_dir / f"epoch_{ep+1}.pt", ep + 1, 0)
        ema_ep_path = out_dir / f"convnext_tiny_v2_b01_b10_ema_ep{ep+1}.pt"
        ema_diff_val = compute_ema_vs_raw_max_diff(ema_net.state_dict(), net.state_dict())
        atomic_torch_save(
            {"arch": BACKBONE, "version": "v2", "out_channels": OUT_CHANNELS, "is_ema": True, "ema_vs_raw_max_diff": ema_diff_val, "epoch": ep + 1, "model": ema_net.state_dict()},
            ema_ep_path,
        )
        print(f"Epoch {ep+1}/{args.epochs} DONE | loss={ep_loss/max(1,ep_steps):.4f} | {(time.time()-ep_t0)/60:.1f} min | ema_diff={ema_diff_val:.6f}", flush=True)

    ema_final_diff = compute_ema_vs_raw_max_diff(ema_net.state_dict(), net.state_dict())
    atomic_torch_save(
        {"arch": BACKBONE, "version": "v2", "out_channels": OUT_CHANNELS, "is_ema": True, "ema_vs_raw_max_diff": ema_final_diff, "epoch": args.epochs, "model": ema_net.state_dict()},
        ema_final_path,
    )
    print(f"Saved final v2 EMA -> {ema_final_path} (sha256={sha256_file(ema_final_path)}, ema_diff={ema_final_diff:.6f})", flush=True)
    prefetch_exec.shutdown(wait=True)
    cpu_pool.shutdown(wait=True)
    if dev0 != "cpu": torch.cuda.empty_cache()
    return ema_final_path, False


def run_eval_b12_v2(args, weights_path: Path, dev0: str, gpu_ids: list[int], tile_batch: int) -> None:
    import torch

    metric_dir = os.path.dirname(find("metric.py", args.data_root))
    b12_csv = find("train_curves_b12.csv", args.data_root)
    b12_img = find("train_images_b12", args.data_root)
    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    seen80, fresh200, dev280, _ = split_b12_cohorts(sol_full, seed=args.seed)

    eval_df = dev280.copy()
    if args.eval_limit > 0:
        eval_df = eval_df.iloc[:min(args.eval_limit, len(eval_df))].reset_index(drop=True)
    cohort_tag = f"b12-dev{len(eval_df)}-nested"
    eval_df["Usage"] = "Public"

    eval_devs = [f"cuda:{i}" for i in gpu_ids] if dev0 != "cpu" else ["cpu"]
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if (isinstance(ckpt, dict) and "model" in ckpt) else ckpt
    if isinstance(ckpt, dict) and "raw_model" in ckpt and ckpt.get("sched_steps", 0) > 0:
        assert compute_ema_vs_raw_max_diff(ckpt["model"], ckpt["raw_model"]) > 0.0
    base_v2 = build_convnext_v2_unet(pretrained=False)
    base_v2.load_state_dict(state)
    base_v2.eval()
    v2_nets = [copy.deepcopy(base_v2).to(d).eval() for d in eval_devs]
    del base_v2, ckpt, state

    v1_nets = [None] * len(eval_devs)
    if args.v1_weights and Path(args.v1_weights).is_file():
        ck1 = torch.load(args.v1_weights, map_location="cpu", weights_only=False)
        st1 = ck1["model"] if (isinstance(ck1, dict) and "model" in ck1) else ck1
        base_v1 = build_resnet34d_unet(pretrained=False)
        base_v1.load_state_dict(st1)
        base_v1.eval()
        v1_nets = [copy.deepcopy(base_v1).to(d).eval() for d in eval_devs]
        del base_v1, ck1, st1
        print(f"Loaded v1 companion EMA for 1x v1 + 1x v2 ensemble eval: {args.v1_weights}", flush=True)
    gc.collect()

    tmp_prob_dir = Path("/tmp/rogii_v2_eval_prob")
    tmp_prob_dir.mkdir(parents=True, exist_ok=True)
    use_cache = args.eval_limit == 0
    w_sha = sha256_file(weights_path) if use_cache else ""
    prog_path = Path(args.out_dir) / "eval_dev280_v2_progress.pkl"

    worker_results: list[dict] = []
    diags_all: dict[str, list] = defaultdict(list)
    done_wids: set[str] = set()
    if use_cache and prog_path.is_file():
        try:
            pr = pickle.loads(prog_path.read_bytes())
            if isinstance(pr, dict) and pr.get("weights_sha256") == w_sha:
                worker_results = list(pr.get("worker_results", []))
                for k_d, lst in pr.get("diags", {}).items():
                    diags_all[k_d] = list(lst)
                done_wids = {str(r["wid"]) for r in worker_results}
                print(f"Resumed v2 dev280 eval: {len(done_wids)}/{len(eval_df)} wells.", flush=True)
        except Exception:
            pass

    work_q: queue.Queue = queue.Queue()
    for r in eval_df.itertuples(index=False):
        wid_s = str(r.id)
        if wid_s not in done_wids:
            work_q.put((wid_s, r.curves, getattr(r, "zone", "")))

    t_eval = time.time()
    cpu_pool = mp.get_context("spawn").Pool(processes=args.eval_workers, maxtasksperchild=8, initializer=_init_eval_worker, initargs=(metric_dir,))
    sem = threading.Semaphore(max(4, args.eval_workers * 2))
    lock = threading.Lock()
    prog_lock = threading.Lock()
    errors: list[BaseException] = []
    done_cnt = [len(done_wids)]

    def _gpu_driver(gi: int):
        while not errors:
            try:
                wid, gt_c, gt_z = work_q.get_nowait()
            except queue.Empty:
                break
            sem.acquire()
            img_p = os.path.join(b12_img, f"{wid}.tif")
            try:
                out_maps, diag = _predict_well_v2(img_p, v2_nets[gi], v1_nets[gi], eval_devs[gi], tile_batch, gt_c, gt_z)
                p_paths = {}
                for mk, arr_m in out_maps.items():
                    p_m = str(tmp_prob_dir / f"{wid}_{mk}.npy")
                    np.save(p_m, arr_m)
                    p_paths[mk] = p_m
                del out_maps
            except BaseException as exc:
                sem.release()
                with lock: errors.append(exc)
                break
            with lock:
                for kd, vd in diag.items():
                    diags_all[kd].append(vd)

            def _on_done(res):
                snap = None
                with lock:
                    worker_results.append(res)
                    done_cnt[0] += 1
                    cd = done_cnt[0]
                    if use_cache and (cd % 40 == 0 or cd == len(eval_df)):
                        snap = {"weights_sha256": w_sha, "worker_results": list(worker_results), "diags": dict(diags_all)}
                sem.release()
                if snap is not None:
                    with prog_lock:
                        _atomic_write_bytes(pickle.dumps(snap, protocol=pickle.HIGHEST_PROTOCOL), prog_path)
                if cd == 1 or cd % 25 == 0 or cd == len(eval_df):
                    print(f"  v2 Eval [{cohort_tag}] {cd}/{len(eval_df)} ({time.time() - t_eval:.1f}s)", flush=True)

            def _on_err(exc):
                with lock: errors.append(exc)
                sem.release()

            cpu_pool.apply_async(
                _eval_grid_worker_v2,
                ((wid, img_p, gt_c, gt_z, p_paths, EVAL_MASK_CONFIGS, EVAL_CAND_CONFS),),
                callback=_on_done, error_callback=_on_err,
            )

    threads = [threading.Thread(target=_gpu_driver, args=(gi,), daemon=True) for gi in range(len(eval_devs))]
    for th in threads: th.start()
    for th in threads: th.join()
    cpu_pool.close()
    cpu_pool.join()
    if errors:
        raise errors[0]

    by_wid = {r["wid"]: r for r in worker_results}
    ordered_wids = [str(w) for w in eval_df["id"] if str(w) in by_wid]
    rng = np.random.default_rng(args.seed)

    def _boot(vals):
        arr = np.asarray(vals, dtype=np.float64)
        bm = arr[rng.integers(0, len(arr), size=(10_000, len(arr)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return float(arr.mean()), float(bm.std(ddof=1)), float(lo), float(hi)

    def _paired(ref_map, cand_map):
        keys = [w for w in ordered_wids if ref_map.get(w) is not None and cand_map.get(w) is not None]
        diffs = np.array([cand_map[w] - ref_map[w] for w in keys], dtype=np.float64)
        bd = diffs[rng.integers(0, len(keys), size=(10_000, len(keys)))].mean(axis=1)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        return len(keys), float(np.mean([ref_map[w] for w in keys])), float(np.mean([cand_map[w] for w in keys])), float(diffs.mean()), float(bd.std(ddof=1)), float(lo), float(hi), float((bd > 0).mean())

    lines = [
        f"=== ROGII `v2 convnext_tiny` EVAL ({cohort_tag}, n={len(ordered_wids)}, weights={weights_path}, {(time.time()-t_eval)/60:.1f} min) ===",
        "\n=== 1. V2 NEURAL HEAD DIAGNOSTICS ON ISOLATED GT CURVES ===",
    ]
    for kd, lbl in (("c10_p", "center_10 p2x"), ("c15_p", "center_15 p2x"), ("val_iso", "valley_sep on iso GT"), ("tan_deg", "macro tangent err (deg)")):
        arr = np.concatenate([x for x in diags_all[kd] if len(x) > 0]) if diags_all[kd] else np.zeros(0, dtype=np.float32)
        if len(arr) > 0:
            q10, q50, q90 = np.percentile(arr, [10.0, 50.0, 90.0])
            lines.append(f"  {lbl:24s}: n={len(arr):8d} | mean={arr.mean():.4f} | p10={q10:.4f} | p50={q50:.4f} | p90={q90:.4f}")

    half_a, half_b = compute_nested_split_ids(ordered_wids, seen80["id"].astype(str).tolist(), fresh200["id"].astype(str).tolist(), eval_limit=args.eval_limit)
    modes = list(by_wid[ordered_wids[0]]["scores"].keys())
    nested_maps: dict[str, dict] = {}
    lines.append(f"\n=== 2. STRICT [NESTED] RESULTS (`[{cohort_tag}]`, `train_curves_b12.csv` / `curve_pq`) ===")
    for mk in modes:
        grid_pw = {}
        all_keys = [(cfg, cf) for cfg in EVAL_MASK_CONFIGS for cf in EVAL_CAND_CONFS]
        for key in all_keys:
            grid_pw[key] = {w: (by_wid[w]["scores"][mk][key][0] if by_wid[w]["scores"][mk][key] is not None else None) for w in ordered_wids}
        best_b = max(all_keys, key=lambda kk: np.mean([grid_pw[kk][w] for w in half_a if grid_pw[kk][w] is not None]))
        best_a = max(all_keys, key=lambda kk: np.mean([grid_pw[kk][w] for w in half_b if grid_pw[kk][w] is not None]))
        best_full = max(all_keys, key=lambda kk: np.mean([grid_pw[kk][w] for w in ordered_wids if grid_pw[kk][w] is not None]))
        nmap = {w: (grid_pw[best_a][w] if w in half_a else grid_pw[best_b][w]) for w in ordered_wids}
        nested_maps[mk] = nmap
        ndet = np.array([by_wid[w]["scores"][mk][best_a if w in half_a else best_b] for w in ordered_wids if nmap[w] is not None], dtype=np.float64)
        nm, nse, nlo, nhi = _boot([v for v in nmap.values() if v is not None])
        lines.append(
            f"  {mk:12s} [{cohort_tag}]: curve_pq={nm:.4f} (SE={nse:.4f}, CI=[{nlo:.4f}, {nhi:.4f}]) | "
            f"pairs={ndet[:,1].mean():.2f}, missed={ndet[:,2].mean():.2f}, spur={ndet[:,3].mean():.2f} | A={best_a} B={best_b} full={best_full}"
        )

    if "v1_ref" in nested_maps:
        lines.append("\n=== 3. PAIRED BOOTSTRAP DELTAS VS `v1_ref` [NESTED] ===")
        for mk in modes:
            if mk == "v1_ref": continue
            np_c, rm, cm, d, se, lo, hi, pval = _paired(nested_maps["v1_ref"], nested_maps[mk])
            lines.append(f"  {mk:12s} vs v1_ref (n={np_c}): {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "eval_dev280_v2_report.txt"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description="Colab A100 v2 convnext_tiny 10-ch multi-task training & dev280 nested eval")
    ap.add_argument("--mode", choices=["train", "eval", "both"], default="both")
    ap.add_argument("--data-root", default=os.environ.get("ROGII_DATA_ROOT", "data"))
    ap.add_argument("--out-dir", default="work/checkpoints/convnext_tiny_v2_b01_b10")
    ap.add_argument("--batches", default=",".join(DEFAULT_BATCHES))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--wells-per-epoch", type=int, default=0)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--eval-workers", type=int, default=8)
    ap.add_argument("--save-every-chunks", type=int, default=40)
    ap.add_argument("--stop-after-chunks", type=int, default=0)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--weights", default="")
    ap.add_argument("--v1-weights", default="")
    ap.add_argument("--seed", type=int, default=SEED)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    dev0, gpu_ids, micro_batch, grad_accum, tile_batch = select_devices(args.gpus)
    log_reproducibility_manifest(args, dev0, gpu_ids)
    stopped_early = False
    if args.mode in ("train", "both"):
        w_path, stopped_early = run_training(args, dev0, gpu_ids, micro_batch, grad_accum)
    else:
        w_path = Path(args.weights) if args.weights else (Path(args.out_dir) / FINAL_EMA_NAME)
        if not w_path.is_file():
            raise FileNotFoundError(f"v2 weights not found: {w_path}")
    if stopped_early:
        sys.exit(0)
    if args.mode in ("eval", "both"):
        run_eval_b12_v2(args, w_path, dev0, gpu_ids, tile_batch)
