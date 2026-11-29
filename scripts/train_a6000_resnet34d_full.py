# Full RTX A6000 / Workstation Training, Resume, `[b12-dev280]` Nested Eval & Submission Pipeline
# Pure retraining isolation vs `v1`:
#   - Same `resnet34d` + BatchNorm + SiLU + `sigma_c=1.5` + `zone_loss` + `EMA(0.998)` + `LR=8e-4`
#   - Trained on 100% of `b01..b10` wells for 6 epochs (`b11` reserved for Ranker, `b12` strictly held out)
#   - Fixes v1 truncation: aligned 6-epoch `OneCycleLR`, distinct per-epoch well orders, active-region V/H flips
#   - Atomic per-epoch & periodic mid-epoch checkpoints with exact `--resume`
#   - Post-training `[nested]` (`140 -> 140`) evaluation ONLY on `dev280` (`seen80 + fresh200`), keeping `holdout135` locked.
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import multiprocessing as mp
import os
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
import zipfile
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

BACKBONE = "resnet34d"
CROP_H, CROP_W = 768, 1792
OVERLAP = 64
CORE_H, CORE_W = CROP_H - 2 * OVERLAP, CROP_W - 2 * OVERLAP  # 640, 1664
RAMP_PX = 2 * OVERLAP  # 128

DEFAULT_BATCHES = tuple(f"b{i:02d}" for i in range(1, 11))  # b01..b10 ONLY
FORBIDDEN_TRAIN_BATCHES = {"b11", "b12"}
CROPS_PER_WELL, POS_CROPS = 6, 4
EPOCHS = 6
WELL_CHUNK = 16
LR = 8e-4
WEIGHT_DECAY = 1e-3
EMA_DECAY = 0.998
SEED = 2026
SEEN80_LIMIT = 80
FRESH200_LIMIT = 200

MAX_CURVES, MAX_POINTS, INF = 300, 4_800_000, 1e6
REEB_MAX_STEM_H = 1200
REEB_MAX_SUPER_H = 1500
REEB_MAX_HOPS = 8
REEB_MAX_SUPER_DEG = 28
REEB_RESIDUAL_CAPS = True
REEB_GAP_MAX = 2500.0
REEB_GAP_DX_BASE = 20.0
REEB_GAP_DX_SLOPE = 0.08

# Expanded grid so (0.50, 0.30) and min_conf=0.72 sit strictly in the interior
EVAL_MASK_CONFIGS = [
    (0.36, 0.20),
    (0.45, 0.25),
    (0.50, 0.30),
    (0.55, 0.35),
    (0.60, 0.35),
    (0.60, 0.42),
    (0.65, 0.42),
]
EVAL_CAND_CONFS = [0.60, 0.68, 0.74, 0.80, 0.85]


def find(name: str, root: str) -> str:
    for dp, dns, fns in os.walk(root):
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
    """Deterministic 3-way partition of b12: seen80 + fresh200 = dev280, plus locked holdout135."""
    seen80 = sol_full.sample(min(SEEN80_LIMIT, len(sol_full)), random_state=seed).reset_index(drop=True)
    seen_ids = set(seen80["id"].astype(str))
    pool = sol_full[~sol_full["id"].astype(str).isin(seen_ids)]
    fresh200 = pool.sample(min(FRESH200_LIMIT, len(pool)), random_state=seed).reset_index(drop=True)
    dev280 = pd.concat([seen80, fresh200], ignore_index=True)
    dev_ids = set(dev280["id"].astype(str))
    holdout135 = sol_full[~sol_full["id"].astype(str).isin(dev_ids)].reset_index(drop=True)
    return seen80, fresh200, dev280, holdout135


def build_epoch_orders(n_wells: int, epochs: int, seed: int = SEED) -> np.ndarray:
    """Distinct per-epoch permutations so 100% full-batch epochs do not repeat identical order."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n_wells) for _ in range(epochs)], axis=0).astype(np.int64)


def _copy_and_fsync(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as sfp, open(dst, "wb") as dfp:
        shutil.copyfileobj(sfp, dfp, length=4 * 1024 * 1024)
        dfp.flush()
        os.fsync(dfp.fileno())


def _atomic_write_bytes(data: bytes, path: Path) -> None:
    stage_tmp = Path(tempfile.gettempdir()) / f".rogii_stage_{os.getpid()}_{threading.get_ident()}_{path.name}.tmp"
    dst_tmp = Path(f"{path}.tmp")
    try:
        stage_tmp.write_bytes(data)
        if stage_tmp.stat().st_size <= 0:
            raise RuntimeError(f"Empty staging file for {path}")
        _copy_and_fsync(stage_tmp, dst_tmp)
        os.replace(dst_tmp, path)
    finally:
        if stage_tmp.exists():
            stage_tmp.unlink(missing_ok=True)
        if dst_tmp.exists():
            dst_tmp.unlink(missing_ok=True)


def atomic_torch_save(payload: dict, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    stage_tmp = Path(tempfile.gettempdir()) / f".rogii_stage_{os.getpid()}_{threading.get_ident()}_{path.name}.tmp"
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
    """Load the newest valid checkpoint, falling back `last.pt` -> `last_prev.pt` -> `epoch_*.pt`."""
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
                raise ValueError(f"Invalid checkpoint structure in {cand} (missing 'model'/'raw_model')")
            if failures:
                prev_err = "; ".join(f"{p.name}: {e}" for p, e in failures)
                print(f"WARN: Failed loading primary checkpoint ({prev_err}); fell back cleanly to {cand}", flush=True)
            return cand, ckpt
        except Exception as exc:
            failures.append((cand, exc))

    if explicit_resume:
        raise failures[0][1]
    prev_err = "; ".join(f"{p.name}: {e}" for p, e in failures)
    raise RuntimeError(f"All auto-resume checkpoint candidates in {out_dir} failed to load ({prev_err})")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def compute_ema_vs_raw_max_diff(ema_sd: dict, raw_sd: dict) -> float:
    """Return max absolute difference across floating-point parameters/buffers between EMA and raw weights."""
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
    """Return disjoint non-empty `(half_a, half_b)` ID sets for nested 2-fold evaluation."""
    if eval_limit > 0:
        if len(ordered_wids) < 2:
            raise ValueError(f"Need at least 2 wells for nested split, got {len(ordered_wids)}")
        mid = max(1, len(ordered_wids) // 2)
        half_a = set(ordered_wids[:mid])
        half_b = set(ordered_wids[mid:])
        return half_a, half_b
    half_a = set(seen80_ids[:40]) | set(fresh200_ids[:100])
    half_b = set(ordered_wids) - half_a
    return half_a, half_b


def log_reproducibility_manifest(args, dev0: str, gpu_ids: list[int]) -> Path:
    """Record git commit, seed, library versions, GPU selection, and disk free space (Rule B.7)."""
    import torch
    import timm
    import scipy

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]
    try:
        git_commit = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        git_dirty = bool(subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
    except Exception:
        git_commit = "unknown"
        git_dirty = None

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

    print("=== REPRODUCIBILITY MANIFEST (Rule B.7) ===", flush=True)
    print(
        f"  git={git_commit[:12]} (dirty={git_dirty}) | seed={args.seed} | dev0={dev0} (gpus={gpu_ids}) | "
        f"torch={torch.__version__} cuda={torch.version.cuda} timm={timm.__version__} numpy={np.__version__}",
        flush=True,
    )
    print(
        f"  disk_free: out_dir={disk_out_gb:.1f} GB, data={disk_data_gb:.1f} GB, /tmp={disk_tmp_gb:.1f} GB | saved {manifest_path}",
        flush=True,
    )
    if disk_out_gb < 6.0:
        raise RuntimeError(f"Insufficient disk space in {out_dir}: {disk_out_gb:.2f} GB free (need >= 6.0 GB).")
    if disk_tmp_gb < 3.0:
        raise RuntimeError(f"Insufficient disk space in /tmp: {disk_tmp_gb:.2f} GB free (need >= 3.0 GB).")
    return manifest_path


def select_devices(gpus_arg: str = "auto") -> tuple[str, list[int], int, int, int]:
    """Select GPU(s) safely: never throttle RTX A6000 (48 GB) in DataParallel with a smaller GPU."""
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
            print(
                f"Heterogeneous VRAM detected -> selecting single largest GPU [{best_i}] {infos[best_i][1]} ({infos[best_i][2]:.1f} GB).",
                flush=True,
            )
        else:
            sel = list(range(n_vis))
    else:
        sel = [int(x.strip()) for x in gpus_arg.split(",") if x.strip()]
        if not sel:
            raise ValueError(f"Invalid --gpus specification: {gpus_arg}")

    torch.cuda.set_device(sel[0])
    dev0 = f"cuda:{sel[0]}"
    if len(sel) == 1:
        vram_gb = infos[sel[0]][2]
        if vram_gb >= 22.0:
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
    """Liang-Barsky segment clipping preventing int16/int32 OpenCV overflow on tall wells."""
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


def build_crop_targets_f16(parsed_curves, z_arr, x0, y0, crop_w=CROP_W, crop_h=CROP_H, sigma_c=1.5, sigma_j=2.5):
    zone_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    for zx0, zy0, zx1, zy1 in z_arr:
        ix0, iy0 = max(0, int(np.floor(zx0 - x0))), max(0, int(np.floor(zy0 - y0)))
        ix1, iy1 = min(crop_w, int(np.ceil(zx1 - x0))), min(crop_h, int(np.ceil(zy1 - y0)))
        if ix1 > ix0 and iy1 > iy0:
            zone_mask[iy0:iy1, ix0:ix1] = 1

    raw_1px = np.zeros((crop_h, crop_w), dtype=np.uint8)
    junc_count = np.zeros((crop_h, crop_w), dtype=np.uint16)
    touched_j = np.zeros((crop_h, crop_w), dtype=np.uint8)
    c2 = np.zeros((crop_h, crop_w), dtype=np.float32)
    s2 = np.zeros((crop_h, crop_w), dtype=np.float32)

    x_lo, x_hi = float(x0) - 16.0, float(x0 + crop_w) + 16.0
    y_lo, y_hi = float(y0) - 16.0, float(y0 + crop_h) + 16.0
    bx_max, by_max = float(crop_w + 8), float(crop_h + 8)

    for parts in parsed_curves:
        touched_j.fill(0)
        has_any = False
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
                cv2.line(raw_1px, pa, pb, 1, thickness=1, lineType=cv2.LINE_8)
                cv2.line(touched_j, pa, pb, 1, thickness=5, lineType=cv2.LINE_8)
                has_any = True
                ux, uy = float(diffs[s_idx, 0] / nrm), float(diffs[s_idx, 1] / nrm)
                cv2.line(c2, pa, pb, float(ux * ux - uy * uy), thickness=4, lineType=cv2.LINE_8)
                cv2.line(s2, pa, pb, float(2.0 * ux * uy), thickness=4, lineType=cv2.LINE_8)
        if has_any:
            junc_count += touched_j

    zf = zone_mask.astype(np.float32)
    if raw_1px.any():
        dc = cv2.distanceTransform(1 - raw_1px, cv2.DIST_L2, 5)
        cm = (np.exp(-0.5 * (dc / sigma_c) ** 2) * (dc <= 3.5 * sigma_c)).astype(np.float32) * zf
    else:
        cm = np.zeros((crop_h, crop_w), dtype=np.float32)

    js = (junc_count >= 2).astype(np.uint8)
    if js.any():
        dj = cv2.distanceTransform(1 - js, cv2.DIST_L2, 5)
        jm = (np.exp(-0.5 * (dj / sigma_j) ** 2) * (dj <= 3.0 * sigma_j)).astype(np.float32) * zf
    else:
        jm = np.zeros((crop_h, crop_w), dtype=np.float32)

    invalid = (junc_count >= 2) | (zone_mask == 0)
    c2[invalid] = 0.0
    s2[invalid] = 0.0
    return np.stack([cm, jm, c2, s2], axis=0).astype(np.float16), zone_mask[None, :, :]


def worker_sample_well(args):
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

    xs = np.full((CROPS_PER_WELL, CROP_H, CROP_W, 4), 255, dtype=np.uint8)
    tg = np.zeros((CROPS_PER_WELL, 4, CROP_H, CROP_W), dtype=np.float16)
    zm = np.zeros((CROPS_PER_WELL, 1, CROP_H, CROP_W), dtype=np.uint8)
    hw = np.zeros((CROPS_PER_WELL, 2), dtype=np.int16)
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)

    for k in range(CROPS_PER_WELL):
        if k < POS_CROPS and len(pts_cat) > 0:
            pt = pts_cat[rng.integers(len(pts_cat))]
            off_x = _safe_randint(rng, 64, max(65, CROP_W - 64))
            off_y = _safe_randint(rng, 64, max(65, CROP_H - 64))
            x0 = int(pt[0]) - off_x if W > CROP_W else 0
            y0 = int(pt[1]) - off_y if H > CROP_H else 0
        else:
            zr = z_arr[rng.integers(len(z_arr))]
            if W > CROP_W:
                lo_x = max(0, min(int(zr[0]) - 32, W - CROP_W))
                hi_x = max(lo_x + 1, min(W - CROP_W + 1, max(1, int(zr[2]))))
                x0 = _safe_randint(rng, lo_x, hi_x)
            else:
                x0 = 0
            if H > CROP_H:
                lo_y = max(0, min(int(zr[1]), H - CROP_H))
                hi_y = max(lo_y + 1, min(H - CROP_H + 1, max(1, int(zr[3]))))
                y0 = _safe_randint(rng, lo_y, hi_y)
            else:
                y0 = 0
        x0 = max(0, min(x0, max(0, W - CROP_W)))
        y0 = max(0, min(y0, max(0, H - CROP_H)))
        hh, ww = min(CROP_H, H - y0), min(CROP_W, W - x0)
        hw[k, 0] = hh
        hw[k, 1] = ww
        xs[k, :hh, :ww, :3] = img[y0:y0 + hh, x0:x0 + ww]
        xs[k, :, :ww, 3] = gx_lut[x0:x0 + ww][None, :]
        tg[k], zm[k] = build_crop_targets_f16(parsed_curves, z_arr, x0, y0)
    del img
    return xs, tg, zm, hw


def flip_active_crops_np(
    x_batch: np.ndarray,
    tg_batch: np.ndarray,
    zm_batch: np.ndarray,
    hw_batch: np.ndarray,
    do_vflip: bool = False,
    do_hflip: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flip RGB/targets/zone strictly inside each crop's active [:hh, :ww] region."""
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
            tg[i, 3, :hh, :ww] = -tg[i, 3, :hh, :ww]
            zm[i, :, :hh, :ww] = zm[i, :, :hh, :ww][:, ::-1, :]
        if do_hflip:
            x[i, :hh, :ww, :3] = x[i, :hh, :ww, :3][:, ::-1, :]
            x[i, :, :ww, 3] = np.uint8(255) - x[i, :, :ww, 3][:, ::-1]
            tg[i, :, :hh, :ww] = tg[i, :, :hh, :ww][:, :, ::-1]
            tg[i, 3, :hh, :ww] = -tg[i, 3, :hh, :ww]
            zm[i, :, :hh, :ww] = zm[i, :, :hh, :ww][:, :, ::-1]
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
    """Exact optimizer step count matching the chunk/micro-batch/grad-accum loop."""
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


def build_resnet34d_unet(pretrained: bool = True):
    """Exact FullRes `resnet34d` UNet (BatchNorm2d + SiLU) matching `v1`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm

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
        def __init__(self, backbone="resnet34d", is_pretrained=True):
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
            feats = self.encoder((rgb - mean) / std)
            h = feats[-1]
            for idx, blk in enumerate(self.dec):
                sk = feats[len(feats) - 2 - idx]
                h = blk(torch.cat([F.interpolate(h, size=sk.shape[-2:], mode="bilinear", align_corners=False), sk], dim=1))
            if h.shape[-2:] != s2.shape[-2:]:
                h = F.interpolate(h, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            h = self.fuse_s2(torch.cat([h, s2], dim=1))
            h = self.fuse_s1(torch.cat([F.interpolate(h, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
            return self.head(h)

    return FullResTimmUNet(BACKBONE, is_pretrained=pretrained)


# --- Tile Logit Blending, Orientation Audit & Windowed Spurious Breakdown ---

def make_tile_blend_weights(
    hh: int,
    ww: int,
    top_ramp: bool,
    bot_ramp: bool,
    left_ramp: bool,
    right_ramp: bool,
    ramp_px: int = RAMP_PX,
    min_w: float = 0.05,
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


class BlendStripAccumulatorSingle:
    """Single-buffer bounded-RAM rolling logit accumulator (2x V-flip TTA)."""

    def __init__(self, H: int, W: int, ov: int = OVERLAP, th: int = CORE_H, ramp_px: int = RAMP_PX):
        self.H = int(H)
        self.W = int(W)
        self.ov = int(ov)
        self.th = int(th)
        self.ramp_px = int(ramp_px)
        self.band_h = min(self.H, self.th + 4 * self.ov)
        self.strip_y0 = 0
        self.acc2 = np.zeros((self.band_h, self.W), dtype=np.float64)
        self.w_acc = np.zeros((self.band_h, self.W), dtype=np.float64)
        self.prob2x = np.zeros((self.H, self.W), dtype=np.uint8)

    def add_tile(
        self,
        y0: int,
        x0: int,
        logit2_hw: np.ndarray,
        top_ramp: bool,
        bot_ramp: bool,
        left_ramp: bool,
        right_ramp: bool,
    ) -> None:
        hh, ww = logit2_hw.shape
        ry0 = y0 - self.strip_y0
        ry1 = ry0 + hh
        if ry0 < 0 or ry1 > self.band_h:
            raise ValueError(f"Tile [{y0}:{y0 + hh}] exceeds strip [{self.strip_y0}:{self.strip_y0 + self.band_h}]")
        w = make_tile_blend_weights(hh, ww, top_ramp, bot_ramp, left_ramp, right_ramp, ramp_px=self.ramp_px)
        self.acc2[ry0:ry1, x0:x0 + ww] += w * logit2_hw
        self.w_acc[ry0:ry1, x0:x0 + ww] += w

    def flush_up_to(self, y_ready: int) -> None:
        y_ready = min(self.H, max(self.strip_y0, int(y_ready)))
        n_rows = y_ready - self.strip_y0
        if n_rows <= 0:
            return
        w_sub = np.maximum(self.w_acc[:n_rows], 1e-6)
        l2 = np.clip(self.acc2[:n_rows] / w_sub, -20.0, 20.0)
        p2 = 1.0 / (1.0 + np.exp(-l2))
        self.prob2x[self.strip_y0:y_ready] = np.clip(np.rint(p2 * 255.0), 0.0, 255.0).astype(np.uint8)
        tail = self.band_h - n_rows
        if tail > 0:
            self.acc2[:tail] = self.acc2[n_rows:]
            self.w_acc[:tail] = self.w_acc[n_rows:]
        self.acc2[tail:] = 0.0
        self.w_acc[tail:] = 0.0
        self.strip_y0 = y_ready

    def finish(self) -> np.ndarray:
        self.flush_up_to(self.H)
        return self.prob2x


def _split_segments_in_zones(curves_list: list, zones_arr: np.ndarray, step_px: float = 4.0) -> list[np.ndarray]:
    per_curve: list[np.ndarray] = []
    for c in curves_list:
        bufs: list[np.ndarray] = []
        cur: list = []
        for pt in list(c) + [None]:
            if pt is None:
                if len(cur) >= 2:
                    arr = np.asarray(cur, dtype=np.float64)
                    diffs = arr[1:] - arr[:-1]
                    segs = np.hypot(diffs[:, 0], diffs[:, 1])
                    for s_i, sl in enumerate(segs.tolist()):
                        if sl < 1e-6:
                            continue
                        ux, uy = float(diffs[s_i, 0] / sl), float(diffs[s_i, 1] / sl)
                        n_sub = max(2, int(np.ceil(sl / step_px)) + 1)
                        xs_s = np.linspace(arr[s_i, 0], arr[s_i + 1, 0], n_sub)
                        ys_s = np.linspace(arr[s_i, 1], arr[s_i + 1, 1], n_sub)
                        if len(zones_arr) > 0:
                            in_z = (
                                (xs_s[:, None] >= zones_arr[:, 0][None, :])
                                & (xs_s[:, None] <= zones_arr[:, 2][None, :])
                                & (ys_s[:, None] >= zones_arr[:, 1][None, :])
                                & (ys_s[:, None] <= zones_arr[:, 3][None, :])
                            ).any(axis=1)
                        else:
                            in_z = np.ones(len(xs_s), dtype=bool)
                        if in_z.any():
                            k = int(in_z.sum())
                            bufs.append(
                                np.column_stack([
                                    xs_s[in_z],
                                    ys_s[in_z],
                                    np.full(k, ux, dtype=np.float64),
                                    np.full(k, uy, dtype=np.float64),
                                ])
                            )
                cur = []
            else:
                cur.append(pt)
        if bufs:
            per_curve.append(np.vstack(bufs))
    return per_curve


def sample_gt_orientation_points(
    curves_list: list,
    zones_arr: np.ndarray,
    step_px: float = 4.0,
    excl_junc_px: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    per_curve = _split_segments_in_zones(curves_list, zones_arr, step_px=step_px)
    if not per_curve:
        ef, eb = np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
        return ef, ef, ef, ef, eb
    trees = [cKDTree(arr[:, :2]) for arr in per_curve]
    bboxes = [(arr[:, 0].min(), arr[:, 1].min(), arr[:, 0].max(), arr[:, 1].max()) for arr in per_curve]
    kept = []
    pad = float(excl_junc_px) + 1.0
    for i, arr in enumerate(per_curve):
        keep = np.ones(len(arr), dtype=bool)
        if excl_junc_px > 0.0:
            ix0, iy0, ix1, iy1 = bboxes[i]
            for j, (jx0, jy0, jx1, jy1) in enumerate(bboxes):
                if i == j or ix1 < jx0 - pad or ix0 > jx1 + pad or iy1 < jy0 - pad or iy0 > jy1 + pad:
                    continue
                d, _ = trees[j].query(arr[:, :2], k=1)
                keep &= d > excl_junc_px
                if not keep.any():
                    break
        if keep.any():
            kept.append(arr[keep])
    if not kept:
        ef, eb = np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
        return ef, ef, ef, ef, eb
    cat = np.vstack(kept)
    ux, uy = cat[:, 2], cat[:, 3]
    return cat[:, 0], cat[:, 1], ux * ux - uy * uy, 2.0 * ux * uy, (np.abs(ux) > 0.7071067811865476)


def compute_orientation_error_deg(c2_pred: np.ndarray, s2_pred: np.ndarray, c2_gt: np.ndarray, s2_gt: np.ndarray) -> np.ndarray:
    nrm = np.maximum(np.hypot(c2_pred, s2_pred), 1e-6)
    dot = np.clip((c2_pred / nrm) * c2_gt + (s2_pred / nrm) * s2_gt, -1.0, 1.0)
    return 0.5 * np.degrees(np.arccos(dot))


def _curve_to_segments(curves_list: list) -> list:
    out = []
    for c in curves_list:
        parts, cur = [], []
        for pt in list(c) + [None]:
            if pt is None:
                if len(cur) >= 2:
                    arr = np.asarray(cur, dtype=np.float64)
                    p0, p1 = arr[:-1], arr[1:]
                    sl = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
                    nz = sl >= 1e-6
                    if nz.any():
                        p0, p1, sl = p0[nz], p1[nz], sl[nz]
                        bbox = (
                            float(min(p0[:, 0].min(), p1[:, 0].min())),
                            float(min(p0[:, 1].min(), p1[:, 1].min())),
                            float(max(p0[:, 0].max(), p1[:, 0].max())),
                            float(max(p0[:, 1].max(), p1[:, 1].max())),
                        )
                        parts.append((p0, p1, sl, bbox))
                cur = []
            else:
                cur.append(pt)
        if parts:
            out.append(parts)
    return out


def _resample_pre_split_in_rect(pre_curves: list, rx0: float, ry0: float, rx1: float, ry1: float, step_px: float = 2.0) -> list[np.ndarray]:
    res: list[np.ndarray] = []
    for parts in pre_curves:
        pts_acc, arc_acc = [], 0.0
        for p0, p1, sl, (bx0, by0, bx1, by1) in parts:
            if bx1 < rx0 or bx0 > rx1 or by1 < ry0 or by0 > ry1:
                continue
            in_b = (
                (np.maximum(p0[:, 0], p1[:, 0]) >= rx0)
                & (np.minimum(p0[:, 0], p1[:, 0]) <= rx1)
                & (np.maximum(p0[:, 1], p1[:, 1]) >= ry0)
                & (np.minimum(p0[:, 1], p1[:, 1]) <= ry1)
            )
            for idx in np.flatnonzero(in_b).tolist():
                seg_l = float(sl[idx])
                n_sub = max(2, int(np.ceil(seg_l / step_px)) + 1)
                xs_s = np.linspace(p0[idx, 0], p1[idx, 0], n_sub)
                ys_s = np.linspace(p0[idx, 1], p1[idx, 1], n_sub)
                in_r = (xs_s >= rx0) & (xs_s <= rx1) & (ys_s >= ry0) & (ys_s <= ry1)
                if in_r.any():
                    pts_acc.append(np.column_stack([xs_s[in_r], ys_s[in_r]]))
                    arc_acc += seg_l * float(in_r.mean())
        if arc_acc >= 50.0 and pts_acc:
            res.append(np.vstack(pts_acc))
    return res


def analyze_spurious_windowed_single_well(
    gt_curves: list,
    pred_curves: list,
    zones_arr: np.ndarray,
    img: np.ndarray,
    win_h: int = 1600,
    tau: float = 4.0,
    step_px: float = 2.0,
) -> dict[str, int]:
    H, W = img.shape[:2]
    if zones_arr.ndim != 2 or len(zones_arr) == 0:
        zones_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    gt_pre = _curve_to_segments(gt_curves)
    pr_pre = _curve_to_segments(pred_curves)
    out = {
        "n_windows": 0, "n_gt_win": 0, "n_pred_win": 0, "n_matched_win": 0,
        "frag_of_matched_gt": 0, "frag_of_unmatched_gt": 0, "grid_line": 0, "unannotated_ink": 0, "bg_noise": 0,
    }
    for zx0, zy0, zx1, zy1 in zones_arr.tolist():
        if zx1 <= zx0 or zy1 <= zy0:
            continue
        wy0 = float(zy0)
        while wy0 < zy1 - 1e-6:
            wy1 = min(float(zy1), wy0 + float(win_h))
            out["n_windows"] += 1
            gt_pts = _resample_pre_split_in_rect(gt_pre, float(zx0), wy0, float(zx1), wy1, step_px=step_px)
            pr_pts = _resample_pre_split_in_rect(pr_pre, float(zx0), wy0, float(zx1), wy1, step_px=step_px)
            out["n_gt_win"] += len(gt_pts)
            out["n_pred_win"] += len(pr_pts)
            if not pr_pts:
                wy0 = wy1
                continue
            gt_trees = [cKDTree(g) for g in gt_pts]
            all_gt_tree = cKDTree(np.vstack(gt_pts)) if gt_pts else None
            gt_bboxes = [(g[:, 0].min(), g[:, 1].min(), g[:, 0].max(), g[:, 1].max()) for g in gt_pts]
            cands, p_meta = [], []
            for p_idx, pp in enumerate(pr_pts):
                prec_gt = float((all_gt_tree.query(pp, k=1)[0] <= tau).mean()) if all_gt_tree is not None else 0.0
                px0, py0 = float(pp[:, 0].min()), float(pp[:, 1].min())
                px1, py1 = float(pp[:, 0].max()), float(pp[:, 1].max())
                ys_i = np.clip(np.rint(pp[:, 1]).astype(np.int32), 0, H - 1)
                xs_i = np.clip(np.rint(pp[:, 0]).astype(np.int32), 0, W - 1)
                dark_ink = float((img[ys_i, xs_i].min(axis=1) < 210).mean())
                best_g_idx, best_prec_g, p_tree = None, 0.0, None
                for g_idx, (gx0, gy0, gx1, gy1) in enumerate(gt_bboxes):
                    if px1 < gx0 - 8.0 or px0 > gx1 + 8.0 or py1 < gy0 - 8.0 or py0 > gy1 + 8.0:
                        continue
                    prec_g = float((gt_trees[g_idx].query(pp, k=1)[0] <= tau).mean())
                    if prec_g > best_prec_g:
                        best_prec_g, best_g_idx = prec_g, g_idx
                    if prec_g < 0.15:
                        continue
                    if p_tree is None:
                        p_tree = cKDTree(pp)
                    rec_g = float((p_tree.query(gt_pts[g_idx], k=1)[0] <= tau).mean())
                    f_val = (2.0 * prec_g * rec_g / (prec_g + rec_g)) if (prec_g + rec_g) > 0.0 else 0.0
                    if f_val >= 0.50:
                        cands.append((f_val, p_idx, g_idx))
                p_meta.append((prec_gt, best_g_idx, px1 - px0, py1 - py0, dark_ink))
            cands.sort(key=lambda t: -t[0])
            matched_p, matched_g = set(), set()
            for _, p_idx, g_idx in cands:
                if p_idx not in matched_p and g_idx not in matched_g:
                    matched_p.add(p_idx)
                    matched_g.add(g_idx)
            out["n_matched_win"] += len(matched_p)
            for p_idx, (prec_gt, best_g_idx, x_span, y_span, dark_ink) in enumerate(p_meta):
                if p_idx in matched_p:
                    continue
                if prec_gt >= 0.45:
                    if best_g_idx is not None and best_g_idx in matched_g:
                        out["frag_of_matched_gt"] += 1
                    else:
                        out["frag_of_unmatched_gt"] += 1
                elif x_span <= 10.0 or y_span <= 10.0:
                    out["grid_line"] += 1
                elif dark_ink >= 0.35:
                    out["unannotated_ink"] += 1
                else:
                    out["bg_noise"] += 1
            wy0 = wy1
    return out


# --- Embedded Finalized Reeb Extractor (`src/tracker_reeb.py`) ---

def cap_part_length(poly: list, max_len: float = 1_500_000.0) -> list:
    out, cur, cur_len = [], [], 0.0
    for pt in poly:
        if pt is None:
            if len(cur) >= 2:
                if out:
                    out.append(None)
                out.extend(cur)
            cur, cur_len = [], 0.0
            continue
        if not cur:
            cur, cur_len = [pt], 0.0
            continue
        prev = cur[-1]
        seg = float(np.hypot(pt[0] - prev[0], pt[1] - prev[1]))
        if len(cur) >= 2 and cur_len + seg > max_len:
            if out:
                out.append(None)
            out.extend(cur)
            cur, cur_len = [prev, pt], seg
        else:
            cur.append(pt)
            cur_len += seg
    if len(cur) >= 2:
        if out:
            out.append(None)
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
    in_deg = np.array([len(lst) for lst in in_edges], dtype=np.int32)
    out_deg = np.array([len(lst) for lst in out_edges], dtype=np.int32)
    return in_edges, out_edges, in_deg, out_deg, np.array(e_u, dtype=np.int32), np.array(e_v, dtype=np.int32)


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

        def _median_rgb(sel_runs: list[int]) -> np.ndarray:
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
            if out_deg[cur] != 1:
                break
            nxt = out_edges[cur][0]
            if is_junc[nxt] or visited[nxt]:
                break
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


def format_curves_at_conf(scored_list: list[tuple[float, float, list]], min_conf: float, linear_rank: bool = True) -> list:
    items = (
        sorted((t for t in scored_list if t[0] >= min_conf), key=lambda t: -(t[0] * t[1]))
        if linear_rank
        else [t for t in scored_list if t[0] >= min_conf]
    )
    out, total_pts = [], 0
    for _, _, poly in items:
        poly = cap_part_length(poly)
        n_pts = sum(1 for pt in poly if pt is not None)
        if n_pts < 2 or len(out) >= MAX_CURVES:
            continue
        if total_pts + n_pts > MAX_POINTS:
            break
        out.append(poly)
        total_pts += n_pts
    return out


def _extract_reeb_core(
    fg: np.ndarray,
    image: np.ndarray | None = None,
    prob_u8: np.ndarray | None = None,
    absorb_h: int = 8,
    stub_h: int = 3,
    max_stem_h: int = REEB_MAX_STEM_H,
    max_super_zone_h: int = REEB_MAX_SUPER_H,
    max_hops: int = REEB_MAX_HOPS,
    max_super_deg: int = REEB_MAX_SUPER_DEG,
    enable_residual_caps: bool = REEB_RESIDUAL_CAPS,
    vel_win: int = 8,
    max_zone_cost: float = 12.0,
    min_track_len: float = 120.0,
    gap_max: float = REEB_GAP_MAX,
    gap_dx_base: float = REEB_GAP_DX_BASE,
    gap_dx_slope: float = REEB_GAP_DX_SLOPE,
    col_max: float = 110.0,
    dp_tol: float = 1.0,
) -> list[tuple[float, float, list]]:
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
            if out_deg[cur] != 1:
                break
            nxt = out_edges[cur][0]
            if is_junc[nxt] or visited_init[nxt]:
                break
            cur = nxt
        top_junc = (in_deg[chain[0]] == 1) and is_junc[in_edges[chain[0]][0]]
        bot_junc = (out_deg[chain[-1]] == 1) and is_junc[out_edges[chain[-1]][0]]
        if top_junc and bot_junc and len(chain) <= absorb_h:
            is_junc[chain] = True
        elif (top_junc or bot_junc) and (in_deg[chain[0]] == 0 or out_deg[chain[-1]] == 0) and len(chain) <= stub_h:
            is_junc[chain] = True
    j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out = _build_zones_and_chains(
        is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr
    )
    if n_zones > 1 and max_stem_h > absorb_h:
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
                    if hops >= max_hops:
                        continue
                    for cid in z_out[z_cur]:
                        if mult[cid] >= 4 or len(chains_runs[cid]) > max_stem_h:
                            continue
                        z_nxt = c_out_z[cid]
                        if z_nxt < 0 or z_nxt in visited_z or int(z_ymax[z_nxt]) - int(z_ymin[z_src]) > max_super_zone_h:
                            continue
                        new_path = path + [cid]
                        if f_out[z_nxt] > f_in[z_nxt]:
                            best_path = (z_nxt, new_path); break
                        visited_z.add(z_nxt); q.append((z_nxt, hops + 1, new_path))
                    if best_path is not None:
                        break
                if best_path is None:
                    break
                z_dst, path_cids = best_path
                involved_zs = {z_src, z_dst} | {c_out_z[c] for c in path_cids if c_out_z[c] >= 0}
                if sum(1 for z in involved_zs for c in z_in[z] if c not in path_cids) > max_super_deg or sum(1 for z in involved_zs for c in z_out[z] if c not in path_cids) > max_super_deg:
                    break
                for cid in path_cids:
                    mult[cid] += 1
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
            runs, run_y, run_x0, run_x1, has_top_zone=(in_z >= 0), has_bot_zone=(out_z >= 0), vel_win=vel_win, image=image
        )
        conf_sum = float(prob_u8[run_y[runs], (run_x0[runs] + run_x1[runs]) >> 1].astype(np.float64).sum()) / 255.0 if prob_u8 is not None else float(len(runs))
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
        slack = np.full((ni, ni), INF, dtype=np.float64); np.fill_diagonal(slack, max_zone_cost)
        ri, ci = linear_sum_assignment(np.hstack([C, slack]))
        for r_i, c_i in zip(ri.tolist(), ci.tolist()):
            if c_i < no and C[r_i, c_i] < max_zone_cost:
                next_arc[in_list[r_i]] = out_list[c_i]; prev_arc[out_list[c_i]] = in_list[r_i]
        if enable_residual_caps:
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
                if len(cands) == 1:
                    r_id = cands[0]
                    x0_r, x1_r = float(run_x0[r_id]), float(run_x1[r_id])
                    out_p.append([0.5 * (x0_r + x1_r) if x1_r - x0_r <= 6.0 else min(max(x_lin, x0_r), x1_r), float(yr)])
                else:
                    best_x, best_d = x_lin, 1e18
                    for r_id in cands:
                        xc = min(max(x_lin, float(run_x0[r_id])), float(run_x1[r_id]))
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
        row_dict = zone_row_runs[zid] if 0 <= zid < len(zone_row_runs) else {}
        cap_pts = []
        if row_dict:
            y_cap = min(row_dict.keys()) if is_top_cap == 1 else max(row_dict.keys())
            x_mid = 0.5 * (float(pts0[-1, 0]) + float(pts1[0, 0]))
            r_cap = min(row_dict[y_cap], key=lambda r: abs(0.5 * (run_x0[r] + run_x1[r]) - x_mid))
            cap_pts.append([min(max(x_mid, float(run_x0[r_cap])), float(run_x1[r_cap])), float(y_cap)])
        comb = np.concatenate([pts0] + ([np.asarray(cap_pts, dtype=np.float64)] if cap_pts else []) + [pts1], axis=0)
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
    if n_sc > 1 and gap_max > 0:
        ty, tx = np.array([sc["pts"][0, 1] for sc in active_sc]), np.array([sc["pts"][0, 0] for sc in active_sc])
        by, bx = np.array([sc["pts"][-1, 1] for sc in active_sc]), np.array([sc["pts"][-1, 0] for sc in active_sc])
        cols = np.array([sc["col"] for sc in active_sc], dtype=np.float64)
        by_top = np.argsort(ty); tys = ty[by_top]; cand = []
        for i in range(n_sc):
            js = by_top[np.searchsorted(tys, by[i] - 15.0, "left"):np.searchsorted(tys, by[i] + gap_max, "right")]
            js = js[js != i]
            if len(js) == 0: continue
            gap, dx = np.maximum(ty[js] - by[i], 0.0), np.abs(tx[js] - bx[i])
            cd = np.linalg.norm(cols[js] - cols[i], axis=1)
            ok = (dx <= gap_dx_base + gap_dx_slope * gap) & (image is None or cd <= col_max)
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
                    visited_t.add(cur); seq.append(cur); cur = next_arc_or_sc(next_sc, cur)
                tracks.append(seq)
    scored_tracks = []
    for seq in tracks:
        total_arc = sum(active_sc[k]["arc"] for k in seq)
        if total_arc < min_track_len: continue
        mean_conf = sum(active_sc[k]["conf_sum"] for k in seq) / max(1, sum(active_sc[k]["n_px"] for k in seq))
        poly = []
        for idx_s, k in enumerate(seq):
            if idx_s > 0: poly.append(None)
            poly.extend(np.rint(_simplify_poly(active_sc[k]["pts"], dp_tol)).astype(int).tolist())
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            scored_tracks.append((mean_conf, total_arc, poly))
    scored_tracks.sort(key=lambda t: -(t[0] * np.log1p(t[1])))
    return scored_tracks


def next_arc_or_sc(mp_dict: dict[int, int], cur: int) -> int | None:
    return mp_dict.get(cur)


def extract_scored_curves_reeb(
    prob_u8: np.ndarray,
    image: np.ndarray | None = None,
    pixel_thresh: float = 0.50,
    lo_thresh: float | None = 0.30,
    **reeb_kwargs,
) -> list[tuple[float, float, list]]:
    fg = hysteresis_mask(prob_u8, hi_thr=pixel_thresh, lo_thr=lo_thresh)
    return _extract_reeb_core(fg, image=image, prob_u8=prob_u8, **reeb_kwargs)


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


def _eval_grid_worker(item: tuple) -> dict:
    wid, img_p, gt_curves_str, gt_zone_str, prob_p, mask_configs, cand_confs = item
    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]
    z_ok = isinstance(gt_zone_str, str) and bool(gt_zone_str.strip())
    z_arr = np.asarray(json.loads(gt_zone_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]])
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    sol_1 = pd.DataFrame({"id": [wid], "curves": [gt_curves_str], "zone": [gt_zone_str if z_ok else json.dumps(z_arr.tolist())], "Usage": ["Public"]})

    prob2x = np.load(prob_p)
    grid_scores: dict = {}
    curves_z_by_cfg: dict = {}
    for cfg in mask_configs:
        hi, lo = cfg
        sc_g = extract_scored_curves_reeb(prob2x, img, pixel_thresh=hi, lo_thresh=lo)
        for cf in cand_confs:
            curves_c = format_curves_at_conf(sc_g, cf, linear_rank=True)
            grid_scores[(cfg, cf)] = _score_one(sol_1, wid, curves_c)
            curves_z_by_cfg[(cfg, cf)] = zlib.compress(pickle.dumps(curves_c, protocol=pickle.HIGHEST_PROTOCOL), level=1)
        del sc_g
    os.remove(prob_p)
    del prob2x, img
    gc.collect()
    return {"wid": wid, "grid": grid_scores, "curves_z": curves_z_by_cfg}


def _eval_spur_single_worker(item: tuple) -> tuple[str, dict[str, int]]:
    wid, img_p, gt_curves_str, gt_zone_str, best_curves_z = item
    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]
    gt_curves = json.loads(gt_curves_str)
    z_ok = isinstance(gt_zone_str, str) and bool(gt_zone_str.strip())
    z_arr = np.asarray(json.loads(gt_zone_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]])
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    c_list = pickle.loads(zlib.decompress(best_curves_z))
    res = analyze_spurious_windowed_single_well(gt_curves, c_list, z_arr, img)
    del img, c_list, gt_curves
    gc.collect()
    return wid, res


def _trace_sub_worker(item: tuple[str, str, str, float, float, float]) -> tuple[str, str, int]:
    wid, img_p, npy_p, sel_hi, sel_lo, sel_conf = item
    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    prob_u8 = np.load(npy_p)
    scored = extract_scored_curves_reeb(prob_u8, img, pixel_thresh=sel_hi, lo_thresh=sel_lo)
    curves = format_curves_at_conf(scored, sel_conf, linear_rank=True)
    out_json = json.dumps(curves, separators=(",", ":"))
    os.remove(npy_p)
    del img, prob_u8, scored
    gc.collect()
    return wid, out_json, len(curves)


def _predict_well_blend2x(
    img_p: str,
    model_eval,
    dev: str,
    tile_batch: int,
    gt_curves_str: str | None = None,
    gt_zone_str: str | None = None,
) -> tuple[np.ndarray, dict | None]:
    import torch

    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)

    gt_y = np.zeros(0, dtype=np.float64)
    if gt_curves_str is not None:
        gt_curves = json.loads(gt_curves_str)
        z_ok = isinstance(gt_zone_str, str) and bool(gt_zone_str.strip())
        z_arr = np.asarray(json.loads(gt_zone_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]])
        if z_arr.ndim != 2 or len(z_arr) == 0:
            z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
        gt_x, gt_y, gt_c2, gt_s2, gt_h = sample_gt_orientation_points(gt_curves, z_arr)
        sort_y = np.argsort(gt_y) if len(gt_y) > 0 else np.zeros(0, dtype=np.int64)
        gt_ys_sorted = gt_y[sort_y] if len(gt_y) > 0 else np.zeros(0, dtype=np.float64)
    else:
        gt_x = gt_c2 = gt_s2 = gt_h = sort_y = gt_ys_sorted = None

    ys = list(range(0, H, CORE_H))
    xs = list(range(0, W, CORE_W))
    acc = BlendStripAccumulatorSingle(H, W, ov=OVERLAP, th=CORE_H, ramp_px=RAMP_PX)
    err_all, err_vert, err_horz, gt_p_vals = [], [], [], []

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
                    out1 = model_eval(t).float()
                    lv_all = model_eval(t_vf)[:, 0].float()

                if gt_curves_str is not None:
                    out1_np = out1.cpu().numpy()
                    l1_all = out1_np[:, 0]
                else:
                    l1_all = out1[:, 0].cpu().numpy()
                    out1_np = None
                lv_np = lv_all.cpu().numpy()

                for j, (xi, x, y0, x0, hh, ww) in enumerate(meta):
                    l1 = l1_all[j, :hh, :ww]
                    lv = lv_np[j, :hh, :ww][::-1, :]
                    l2 = 0.5 * (l1 + lv)
                    acc.add_tile(
                        y0, x0, l2,
                        top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)),
                        left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                    )

                    if out1_np is not None and len(gt_ys_sorted) > 0:
                        hh_c, ww_c = min(CORE_H, H - y), min(CORE_W, W - x)
                        oy, ox = y - y0, x - x0
                        lo_i = np.searchsorted(gt_ys_sorted, float(y), "left")
                        hi_i = np.searchsorted(gt_ys_sorted, float(y + hh_c) - 1e-4, "right")
                        if hi_i > lo_i:
                            idxs = sort_y[lo_i:hi_i]
                            in_x = (gt_x[idxs] >= float(x)) & (gt_x[idxs] < float(x + ww_c) - 1e-4)
                            idxs = idxs[in_x]
                            if len(idxs) > 0:
                                py_loc = np.clip(np.rint(gt_y[idxs] - y0).astype(np.int32), 0, hh - 1)
                                px_loc = np.clip(np.rint(gt_x[idxs] - x0).astype(np.int32), 0, ww - 1)
                                c2_p = out1_np[j, 2, py_loc, px_loc]
                                s2_p = out1_np[j, 3, py_loc, px_loc]
                                degs = compute_orientation_error_deg(c2_p, s2_p, gt_c2[idxs], gt_s2[idxs])
                                err_all.append(degs)
                                mh = gt_h[idxs]
                                if mh.any(): err_horz.append(degs[mh])
                                if (~mh).any(): err_vert.append(degs[~mh])
                                l2_core = l2[oy:oy + hh_c, ox:ox + ww_c]
                                p2_core = 1.0 / (1.0 + np.exp(-np.clip(l2_core, -20.0, 20.0)))
                                py_c = np.clip(np.rint(gt_y[idxs] - y).astype(np.int32), 0, hh_c - 1)
                                px_c = np.clip(np.rint(gt_x[idxs] - x).astype(np.int32), 0, ww_c - 1)
                                gt_p_vals.append(p2_core[py_c, px_c].astype(np.float32))

            if yi + 1 < len(ys):
                acc.flush_up_to(y + CORE_H - OVERLAP)
            else:
                acc.flush_up_to(H)

    prob2x = acc.finish()
    del img
    if gt_curves_str is None:
        return prob2x, None
    orient_stats = {
        "all": np.concatenate(err_all).astype(np.float32) if err_all else np.zeros(0, dtype=np.float32),
        "vert": np.concatenate(err_vert).astype(np.float32) if err_vert else np.zeros(0, dtype=np.float32),
        "horz": np.concatenate(err_horz).astype(np.float32) if err_horz else np.zeros(0, dtype=np.float32),
        "gt_p": np.concatenate(gt_p_vals).astype(np.float32) if gt_p_vals else np.zeros(0, dtype=np.float32),
    }
    return prob2x, orient_stats


def run_training(args, dev0: str, gpu_ids: list[int], micro_batch: int, grad_accum: int) -> tuple[Path, bool]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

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
        raise RuntimeError(f"No training wells found for batches {batches} under {args.data_root}")
    print(f"Discovered {len(train_jobs)} training wells across {batches} (b11 & b12 strictly excluded).", flush=True)

    torch.manual_seed(args.seed)
    if dev0 != "cpu":
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    order_epochs = build_epoch_orders(len(train_jobs), args.epochs, seed=args.seed)

    def zone_loss(preds, targets, zm):
        preds = preds.float()
        targets = targets.float()
        z = zm[:, 0].float()
        z_sum = z.sum().clamp_min(1.0)
        c_logit, c_gt = preds[:, 0], targets[:, 0]
        bce_c = F.binary_cross_entropy_with_logits(c_logit, c_gt, reduction="none") * (1.0 + 4.0 * c_gt)
        c_prob = torch.sigmoid(c_logit) * z
        c_gt_z = c_gt * z
        dice_c = 1.0 - (2.0 * (c_prob * c_gt_z).sum(dim=(1, 2)) + 1.0) / (
            c_prob.square().sum(dim=(1, 2)) + c_gt_z.square().sum(dim=(1, 2)) + 1.0
        )
        j_logit, j_gt = preds[:, 1], targets[:, 1]
        bce_j = F.binary_cross_entropy_with_logits(j_logit, j_gt, reduction="none") * (1.0 + 11.0 * j_gt)
        dir_pred = F.normalize(preds[:, 2:4], dim=1, eps=1e-6)
        dir_gt = targets[:, 2:4]
        valid_d = ((dir_gt.square().sum(dim=1) > 0.25) & (z > 0.5)).float()
        loss_d = ((1.0 - (dir_pred * dir_gt).sum(dim=1)) * valid_d).sum() / valid_d.sum().clamp_min(1.0)
        return (bce_c * z).sum() / z_sum + dice_c.mean() + 0.5 * (bce_j * z).sum() / z_sum + 0.3 * loss_d

    if dev0 != "cpu":
        torch.backends.cudnn.benchmark = True
    net = build_resnet34d_unet(pretrained=True).to(dev0)
    ema_net = copy.deepcopy(net).eval()
    for p_e in ema_net.parameters():
        p_e.requires_grad_(False)

    n_gpus = len(gpu_ids) if dev0 != "cpu" else 1
    model = nn.DataParallel(net, device_ids=gpu_ids) if (dev0 != "cpu" and len(gpu_ids) > 1) else net
    total_steps, steps_per_ep = compute_total_optimizer_steps(
        len(train_jobs), args.wells_per_epoch, args.epochs, WELL_CHUNK, CROPS_PER_WELL, micro_batch, grad_accum, n_gpus=n_gpus
    )
    ep_n = len(train_jobs) if args.wells_per_epoch <= 0 else min(args.wells_per_epoch, len(train_jobs))
    eff_batch = micro_batch * grad_accum

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=max(1, total_steps), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev0 != "cpu"))
    sched_steps = 0
    start_epoch = 0
    start_chunk = 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = out_dir / "last.pt"
    ema_final_path = out_dir / "resnet34d_b01_b10_ema.pt"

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
        print(
            f"Resumed cleanly from {resume_p} -> epoch={start_epoch}/{args.epochs}, next_chunk={start_chunk}, sched_steps={sched_steps}/{total_steps}",
            flush=True,
        )
        del ckpt
    else:
        print(
            f"Initialized {BACKBONE} (BatchNorm, sigma_c=1.5) + EMA({EMA_DECAY}) on {dev0} (gpus={gpu_ids}) | "
            f"micro_batch={micro_batch}, grad_accum={grad_accum}, eff_batch={eff_batch}, epochs={args.epochs}, "
            f"ep_n={ep_n}/{len(train_jobs)}, steps/ep={steps_per_ep}, total_steps={total_steps}",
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
        ema_diff = compute_ema_vs_raw_max_diff(ema_sd, raw_sd)
        atomic_torch_save(
            {
                "arch": BACKBONE,
                "norm": "batchnorm",
                "sigma_c": 1.5,
                "is_ema": True,
                "ema_vs_raw_max_diff": ema_diff,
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
        sampled = list(cpu_pool.map(worker_sample_well, sub_jobs))
        return (
            np.concatenate([s[0] for s in sampled], axis=0),
            np.concatenate([s[1] for s in sampled], axis=0),
            np.concatenate([s[2] for s in sampled], axis=0),
            np.concatenate([s[3] for s in sampled], axis=0),
        )

    chunks_run_this_call = 0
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
            if ch_idx + 1 < len(chunk_starts):
                next_fut = prefetch_exec.submit(_fetch_chunk, _jobs_for(chunk_starts[ch_idx + 1]))
            else:
                next_fut = None

            t_g0 = time.time()
            perm = rng.permutation(len(Xc))
            opt.zero_grad(set_to_none=True)
            accum_cnt = 0
            for s_idx in range(0, len(perm), micro_batch):
                b_id = perm[s_idx:s_idx + micro_batch]
                if dev0 != "cpu" and len(gpu_ids) > 1 and len(b_id) < len(gpu_ids):
                    continue
                xb, tb, zb = flip_active_crops_np(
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
                    loss = zone_loss(model(x), tg, zm)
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
            done_in_ep = (ch_idx - ch0) + 1
            sec_per_chunk = elapsed_ep / max(1, done_in_ep)
            est_ep_h = (sec_per_chunk * len(chunk_starts)) / 3600.0
            est_total_h = est_ep_h * args.epochs
            rem_chunks = (len(chunk_starts) - (ch_idx + 1)) + (args.epochs - (ep + 1)) * len(chunk_starts)
            rem_eta_h = (sec_per_chunk * rem_chunks) / 3600.0

            if (ch_idx + 1) % 25 == 0 or (ch_idx + 1) == len(chunk_starts) or chunks_run_this_call == 100:
                print(
                    f"  [Ep {ep+1}/{args.epochs} chunk {ch_idx+1}/{len(chunk_starts)}] "
                    f"loss={ep_loss/max(1,ep_steps):.4f} lr={opt.param_groups[0]['lr']:.2e} "
                    f"step={sched_steps}/{total_steps} wait={wait_t:.1f}s gpu={gpu_t:.1f}s | "
                    f"est_ep={est_ep_h:.2f}h est_{args.epochs}ep={est_total_h:.2f}h rem_eta={rem_eta_h:.2f}h",
                    flush=True,
                )
            if chunks_run_this_call == 100:
                status_str = "SPEED_WARNING (>15h!)" if est_total_h > 15.0 else "SPEED_OK (<=15h)"
                print(
                    f"=== [SPEED CHECK @ 100 CHUNKS] 1 ep = {est_ep_h:.2f}h | {args.epochs} ep = {est_total_h:.2f}h (+ ~0.3h eval) -> {status_str} ===",
                    flush=True,
                )
            del Xc, Tc, Zc, HWc
            gc.collect()

            if args.stop_after_chunks > 0 and chunks_run_this_call >= args.stop_after_chunks:
                if (ch_idx + 1) < len(chunk_starts):
                    _save_state(last_ckpt, ep, ch_idx + 1)
                    if next_fut is not None:
                        _ = next_fut.result()
                        del _
                else:
                    _save_state(last_ckpt, ep + 1, 0)
                    _save_state(out_dir / f"epoch_{ep+1}.pt", ep + 1, 0)
                    ema_ep_path = out_dir / f"resnet34d_b01_b10_ema_ep{ep+1}.pt"
                    ema_diff_val = compute_ema_vs_raw_max_diff(ema_net.state_dict(), net.state_dict())
                    atomic_torch_save(
                        {"arch": BACKBONE, "norm": "batchnorm", "sigma_c": 1.5, "is_ema": True, "ema_vs_raw_max_diff": ema_diff_val, "epoch": ep + 1, "model": ema_net.state_dict()},
                        ema_ep_path,
                    )
                prefetch_exec.shutdown(wait=True)
                cpu_pool.shutdown(wait=True)
                print(f"Stopped cleanly at --stop-after-chunks={args.stop_after_chunks} -> saved {last_ckpt}", flush=True)
                del train_jobs, model, net, ema_net, opt, sched, scaler
                gc.collect()
                if dev0 != "cpu":
                    torch.cuda.empty_cache()
                return last_ckpt, True

            if args.save_every_chunks > 0 and (ch_idx + 1) % args.save_every_chunks == 0 and (ch_idx + 1) < len(chunk_starts):
                _save_state(last_ckpt, ep, ch_idx + 1)
                print(f"  [Checkpoint] Saved mid-epoch state -> {last_ckpt} (ep={ep+1}, next_chunk={ch_idx+1})", flush=True)

        _save_state(last_ckpt, ep + 1, 0)
        _save_state(out_dir / f"epoch_{ep+1}.pt", ep + 1, 0)
        ema_ep_path = out_dir / f"resnet34d_b01_b10_ema_ep{ep+1}.pt"
        ema_diff_val = compute_ema_vs_raw_max_diff(ema_net.state_dict(), net.state_dict())
        atomic_torch_save(
            {"arch": BACKBONE, "norm": "batchnorm", "sigma_c": 1.5, "is_ema": True, "ema_vs_raw_max_diff": ema_diff_val, "epoch": ep + 1, "model": ema_net.state_dict()},
            ema_ep_path,
        )
        print(
            f"Epoch {ep+1}/{args.epochs} DONE | loss={ep_loss/max(1,ep_steps):.4f} | lr={opt.param_groups[0]['lr']:.2e} | "
            f"step={sched_steps}/{total_steps} | total={(time.time()-ep_t0)/60:.1f} min | wait={wait_t:.1f}s | gpu={gpu_t:.1f}s | "
            f"ema_vs_raw_max_diff={ema_diff_val:.6f} | saved {ema_ep_path.name}",
            flush=True,
        )

    ema_final_diff = compute_ema_vs_raw_max_diff(ema_net.state_dict(), net.state_dict())
    atomic_torch_save(
        {"arch": BACKBONE, "norm": "batchnorm", "sigma_c": 1.5, "is_ema": True, "ema_vs_raw_max_diff": ema_final_diff, "epoch": args.epochs, "model": ema_net.state_dict()},
        ema_final_path,
    )
    print(f"Saved final EMA weights -> {ema_final_path} (sha256={sha256_file(ema_final_path)}, ema_vs_raw_max_diff={ema_final_diff:.6f})", flush=True)
    prefetch_exec.shutdown(wait=True)
    cpu_pool.shutdown(wait=True)
    del train_jobs, model, net, ema_net, opt, sched, scaler
    gc.collect()
    if dev0 != "cpu":
        torch.cuda.empty_cache()
    return ema_final_path, False


def run_eval_b12(args, weights_path: Path, dev0: str, gpu_ids: list[int], tile_batch: int) -> None:
    import torch

    metric_dir = os.path.dirname(find("metric.py", args.data_root))
    b12_csv = find("train_curves_b12.csv", args.data_root)
    b12_img = find("train_images_b12", args.data_root)
    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    seen80, fresh200, dev280, holdout135 = split_b12_cohorts(sol_full, seed=args.seed)

    if args.eval_final_holdout:
        if args.hi is None or args.lo is None or args.min_conf is None:
            raise ValueError("--eval-final-holdout requires frozen --hi, --lo, and --min-conf!")
        eval_df = holdout135.copy()
        mask_cfgs = [(float(args.hi), float(args.lo))]
        cand_confs = [float(args.min_conf)]
        cohort_tag = "b12-holdout135-final"
    else:
        eval_df = dev280.copy()
        if args.eval_limit > 0:
            if args.eval_limit < 2:
                raise ValueError("--eval-limit must be >= 2 for nested 2-fold evaluation")
            eval_df = eval_df.iloc[:min(args.eval_limit, len(eval_df))].reset_index(drop=True)
        mask_cfgs = EVAL_MASK_CONFIGS
        cand_confs = EVAL_CAND_CONFS
        cohort_tag = f"b12-dev{len(eval_df)}-nested"
    eval_df["Usage"] = "Public"

    eval_devs = [f"cuda:{i}" for i in gpu_ids] if dev0 != "cpu" else ["cpu"]
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        assert ckpt.get("is_ema", True) is True, f"Refusing to evaluate non-EMA checkpoint: {weights_path}"
        state = ckpt["model"]
        ema_diff_val = ckpt.get("ema_vs_raw_max_diff")
        if "raw_model" in ckpt and ckpt.get("sched_steps", 0) > 0:
            ema_diff_val = compute_ema_vs_raw_max_diff(ckpt["model"], ckpt["raw_model"])
            assert ema_diff_val > 0.0, f"EMA weights match raw_model exactly despite {ckpt.get('sched_steps')} steps!"
        print(f"Verified EMA weights loaded from {weights_path} (key='model', is_ema=True, ema_vs_raw_max_diff={ema_diff_val})", flush=True)
    else:
        state = ckpt
    base_net = build_resnet34d_unet(pretrained=False)
    base_net.load_state_dict(state)
    base_net.eval()
    nets = [copy.deepcopy(base_net).to(d).eval() for d in eval_devs]
    del base_net, ckpt, state
    gc.collect()
    for m in nets:
        assert not m.training

    tmp_prob_dir = Path("/tmp/rogii_a6000_eval_prob")
    tmp_prob_dir.mkdir(parents=True, exist_ok=True)
    use_eval_cache = (not args.eval_final_holdout) and (args.eval_limit == 0)
    w_sha = sha256_file(weights_path) if use_eval_cache else ""
    prog_path = Path(args.out_dir) / "eval_dev280_progress.pkl"
    worker_results: list[dict] = []
    orient_all, orient_vert, orient_horz, gt_probs = [], [], [], []
    done_wids: set[str] = set()
    if use_eval_cache and prog_path.is_file():
        try:
            prog_obj = pickle.loads(prog_path.read_bytes())
            if isinstance(prog_obj, dict) and prog_obj.get("weights_sha256") == w_sha:
                worker_results = list(prog_obj.get("worker_results", []))
                orient_all = list(prog_obj.get("orient_all", []))
                orient_vert = list(prog_obj.get("orient_vert", []))
                orient_horz = list(prog_obj.get("orient_horz", []))
                gt_probs = list(prog_obj.get("gt_probs", []))
                done_wids = {str(r["wid"]) for r in worker_results}
                print(f"Resumed dev280 eval progress from {prog_path}: {len(done_wids)}/{len(eval_df)} wells completed.", flush=True)
        except Exception as exc:
            print(f"WARN: Could not load eval progress cache {prog_path} ({exc}); starting eval fresh.", flush=True)

    work_q: queue.Queue = queue.Queue()
    for r in eval_df.itertuples(index=False):
        wid_s = str(r.id)
        if wid_s not in done_wids:
            work_q.put((wid_s, r.curves, getattr(r, "zone", "")))

    t_eval = time.time()
    cpu_pool = mp.get_context("spawn").Pool(processes=args.eval_workers, maxtasksperchild=8, initializer=_init_eval_worker, initargs=(metric_dir,))
    sem = threading.Semaphore(max(4, args.eval_workers * 2))
    lock = threading.Lock()
    prog_save_lock = threading.Lock()
    errors: list[BaseException] = []
    done_cnt = [len(done_wids)]

    def _save_eval_progress_snapshot(snap: dict) -> None:
        with prog_save_lock:
            _atomic_write_bytes(pickle.dumps(snap, protocol=pickle.HIGHEST_PROTOCOL), prog_path)

    def _gpu_driver(gi: int):
        while not errors:
            try:
                wid, gt_c, gt_z = work_q.get_nowait()
            except queue.Empty:
                break
            sem.acquire()
            img_p = os.path.join(b12_img, f"{wid}.tif")
            try:
                prob2x, ostats = _predict_well_blend2x(img_p, nets[gi], eval_devs[gi], tile_batch, gt_curves_str=gt_c, gt_zone_str=gt_z)
                prob_p = str(tmp_prob_dir / f"{wid}.npy")
                np.save(prob_p, prob2x)
                del prob2x
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break
            with lock:
                orient_all.append(ostats["all"])
                orient_vert.append(ostats["vert"])
                orient_horz.append(ostats["horz"])
                gt_probs.append(ostats["gt_p"])

            def _on_done(res):
                snap = None
                with lock:
                    worker_results.append(res)
                    done_cnt[0] += 1
                    c_done = done_cnt[0]
                    if use_eval_cache and (c_done % 40 == 0 or c_done == len(eval_df)):
                        snap = {
                            "weights_sha256": w_sha,
                            "worker_results": list(worker_results),
                            "orient_all": list(orient_all),
                            "orient_vert": list(orient_vert),
                            "orient_horz": list(orient_horz),
                            "gt_probs": list(gt_probs),
                        }
                sem.release()
                if snap is not None:
                    _save_eval_progress_snapshot(snap)
                if c_done == 1 or c_done % 25 == 0 or c_done == len(eval_df):
                    print(f"  Eval [{cohort_tag}] {c_done}/{len(eval_df)} wells ({time.time() - t_eval:.1f}s)", flush=True)

            def _on_err(exc):
                with lock:
                    errors.append(exc)
                sem.release()

            cpu_pool.apply_async(
                _eval_grid_worker,
                ((wid, img_p, gt_c, gt_z, prob_p, mask_cfgs, cand_confs),),
                callback=_on_done,
                error_callback=_on_err,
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

    def _boot_vals(vals: list[float]):
        arr = np.array(vals, dtype=np.float64)
        bm = arr[rng.integers(0, len(arr), size=(10_000, len(arr)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return float(arr.mean()), float(bm.std(ddof=1)), float(lo), float(hi)

    def _paired(ref_map: dict, cand_map: dict):
        pkeys = [k for k in ordered_wids if ref_map.get(k) is not None and cand_map.get(k) is not None]
        diffs = np.array([cand_map[k] - ref_map[k] for k in pkeys], dtype=np.float64)
        bd = diffs[rng.integers(0, len(pkeys), size=(10_000, len(pkeys)))].mean(axis=1)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        return len(pkeys), float(np.mean([ref_map[k] for k in pkeys])), float(np.mean([cand_map[k] for k in pkeys])), float(diffs.mean()), float(bd.std(ddof=1)), float(lo), float(hi), float((bd > 0).mean())

    lines = [
        f"=== ROGII RTX A6000 FULL `resnet34d` EVAL ({cohort_tag}, n={len(ordered_wids)}, weights={weights_path}, {(time.time()-t_eval)/60:.1f} min) ===",
        "\n=== 1. GT ORIENTATION HEAD `(cos 2*theta, sin 2*theta)` & CENTERLINE PROB AUDIT ===",
    ]
    for lbl, chunks in (("ALL non-junc GT", orient_all), ("Near-vertical (<45deg)", orient_vert), ("Near-horiz jumping (>45deg)", orient_horz)):
        arr = np.concatenate([c for c in chunks if len(c) > 0]) if any(len(c) > 0 for c in chunks) else np.zeros(0, dtype=np.float32)
        if len(arr) > 0:
            q50, q75, q90 = np.percentile(arr, [50.0, 75.0, 90.0])
            lines.append(f"  {lbl:28s}: n={len(arr):8d} | mean={arr.mean():5.2f}deg | med={q50:5.2f}deg | p75={q75:5.2f}deg | p90={q90:5.2f}deg | <15deg={100*(arr<15).mean():5.1f}% | <30deg={100*(arr<30).mean():5.1f}%")
    gp = np.concatenate([c for c in gt_probs if len(c) > 0]) if any(len(c) > 0 for c in gt_probs) else np.zeros(0, dtype=np.float32)
    if len(gp) > 0:
        p10, p25, p50 = np.percentile(gp, [10.0, 25.0, 50.0])
        lines.append(f"  GT centerline p2x prob      : n={len(gp):8d} | p10={p10:.3f} | p25={p25:.3f} | med={p50:.3f} | frac<0.20={100*(gp<0.20).mean():5.1f}% | frac<0.36={100*(gp<0.36).mean():5.1f}% | frac<0.50={100*(gp<0.50).mean():5.1f}%")

    lines.append(f"\n=== 2. HYSTERESIS GRID ON `blend2x` (`[{cohort_tag}]`, `train_curves_b12.csv` / `curve_pq`) ===")
    lines.append("cfg         | conf | tag              | curve_pq | pairs | missed | spurious")
    lines.append("-" * 76)
    grid_pw = {}
    for cfg in mask_cfgs:
        for cf in cand_confs:
            det_list = [(w, by_wid[w]["grid"][(cfg, cf)]) for w in ordered_wids]
            grid_pw[(cfg, cf)] = {w: (d[0] if d is not None else None) for w, d in det_list}
            arr = np.array([d for _, d in det_list if d is not None], dtype=np.float64)
            tag = f"[{cohort_tag}]" if args.eval_final_holdout else "[b12-in-sample]"
            lines.append(f"({cfg[0]:.2f},{cfg[1]:.2f}) | {cf:.2f} | {tag:16s} |   {arr[:,0].mean():.4f} | {arr[:,1].mean():5.2f} | {arr[:,2].mean():6.2f} | {arr[:,3].mean():8.2f}")

    if not args.eval_final_holdout:
        half_a, half_b = compute_nested_split_ids(
            ordered_wids,
            seen80["id"].astype(str).tolist(),
            fresh200["id"].astype(str).tolist(),
            eval_limit=args.eval_limit,
        )
        all_keys = list(grid_pw.keys())
        best_for_b = max(all_keys, key=lambda kk: np.mean([grid_pw[kk][w] for w in half_a if grid_pw[kk][w] is not None]))
        best_for_a = max(all_keys, key=lambda kk: np.mean([grid_pw[kk][w] for w in half_b if grid_pw[kk][w] is not None]))
        best_full = max(all_keys, key=lambda kk: np.mean([grid_pw[kk][w] for w in ordered_wids if grid_pw[kk][w] is not None]))
        nested_map = {w: (grid_pw[best_for_a][w] if w in half_a else grid_pw[best_for_b][w]) for w in ordered_wids}
        nested_det = np.array([by_wid[w]["grid"][best_for_a if w in half_a else best_for_b] for w in ordered_wids if nested_map[w] is not None], dtype=np.float64)
        nm, nse, nlo, nhi = _boot_vals([v for v in nested_map.values() if v is not None])
        lines.append(
            f"\nSTRICT [nested] (`140 -> 140`, stratified 40/100) [b12-dev280-nested]: "
            f"curve_pq={nm:.4f} (SE={nse:.4f}, CI=[{nlo:.4f}, {nhi:.4f}], pairs={nested_det[:,1].mean():.2f}, "
            f"missed={nested_det[:,2].mean():.2f}, spurious={nested_det[:,3].mean():.2f}, for_A={best_for_a}, for_B={best_for_b}, full={best_full})"
        )
        for ref_key, ref_lbl in ((((0.36, 0.20), 0.68), "(0.36,0.20)@0.68"), (((0.50, 0.30), 0.74), "(0.50,0.30)@0.74")):
            if ref_key in grid_pw:
                n_p, rm, cm, d, se, lo, hi, pval = _paired(grid_pw[ref_key], nested_map)
                lines.append(f"  Nested vs {ref_lbl:18s} (n={n_p}): {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")

        # Boundary edge warnings
        sel_hi, sel_lo = best_full[0]
        sel_cf = best_full[1]
        hi_vals = sorted({c[0] for c in mask_cfgs})
        lo_vals = sorted({c[1] for c in mask_cfgs})
        cf_vals = sorted(cand_confs)
        edges = []
        if sel_hi in (hi_vals[0], hi_vals[-1]): edges.append(f"hi={sel_hi:.2f}")
        if sel_lo in (lo_vals[0], lo_vals[-1]): edges.append(f"lo={sel_lo:.2f}")
        if sel_cf in (cf_vals[0], cf_vals[-1]): edges.append(f"min_conf={sel_cf:.2f}")
        if edges:
            lines.append(f"  EDGE_WARNING: selected parameter(s) on grid boundary: {', '.join(edges)}")
        else:
            lines.append(f"  GRID_INTERIOR_OK: selected {best_full} sits strictly inside grid boundaries.")
    else:
        best_full = (mask_cfgs[0], cand_confs[0])
        vals = [v for v in grid_pw[best_full].values() if v is not None]
        hm, hse, hlo, hhi = _boot_vals(vals)
        lines.append(f"\nFINAL HOLDOUT [{cohort_tag}] (n={len(vals)}): curve_pq={hm:.4f} (SE={hse:.4f}, CI=[{hlo:.4f}, {hhi:.4f}])")

    row_by_wid = {str(r.id): (r.curves, getattr(r, "zone", "")) for r in eval_df.itertuples(index=False)}
    spur_map: dict[str, dict[str, int]] = {}
    spur_items = []
    for w in ordered_wids:
        cached_sp = by_wid[w].get("spur", {}).get(best_full)
        if cached_sp is not None:
            spur_map[w] = cached_sp
        else:
            gt_c, gt_z = row_by_wid[w]
            spur_items.append((w, os.path.join(b12_img, f"{w}.tif"), gt_c, gt_z, by_wid[w]["curves_z"][best_full]))
    if spur_items:
        if len(spur_items) <= 2 or args.eval_workers <= 1:
            for item in spur_items:
                w_sp, res_sp = _eval_spur_single_worker(item)
                spur_map[w_sp] = res_sp
        else:
            with mp.get_context("spawn").Pool(processes=args.eval_workers, maxtasksperchild=8) as spur_pool:
                for w_sp, res_sp in spur_pool.map(_eval_spur_single_worker, spur_items):
                    spur_map[w_sp] = res_sp

    tot = {k: sum(spur_map[w][k] for w in ordered_wids) for k in ("n_windows", "n_gt_win", "n_pred_win", "n_matched_win", "frag_of_matched_gt", "frag_of_unmatched_gt", "grid_line", "unannotated_ink", "bg_noise")}
    n_sp = max(1, tot["frag_of_matched_gt"] + tot["frag_of_unmatched_gt"] + tot["grid_line"] + tot["unannotated_ink"] + tot["bg_noise"])
    tot_sp = tot["frag_of_matched_gt"] + tot["frag_of_unmatched_gt"] + tot["grid_line"] + tot["unannotated_ink"] + tot["bg_noise"]
    lines.append(f"\n=== 3. WINDOW-LEVEL (`1,600 px`) SPURIOUS BREAKDOWN AT {best_full} ===")
    lines.append(f"  windows={tot['n_windows']} | gt={tot['n_gt_win']} | pred={tot['n_pred_win']} | matched={tot['n_matched_win']} | spurious={tot_sp}")
    for k in ("frag_of_matched_gt", "frag_of_unmatched_gt", "grid_line", "unannotated_ink", "bg_noise"):
        lines.append(f"    {k:22s}: {tot[k]:5d} ({100.0 * tot[k] / n_sp:5.1f}%)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_name = "eval_holdout135_report.txt" if args.eval_final_holdout else "eval_dev280_report.txt"
    rep_path = out_dir / rep_name
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)
    print(f"Saved evaluation report -> {rep_path}", flush=True)


def run_submission(args, weights_path: Path, dev0: str, gpu_ids: list[int], tile_batch: int) -> None:
    import torch

    if args.hi is None or args.lo is None or args.min_conf is None:
        raise ValueError("--mode sub requires --hi, --lo, and --min-conf")
    sel_hi, sel_lo, sel_conf = float(args.hi), float(args.lo), float(args.min_conf)

    metric_dir = os.path.dirname(find("metric.py", args.data_root))
    sys.path.insert(0, metric_dir)
    import metric

    sample = pd.read_csv(find("sample_submission.csv", args.data_root), dtype={"id": str})
    t_dirs = [find("test_images_01", args.data_root), find("test_images_02", args.data_root)]
    t_paths = sorted(os.path.join(d, f) for d in t_dirs for f in os.listdir(d) if f.endswith(".tif"))

    eval_devs = [f"cuda:{i}" for i in gpu_ids] if dev0 != "cpu" else ["cpu"]
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        assert ckpt.get("is_ema", True) is True, f"Refusing to run submission on non-EMA checkpoint: {weights_path}"
        state = ckpt["model"]
        ema_diff_val = ckpt.get("ema_vs_raw_max_diff")
        if "raw_model" in ckpt and ckpt.get("sched_steps", 0) > 0:
            ema_diff_val = compute_ema_vs_raw_max_diff(ckpt["model"], ckpt["raw_model"])
            assert ema_diff_val > 0.0, f"EMA weights match raw_model exactly despite {ckpt.get('sched_steps')} steps!"
        print(f"Verified EMA weights loaded from {weights_path} (key='model', is_ema=True, ema_vs_raw_max_diff={ema_diff_val})", flush=True)
    else:
        state = ckpt
    base_net = build_resnet34d_unet(pretrained=False)
    base_net.load_state_dict(state)
    base_net.eval()
    nets = [copy.deepcopy(base_net).to(d).eval() for d in eval_devs]
    del base_net, ckpt, state
    gc.collect()

    tmp_dir = Path("/tmp/rogii_a6000_sub_prob")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    work_q: queue.Queue = queue.Queue()
    for p in t_paths:
        work_q.put(p)

    t_sub = time.time()
    cpu_pool = mp.get_context("spawn").Pool(processes=args.eval_workers, maxtasksperchild=6)
    sem = threading.Semaphore(max(4, args.eval_workers * 2))
    lock = threading.Lock()
    pred_map, curve_counts, errors, done_cnt = {}, {}, [], [0]

    def _gpu_driver(gi: int):
        while not errors:
            try:
                img_p = work_q.get_nowait()
            except queue.Empty:
                break
            sem.acquire()
            wid = Path(img_p).stem
            try:
                prob2x, _ = _predict_well_blend2x(img_p, nets[gi], eval_devs[gi], tile_batch)
                npy_p = str(tmp_dir / f"{wid}.npy")
                np.save(npy_p, prob2x)
                del prob2x
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break

            def _on_done(res):
                wid_r, out_json, n_c = res
                with lock:
                    pred_map[wid_r] = out_json
                    curve_counts[wid_r] = n_c
                    done_cnt[0] += 1
                    c_done = done_cnt[0]
                sem.release()
                if c_done == 1 or c_done % 50 == 0 or c_done == len(t_paths):
                    print(f"  test inferred {c_done}/{len(t_paths)} ({time.time() - t_sub:.1f}s)", flush=True)

            def _on_err(exc):
                with lock:
                    errors.append(exc)
                sem.release()

            cpu_pool.apply_async(_trace_sub_worker, ((wid, img_p, npy_p, sel_hi, sel_lo, sel_conf),), callback=_on_done, error_callback=_on_err)

    threads = [threading.Thread(target=_gpu_driver, args=(gi,), daemon=True) for gi in range(len(eval_devs))]
    for th in threads: th.start()
    for th in threads: th.join()
    cpu_pool.close()
    cpu_pool.join()
    if errors:
        raise errors[0]

    sub = pd.DataFrame({"id": sample["id"], "curves": [pred_map.get(i, "[]") for i in sample["id"]]})
    assert len(sub) == len(sample) and list(sub["id"]) == list(sample["id"]), "ID mismatch!"
    for r in sub.itertuples(index=False):
        metric._parse_curves(r.curves, metric.ParticipantVisibleError, f"well {r.id}")

    sub_zip = Path(args.sub_out)
    sub_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(sub_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("submission.csv", sub.to_csv(index=False))
    with zipfile.ZipFile(sub_zip, "r") as zf:
        assert zf.testzip() is None
    cnts = np.array([curve_counts.get(i, 0) for i in sample["id"]], dtype=np.int64)
    print(
        f"VALIDATED {sub_zip} ({sub_zip.stat().st_size / (1024.0**2):.1f} MB, sha256={sha256_file(sub_zip)}) | "
        f"non_empty={int((cnts > 0).sum())}/{len(sample)}, min/med/max={int(cnts.min())}/{float(np.median(cnts)):.1f}/{int(cnts.max())}",
        flush=True,
    )


def parse_args():
    ap = argparse.ArgumentParser(description="RTX A6000 full resnet34d training, nested b12 dev280 eval & submission")
    ap.add_argument("--mode", choices=["train", "eval", "both", "sub"], default="both")
    ap.add_argument("--data-root", default=os.environ.get("ROGII_DATA_ROOT", "data"))
    ap.add_argument("--out-dir", default="work/checkpoints/resnet34d_b01_b10_full")
    ap.add_argument("--batches", default=",".join(DEFAULT_BATCHES))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--wells-per-epoch", type=int, default=0, help="0 = 100% of wells in --batches")
    ap.add_argument("--gpus", default="auto", help="'auto' (single largest GPU if heterogeneous) or comma-separated IDs")
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--eval-workers", type=int, default=4)
    ap.add_argument("--save-every-chunks", type=int, default=100)
    ap.add_argument("--stop-after-chunks", type=int, default=0, help="Stop cleanly after N chunks in this run after saving last.pt (0 = full run)")
    ap.add_argument("--eval-limit", type=int, default=0, help="Limit b12 eval cohort to N>=2 wells for smoke testing (0 = full 280 dev wells)")
    ap.add_argument("--resume", default="")
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--weights", default="", help="Weights path for --mode eval or --mode sub")
    ap.add_argument("--hi", type=float, default=None)
    ap.add_argument("--lo", type=float, default=None)
    ap.add_argument("--min-conf", type=float, default=None)
    ap.add_argument("--eval-final-holdout", action="store_true", help="Evaluate frozen config once on locked b12 holdout135")
    ap.add_argument("--sub-out", default="work/submission_a6000.csv.zip")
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
        w_path = Path(args.weights) if args.weights else (Path(args.out_dir) / "resnet34d_b01_b10_ema.pt")
        if not w_path.is_file():
            raise FileNotFoundError(f"Weights not found: {w_path}")
    if stopped_early:
        sys.exit(0)
    if args.mode in ("eval", "both"):
        run_eval_b12(args, w_path, dev0, gpu_ids, tile_batch)
    elif args.mode == "sub":
        run_submission(args, w_path, dev0, gpu_ids, tile_batch)
