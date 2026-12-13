"""Phase 5 training — Per-Window Query Instance Curve Segmenter (`b01..b10` ONLY).

Implements the `HANDOFF.md` Phase 2 plan:

* windows are cut exactly at the metric grid `1600*k` with `+/- 64 px` context,
* input is `7` channels `[R, G, B, rel_x] + frozen [v2_c10, v2_valley, v2_mult2]`,
* `N_QUERIES = 36` independent sigmoid masks (never softmax) so shared stems can
  be painted by several queries (`I4`),
* decode = mask -> row-run tracking -> wrap seam without `None` (`I1`) ->
  subpixel snap onto the `v2_c10` ridge -> `Curve-PQ`-aligned polylines.

Three modes, all with durable step/time checkpoints (`src/ckpt_resume.py`):

    python -u scripts/train_phase5_query_inst.py --mode smoke  --data-root ... --out-dir ...
    python -u scripts/train_phase5_query_inst.py --mode overfit --data-root ... --out-dir ...
    python -u scripts/train_phase5_query_inst.py --mode train  --data-root ... --out-dir ...

`overfit` is the mandatory gate before any 10-14 h run: it trains on 10-20
hand-picked windows (shared stems and crossings included) and fails with exit
code `3` unless train `Curve-PQ` clears `0.90` on those windows.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any


def is_wsl() -> bool:
    rel = platform.release().lower()
    return "microsoft" in rel or "wsl" in rel


def default_alloc_conf() -> str:
    """`expandable_segments` is broken inside WSL2 (CUDA_ERROR_UNKNOWN in cuMemSetAccess).

    Keep it on native Linux (less fragmentation for 10-20 GB windows) and turn
    it off when the kernel release says Microsoft/WSL.
    """
    return "expandable_segments:False" if is_wsl() else "expandable_segments:True"


def apply_alloc_conf() -> str:
    """Set `PYTORCH_CUDA_ALLOC_CONF`, overriding an inherited expandable-segments flag on WSL."""
    parts = [
        p.strip()
        for p in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").split(",")
        if p.strip()
    ]
    if is_wsl():
        parts = [p for p in parts if not p.lower().startswith("expandable_segments")]
    if not any(p.lower().startswith("expandable_segments") for p in parts):
        parts.append(default_alloc_conf())
    conf = ",".join(parts)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = conf
    return conf


apply_alloc_conf()

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_a100_convnext_v2 import (
    DEFAULT_BATCHES,
    EMA_DECAY,
    SEED,
    atomic_torch_save,
    find,
    sha256_file,
    split_parts,
    validate_train_batches,
)
from src.ckpt_resume import (
    DEFAULT_SAVE_EVERY_MIN,
    DEFAULT_SAVE_EVERY_STEPS,
    build_ckpt_payload,
    chunks_to_run,
    resolve_resume_cursor,
    should_checkpoint,
)
from src.window_query_segmenter import (
    CONTEXT_PX,
    DEFAULT_ATTN_STRIDES,
    INPUT_CHANNEL_NAMES,
    MASK_STRIDE,
    N_QUERIES,
    WINDOW_H,
    build_phase5_input,
    build_window_instance_targets,
    build_window_query_segmenter,
    augment_v2_channels,
    compute_frozen_v2_maps,
    decode_masks_to_curves,
    estimate_attention_tokens,
    load_frozen_v2_model,
    local_zone_rects,
    localize_curves,
    overfit_gate_decision,
    plan_scoring_windows,
    rel_x_values,
    score_window_pq,
    select_query_masks,
    window_query_loss,
)

EXPECTED_V2_SHA_PREFIX = "c4987bd4"
FINAL_EMA_NAME = "phase5_query_inst_ema.pt"
GX_LUT_SCALE = 255.0
DEFAULT_EMA_DECAY = 0.995


# --- Data & window index ----------------------------------------------------

def collect_wells(data_root: str | Path, batches: tuple[str, ...]) -> list[dict[str, Any]]:
    root = str(data_root)
    batches = tuple(validate_train_batches(list(batches)))
    rows: list[dict[str, Any]] = []
    for b in batches:
        csv_p = find(f"train_curves_{b}.csv", root)
        img_d = find(f"train_images_{b}", root)
        df = pd.read_csv(csv_p, dtype={"id": str})
        for r in df.itertuples(index=False):
            p = os.path.join(img_d, f"{r.id}.tif")
            if not os.path.isfile(p):
                continue
            with Image.open(p) as im:
                width, height = im.size
            rows.append(
                {
                    "wid": str(r.id),
                    "batch": b,
                    "path": p,
                    "curves": r.curves,
                    "zone": r.zone,
                    "width": int(width),
                    "height": int(height),
                }
            )
    if not rows:
        raise RuntimeError(f"no training wells found under {root} for batches {batches}")
    return rows


def _curve_y_counts(parsed_curves: list[list[np.ndarray]], ya: int, yb: int) -> int:
    n = 0
    for curve in parsed_curves:
        hit = False
        for p in curve:
            a = np.asarray(p)
            if a.size and a[:, 1].max() >= ya and a[:, 1].min() < yb:
                hit = True
                break
        n += int(hit)
    return n


def _ids_digest(ids: list[str]) -> str:
    import hashlib

    return hashlib.sha1("\n".join(ids).encode("utf-8")).hexdigest()


def build_window_index(
    wells: list[dict[str, Any]],
    out_dir: Path,
    *,
    refresh: bool = False,
    max_wells: int = 0,
    batches: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Flat `(well, window)` index with a hardness weight, cached on disk."""
    cache = out_dir / "phase5_window_index.json"
    batch_key = sorted(str(b) for b in batches) if batches is not None else None
    # Same count of wells from a different batch list must not reuse the index.
    well_key = [str(w["wid"]) for w in wells]
    if cache.is_file() and not refresh:
        try:
            idx = json.loads(cache.read_text(encoding="utf-8"))
            if (
                idx.get("n_wells") == len(wells)
                and idx.get("max_wells", 0) == int(max_wells)
                and idx.get("batches") == batch_key
                and idx.get("well_ids_sha") == _ids_digest(well_key)
                and idx.get("n_windows") == len(idx.get("weights", []))
            ):
                return idx
        except (json.JSONDecodeError, OSError):
            pass
    chosen = wells[: int(max_wells)] if int(max_wells) > 0 else wells
    well_ids, ya_l, yb_l, n_curves, weights = [], [], [], [], []
    for wi, w in enumerate(chosen):
        parsed = [split_parts(c) for c in json.loads(w["curves"])]
        zone = np.asarray(json.loads(w["zone"]), dtype=np.float64).reshape(-1, 4)
        for win in plan_scoring_windows(w["height"], zone):
            k = _curve_y_counts(parsed, win.y_score0, win.y_score1)
            if k <= 0:
                continue
            well_ids.append(wi)
            ya_l.append(win.y_score0)
            yb_l.append(win.y_score1)
            n_curves.append(int(k))
            weights.append(1.0 + 2.0 * (k >= 3) + 3.0 * (k >= 5))
    idx = {
        "n_wells": len(wells),
        "max_wells": int(max_wells),
        "batches": batch_key,
        "well_ids_sha": _ids_digest(well_key),
        "n_windows": len(weights),
        "well_ids": well_ids,
        "ya": ya_l,
        "yb": yb_l,
        "n_curves": n_curves,
        "weights": weights,
        "seed": SEED,
        "created_unix": time.time(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(idx) + "\n", encoding="utf-8")
    return idx


def _rss_gb() -> float:
    """Resident set size of this process in GB (Linux `/proc`, 0.0 elsewhere)."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


class V2DiskCache:
    """uint8 `(maps, rgb)` window cache with an LRU byte budget (`mode='train'`).

    In train mode the frozen `v2` maps are recomputed for every sampled window
    on every step; the cold path (TIFF decode + tiled v2 forward + GT build) is
    the dominant part of the smoke `seconds_per_window`. Caching the maps plus
    the decoded RGB crop as uint8 removes both from warm steps and is 4x
    smaller than the float16 cache used by the overfit gate.
    """

    def __init__(self, root: str | Path | None, budget_gb: float = 0.0) -> None:
        self.budget = max(0, int(float(budget_gb) * 1e9))
        # A zero budget means "no cache", not "unbounded": an un-evicted cache
        # would refill whatever disk/RAM the run was supposed to stay inside.
        self.root = Path(root) if (root and self.budget) else None
        self.bytes = 0
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            self.bytes = sum(p.stat().st_size for p in self.root.glob("*.npz"))

    def _path(self, key: str) -> Path:
        assert self.root is not None
        return self.root / f"{key}.npz"

    def get(self, key: str) -> tuple[np.ndarray, np.ndarray] | None:
        if self.root is None:
            return None
        p = self._path(key)
        if not p.is_file():
            return None
        try:
            with np.load(p) as z:
                out = z["maps_u8"], z["rgb_u8"]
            try:
                os.utime(p, None)  # LRU: a hit makes the file the newest
            except OSError:
                pass
            return out
        except (OSError, ValueError, KeyError):
            p.unlink(missing_ok=True)
            return None

    def put(self, key: str, maps_u8: np.ndarray, rgb_u8: np.ndarray) -> None:
        if self.root is None:
            return
        p = self._path(key)
        tmp = p.with_suffix(".tmp.npz")
        # The maps are smooth probabilities and the RGB crop is a rendered chart,
        # so zlib shrinks a 1728x3500 window from ~36 MB to a few MB: the same
        # budget caches several times more windows.
        np.savez_compressed(tmp, maps_u8=maps_u8, rgb_u8=rgb_u8)
        try:
            old_size = p.stat().st_size if p.is_file() else 0
        except OSError:
            old_size = 0
        os.replace(tmp, p)
        self.bytes += p.stat().st_size - old_size
        self._evict(keep=p)

    def _evict(self, keep: Path | None = None) -> None:
        if not self.budget or self.bytes <= self.budget:
            return
        assert self.root is not None
        for q in sorted(self.root.glob("*.npz"), key=lambda z: z.stat().st_mtime):
            if self.bytes <= self.budget:
                return
            if keep is not None and q == keep:
                continue
            try:
                sz = q.stat().st_size
                q.unlink()
                self.bytes -= sz
            except OSError:
                continue

    def clear(self) -> None:
        """Drop every cached window (used when a fresh, fixed train pool is built)."""
        if self.root is None:
            return
        for q in self.root.glob("*.npz"):
            try:
                q.unlink()
            except OSError:
                continue
        self.bytes = 0


def _read_rgb_crop(path: str, y0: int, y1: int, width: int) -> np.ndarray:
    """Decode only rows `[y0, y1)` of a TIFF as `uint8 (rows, width, 3)`.

    Pillow's `crop` decodes the whole image first (>1 GB for a tall well, per
    window). `tifffile` + `zarr` reads just the needed strips/tiles. Any problem
    (library missing, palette/gray/CMYK layout, odd shape) falls back to Pillow.
    """
    try:
        import tifffile
        import zarr

        with tifffile.TiffFile(path) as tf:
            if len(tf.series) < 1:
                raise ValueError("no series")
            ser = tf.series[0]
            shape = tuple(ser.shape)
            if (
                len(shape) != 3
                or shape[2] not in (3, 4)
                or shape[1] != int(width)
                or str(ser.dtype) != "uint8"
                or int(y1) > shape[0]
            ):
                raise ValueError(f"layout {shape} {ser.dtype} not plain (H, W, 3)")
            store = ser.aszarr()
            try:
                arr = zarr.open(store, mode="r")
                if hasattr(arr, "shape") and len(arr.shape) != 3:  # zarr group (pyramid)
                    arr = arr["0"]
                crop = np.ascontiguousarray(arr[int(y0) : int(y1), :, :3])
            finally:
                close = getattr(store, "close", None)
                if close is not None:
                    close()
        if crop.dtype == np.uint8 and crop.shape == (int(y1) - int(y0), int(width), 3):
            return crop
    except Exception:
        pass
    with Image.open(path) as im:
        return np.asarray(im.crop((0, int(y0), int(width), int(y1))).convert("RGB"), dtype=np.uint8)


def _plan_window(well: dict[str, Any], ya: int) -> tuple[np.ndarray, Any]:
    zone = np.asarray(json.loads(well["zone"]), dtype=np.float64).reshape(-1, 4)
    wins = plan_scoring_windows(well["height"], zone)
    return zone, next(w for w in wins if w.y_score0 == int(ya))


def _rgb_and_maps(
    well: dict[str, Any],
    win: Any,
    *,
    v2_model: Any,
    device: Any,
    v2_cache_dir: Path | None = None,
    train_cache: V2DiskCache | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(rgb uint8, maps float, rel_u8)` of one window, through the caches."""
    h = win.height
    w = int(well["width"])
    key = f"{well['wid']}_{win.y_ctx0}_{win.y_ctx1}_{w}"

    rgb: np.ndarray | None = None
    maps: np.ndarray | None = None
    if train_cache is not None:
        hit = train_cache.get(key)
        if hit is not None and hit[1].shape[:2] == (h, w):
            maps_u8, rgb = hit
            maps = maps_u8.astype(np.float32) * (1.0 / 255.0)
    if rgb is None:
        rgb = _read_rgb_crop(well["path"], win.y_ctx0, win.y_ctx1, w)
        if rgb.shape[0] != h:
            raise RuntimeError(f"{well['wid']}: decoded rows {rgb.shape[0]} != window height {h}")
    rel_u8 = np.rint(rel_x_values(w) * GX_LUT_SCALE).astype(np.uint8)

    if maps is None:
        cp = v2_cache_dir / f"{key}.npz" if v2_cache_dir is not None else None
        if cp is not None and cp.is_file():
            maps = np.load(cp)["maps"]
        if maps is None:
            v2_offloaded = False
            if str(device).startswith("cuda") and v2_model is not None and hasattr(v2_model, "parameters"):
                try:
                    p0 = next(v2_model.parameters())
                    if p0.device.type != "cuda":
                        v2_model.to(device)
                        v2_offloaded = True
                except StopIteration:
                    pass
            try:
                maps = compute_frozen_v2_maps(v2_model, rgb, rel_u8, device)
            finally:
                if v2_offloaded:
                    v2_model.to("cpu")
            if cp is not None:
                v2_cache_dir.mkdir(parents=True, exist_ok=True)
                np.savez(cp, maps=maps)
        if train_cache is not None:
            maps_u8 = np.clip(np.rint(np.asarray(maps, dtype=np.float32) * 255.0), 0.0, 255.0).astype(
                np.uint8
            )
            train_cache.put(key, maps_u8, rgb)
    return rgb, maps, rel_u8


def _warm_window(
    well: dict[str, Any],
    ya: int,
    *,
    v2_model: Any,
    device: Any,
    train_cache: V2DiskCache | None,
) -> None:
    """Fill the uint8 train cache only: no 7ch float input, no GT targets."""
    _, win = _plan_window(well, ya)
    _rgb_and_maps(well, win, v2_model=v2_model, device=device, train_cache=train_cache)


def augment_rgb_channels(
    x7: np.ndarray,
    rng: np.random.Generator,
    *,
    p: float = 0.5,
) -> np.ndarray:
    """Train-only random RGB channel permutation (leaves `rel_x` and `v2` channels untouched)."""
    x = np.asarray(x7)
    if float(p) > 0.0 and rng.random() < float(p):
        perm = rng.permutation(3)
        x[:3] = x[:3][perm].copy()
    return x


def _flip_curves_and_zone_h(
    parsed_curves: list[list[np.ndarray]],
    zone: np.ndarray,
    width: int,
) -> tuple[list[list[np.ndarray]], np.ndarray]:
    """Exact horizontal mirror `x -> (width - 1) - x` of parsed curves and zone rects."""
    w_max = float(max(0, int(width) - 1))
    flipped_curves: list[list[np.ndarray]] = []
    for curve in parsed_curves:
        fparts: list[np.ndarray] = []
        for part in curve:
            a = np.asarray(part, dtype=np.float64)
            if a.ndim == 2 and a.shape[0] >= 2:
                b = a.copy()
                b[:, 0] = w_max - b[:, 0]
                fparts.append(b)
        flipped_curves.append(fparts)
    z = np.asarray(zone, dtype=np.float64).reshape(-1, 4).copy()
    if z.size:
        x0 = z[:, 0].copy()
        x1 = z[:, 2].copy()
        z[:, 0] = np.clip(w_max - x1, 0.0, w_max)
        z[:, 2] = np.clip(w_max - x0, 0.0, w_max)
    return flipped_curves, z


def _window_arrays(
    well: dict[str, Any],
    ya: int,
    yb: int,
    *,
    v2_model: Any,
    device: Any,
    v2_cache_dir: Path | None = None,
    train_cache: V2DiskCache | None = None,
    hflip: bool = False,
) -> tuple[np.ndarray, dict[str, Any], Any, np.ndarray]:
    """Load one window: `7ch` input, GT instance targets, window object, `v2_c10` ridge."""
    zone, win = _plan_window(well, ya)
    w = int(well["width"])
    rgb, maps, rel_u8 = _rgb_and_maps(
        well, win, v2_model=v2_model, device=device, v2_cache_dir=v2_cache_dir, train_cache=train_cache
    )
    parsed = [split_parts(c) for c in json.loads(well["curves"])]
    if hflip:
        # Mirror RGB, frozen v2 maps, curves and zone horizontally while keeping
        # `rel_x` monotonically 0->1 left-to-right (equivalent to flipping rel_x
        # with the image and then recomputing `1.0 - rel_x`). Never mutates cache.
        rgb = np.ascontiguousarray(rgb[:, ::-1, :])
        maps = np.ascontiguousarray(maps[:, :, ::-1])
        parsed, zone = _flip_curves_and_zone_h(parsed, zone, w)
    x7 = build_phase5_input(rgb, rel_u8, maps)
    tgt = build_window_instance_targets(parsed, zone, win, w)
    return x7, tgt, win, maps[0]


def _bucket_hw(height: int, width: int, *, h_bucket: int = 576, w_bucket: int = 256) -> tuple[int, int]:
    """Fixed `(h, w)` bucket for a window, so cudnn autotunes a handful of shapes.

    Interior windows are `1600 + 2*64 = 1728` rows, so with a 576 bucket the
    whole run uses `1728 / 1152 / 576` heights instead of one shape per well.
    """
    h = int(math.ceil(max(1, int(height)) / float(h_bucket))) * int(h_bucket)
    w = int(math.ceil(max(1, int(width)) / float(w_bucket))) * int(w_bucket)
    return max(h, int(height)), max(w, int(width))


def _to_torch(
    batch_x: list[np.ndarray],
    tgts: list[dict[str, Any]],
    device: Any,
    *,
    bucket_hw: tuple[int, int] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Pad one window to a `x32` multiple so backbone strides and GT masks align.

    ConvNeXt's stem uses `floor(H/4)`, so an unpadded odd width would give
    `floor(W/4) != ceil(W/4)` masks and the loss/dice einsum would crash.
    `bucket_hw` rounds up to a fixed training shape (`cudnn.benchmark` would
    otherwise re-tune every distinct well width, which dominated the A6000 step
    time).
    """
    import torch

    if len(batch_x) != 1:
        raise ValueError("Phase 5 training runs one 1600px window per step; batch padding is not supported")
    h = max(x.shape[1] for x in batch_x)
    w = max(x.shape[2] for x in batch_x)
    if bucket_hw is not None:
        pad_h = int(bucket_hw[0])
        pad_w = int(bucket_hw[1])
        if pad_h < h or pad_w < w:
            raise ValueError(f"bucket_hw {bucket_hw} smaller than window {(h, w)}")
    else:
        pad_h = int(math.ceil(h / 32.0)) * 32
        pad_w = int(math.ceil(w / 32.0)) * 32
    x_pad = np.zeros((1, len(INPUT_CHANNEL_NAMES), pad_h, pad_w), dtype=np.float32)
    x_pad[0, :, :h, :w] = batch_x[0]
    h4, w4 = pad_h // MASK_STRIDE, pad_w // MASK_STRIDE
    gt_masks, gt_obj, overlap, valid = [], [], [], []
    for t in tgts:
        k = int(t["masks"].shape[0])
        m = np.zeros((1, max(1, k), h4, w4), dtype=np.float16)
        if k:
            m[0, :k, : t["masks"].shape[1], : t["masks"].shape[2]] = t["masks"]
        gt_masks.append(m)
        gt_obj.append(np.asarray(t["objectness"], dtype=np.float32).reshape(-1))
        ov = np.zeros((1, h4, w4), dtype=np.float16)
        ov[0, : t["overlap"].shape[0], : t["overlap"].shape[1]] = t["overlap"]
        overlap.append(ov)
        va = np.zeros((1, h4, w4), dtype=np.float16)
        va[0, : t["valid"].shape[0], : t["valid"].shape[1]] = t["valid"]
        valid.append(va)
    x_t = torch.from_numpy(x_pad).to(device)
    gt = {
        "masks": torch.from_numpy(np.concatenate(gt_masks, axis=0)).to(device),
        "obj": torch.from_numpy(np.concatenate(gt_obj, axis=0)).to(device),
        "overlap": torch.from_numpy(np.concatenate(overlap, axis=0)).to(device),
        "valid": torch.from_numpy(np.concatenate(valid, axis=0)).to(device),
        "orig_hw": (h, w),
    }
    return x_t, gt


# --- Evaluation -------------------------------------------------------------

def evaluate_windows(
    model: Any,
    device: Any,
    samples: list[tuple[dict[str, Any], int, int, np.ndarray | None]],
    *,
    v2_model: Any,
    v2_cache_dir: Path | None,
    obj_thr: float = 0.5,
    mask_thr: float = 0.45,
) -> list[dict[str, Any]]:
    """Decode + official `Curve-PQ` on already-cached/loaded windows (batch 1).

    Returns per-window diagnostics, not just PQ: a `0.0` gate is uninformative
    unless we know whether it was zero selected masks (`p_obj` below `obj_thr`),
    zero decoded curves, or wrong geometry.
    """
    import torch

    was_training = bool(getattr(model, "training", False))
    model.eval()
    out: list[dict[str, Any]] = []
    with torch.inference_mode():
        for well, ya, yb, cached_x7 in samples:
            if cached_x7 is not None:
                # No TIFF decode / v2 pass: window, targets and ridge come from the
                # cached 7ch input (channel 4 is `v2_c10`).
                zone_w, win = _plan_window(well, ya)
                x7 = cached_x7
                tgt = build_window_instance_targets(
                    [split_parts(c) for c in json.loads(well["curves"])], zone_w, win, int(well["width"])
                )
                ridge = np.asarray(cached_x7[4], dtype=np.float32)
            else:
                x7, tgt, win, ridge = _window_arrays(
                    well, ya, yb, v2_model=v2_model, device=device, v2_cache_dir=v2_cache_dir
                )
            x_t, _ = _to_torch([x7], [tgt], device, bucket_hw=_bucket_hw(win.height, int(well["width"])))
            with torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else _nullctx():
                pred = model(x_t)
            obj = torch.sigmoid(pred["objectness_logits"])[0].float()
            mask_prob_max = float(torch.sigmoid(pred["mask_logits"]).max().item())
            masks = select_query_masks(
                pred,
                obj_thr=obj_thr,
                mask_thr=mask_thr,
                crop_hw=(int(win.height), int(well["width"])),
            )
            curves = decode_masks_to_curves(masks, ridge, mask_stride=MASK_STRIDE, mask_thr=mask_thr)
            zone = np.asarray(json.loads(well["zone"]), dtype=np.float64).reshape(-1, 4)
            zone_local = local_zone_rects(zone, win, int(well["width"]))
            gt_local = localize_curves([split_parts(c) for c in json.loads(well["curves"])], win.y_ctx0)
            pq = score_window_pq(
                gt_local,
                curves,
                win.height,
                int(well["width"]),
                zone=zone_local if zone_local.size else None,
            )
            out.append(
                {
                    "well": str(well["wid"]),
                    "ya": int(ya),
                    "pq": float(pq) if pq is not None else None,
                    "n_pred_curves": int(len(curves)),
                    "n_gt_curves": int(tgt["n_curves"]),
                    "n_selected_masks": int(len(masks)),
                    "p_obj_min": float(obj.min().item()),
                    "p_obj_mean": float(obj.mean().item()),
                    "p_obj_max": float(obj.max().item()),
                    "mask_prob_max": mask_prob_max,
                }
            )
    if was_training:
        model.train()
    return out


class _nullctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> bool:
        return False


# --- Training ---------------------------------------------------------------

def _ema_update(ema: Any, raw: Any, decay: float) -> None:
    import torch

    with torch.no_grad():
        for p_ema, p_raw in zip(ema.parameters(), raw.parameters()):
            p_ema.mul_(decay).add_(p_raw.detach(), alpha=1.0 - decay)
        for b_ema, b_raw in zip(ema.buffers(), raw.buffers()):
            b_ema.copy_(b_raw)


def _select_overfit_samples(
    wells: list[dict[str, Any]],
    idx: dict[str, Any],
    n_windows: int,
    *,
    stratify: bool = True,
) -> list[tuple[dict[str, Any], int, int]]:
    """Pick a small, representative gate set (not only the 24-34-curve extremes).

    A gate made only of the densest windows tests the shared-stem/crossing case
    but says nothing about the common 1-3 curve window. With `stratify` the
    picker round-robins three curve-count buckets (1-2, 3-4, >=5) and takes the
    hardest window inside each, so a failed gate cannot hide behind one regime.

    `stratify=False` keeps the old "hardest first" order (smoke timing pass).
    """
    rows: list[tuple[dict[str, Any], int, int, int, float]] = []
    seen: set[tuple[str, int]] = set()
    for i in range(len(idx["weights"])):
        well = wells[idx["well_ids"][i]]
        key = (well["wid"], int(idx["ya"][i]))
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            (
                well,
                int(idx["ya"][i]),
                int(idx["yb"][i]),
                int(idx["n_curves"][i]),
                float(idx["weights"][i]),
            )
        )
    if n_windows <= 0:
        return []
    if not stratify:
        rows.sort(key=lambda r: (-r[3], -r[4]))
        return [(w, a, b) for w, a, b, _, _ in rows[: int(n_windows)]]

    # Hardest-first inside each bucket; round-robin across buckets so the gate
    # mix is balanced even when one bucket is much larger than the others.
    buckets = {
        "low": sorted((r for r in rows if r[3] <= 2), key=lambda r: (-r[4], -r[3])),
        "mid": sorted((r for r in rows if 3 <= r[3] <= 4), key=lambda r: (-r[4], -r[3])),
        "high": sorted((r for r in rows if r[3] >= 5), key=lambda r: (-r[4], -r[3])),
    }
    queues = [buckets[k] for k in ("low", "mid", "high") if buckets[k]]
    out: list[tuple[dict[str, Any], int, int]] = []
    pos = 0
    while len(out) < int(n_windows) and any(queues):
        q = queues[pos % len(queues)]
        if q:
            w, a, b, _, _ = q.pop(0)
            out.append((w, a, b))
        pos += 1
        if not any(queues):
            break
    return out


def _select_train_pool(idx: dict[str, Any], size: int, seed: int) -> list[int]:
    """Fixed, weighted pool of `(well, window)` indices reused across epochs.

    The old loop re-sampled 4000 fresh windows every epoch, so the uint8 cache
    almost never hit (two 4k draws from ~194k overlap by ~80 windows) and every
    epoch paid the cold `v2` + TIFF cost (~38 h for 3x4000). Sampling one pool
    once and reshaping it per epoch turns epochs 2..E into warm cache passes.
    """
    n = max(0, int(size))
    total = int(idx["n_windows"])
    if n <= 0 or total <= 0:
        return []
    w = np.asarray(idx["weights"], dtype=np.float64)
    w = w / float(w.sum())
    rng = np.random.default_rng(int(seed))
    if n >= total:
        # A pool larger than the index is just a weighted permutation of all
        # windows; drawing with replacement and de-duplicating would silently
        # shrink it and waste cache budget.
        return [int(i) for i in rng.choice(total, size=total, replace=False, p=w)]
    picks = rng.choice(total, size=n, replace=False, p=w)
    return [int(i) for i in picks]


def effective_grad_accum(mode: str, grad_accum: int) -> int:
    """Optimizer updates per logged step.

    `smoke`/`overfit` are small-set gates, not throughput benchmarks: with the
    default `grad_accum=8` a 300-step overfit run did only 37 AdamW updates,
    which is why `dice` never left its initial plateau. Every gate step must be
    an update; the long `train` run keeps the requested accumulation.
    """
    g = max(1, int(grad_accum))
    return 1 if str(mode) in ("smoke", "overfit") else g


def _make_optimizer(model: Any, lr: float, backbone_lr_mult: float) -> Any:
    """AdamW with a smaller LR for the pretrained ConvNeXt than the fresh decoder.

    The query decoder, FPN and mask heads are randomly initialised while
    `convnext_base.fb_in1k` already fits the input distribution. Training both at
    the same LR either destabilises the backbone or starves the decoder.
    """
    import torch

    backbone_params = [p for p in model.encoder.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone_params}
    decoder_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    groups = [
        {"params": backbone_params, "lr": float(lr) * float(backbone_lr_mult), "name": "backbone"},
        {"params": decoder_params, "lr": float(lr), "name": "decoder"},
    ]
    return torch.optim.AdamW(groups, weight_decay=0.01)


def _lr_lambda(
    warmup_steps: int,
    total_steps: int,
    *,
    constant: bool,
    eta_min_ratio: float = 0.01,
):
    """Linear warmup then constant (gates) or cosine (long train).

    The old overfit schedule was a cosine annealing to `1e-6`; at 300 steps it
    dropped the LR before the randomly initialised decoder could move.
    """
    warmup = max(1, int(warmup_steps))
    total = max(1, int(total_steps))

    def fn(step: int) -> float:
        s = float(step)
        if s < warmup:
            return max(1e-3, s / warmup)
        if constant or total <= warmup:
            return 1.0
        prog = min(1.0, (s - warmup) / max(1.0, total - warmup))
        return eta_min_ratio + (1.0 - eta_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return fn


def oracle_decode_pq(
    tgt: dict[str, Any],
    ridge: np.ndarray,
    win: Any,
    well: dict[str, Any],
) -> tuple[float | None, int]:
    """Decode *GT* masks through the exact inference path and score them.

    If the rasterised GT band cannot be recovered by
    `decode_masks_to_curves` + `score_window_pq` (mean `> 0.95`), no model can
    pass the gate and the bug is in decode/coordinates/thresholds, not training.
    """
    width = int(well["width"])
    masks = np.asarray(tgt["masks"])
    curves = decode_masks_to_curves(masks, ridge, mask_stride=MASK_STRIDE, mask_thr=0.5)
    zone = np.asarray(json.loads(well["zone"]), dtype=np.float64).reshape(-1, 4)
    zone_local = local_zone_rects(zone, win, width)
    gt_local = localize_curves([split_parts(c) for c in json.loads(well["curves"])], win.y_ctx0)
    pq = score_window_pq(
        gt_local,
        curves,
        win.height,
        width,
        zone=zone_local if zone_local.size else None,
    )
    return (float(pq) if pq is not None else None), len(curves)


def run_phase5(
    *,
    data_root: str | Path,
    out_dir: str | Path,
    v2_weights: str | Path | None,
    mode: str = "train",
    batches: tuple[str, ...] = DEFAULT_BATCHES,
    epochs: int = 3,
    windows_per_epoch: int = 4000,
    grad_accum: int = 8,
    lr: float = 2e-4,
    backbone_lr_mult: float = 0.15,
    warmup_steps: int = 100,
    num_points: int = 12544,
    ema_decay: float = DEFAULT_EMA_DECAY,
    backbone: str = "convnext_base.fb_in1k",
    n_queries: int = N_QUERIES,
    attn_strides: tuple[int, ...] = DEFAULT_ATTN_STRIDES,
    pretrained: bool = True,
    grad_checkpointing: bool = False,
    max_wells: int = 0,
    refresh_index: bool = False,
    v2_cache_dir: str | Path | None = None,
    v2_cache_gb: float = 20.0,
    augment: bool = True,
    auto_resume: bool = True,
    resume_ckpt: str = "",
    skip_sha_check: bool = False,
    save_every_steps: int = DEFAULT_SAVE_EVERY_STEPS,
    save_every_min: float = DEFAULT_SAVE_EVERY_MIN,
    log_every: int = 20,
    smoke_windows: int = 5,
    overfit_windows: int = 8,
    overfit_steps: int = 1200,
    overfit_eval_every: int = 200,
    overfit_threshold: float = 0.90,
    oracle_threshold: float = 0.95,
    obj_thr: float = 0.5,
    mask_thr: float = 0.45,
    seed: int = SEED,
) -> dict[str, Any]:
    import torch

    t_start = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cache_p = Path(v2_cache_dir) if v2_cache_dir else None
    if mode in ("overfit", "smoke") and cache_p is None:
        cache_p = out_p / "v2_window_cache"
    # Train uses a separate uint8 cache: the overfit cache is float16 (accurate
    # ridge for the snap) and only ever holds 10-20 windows.
    train_cache = (
        V2DiskCache((Path(v2_cache_dir) / "train_u8") if v2_cache_dir else out_p / "v2_train_cache", v2_cache_gb)
        if mode == "train"
        else None
    )
    if mode == "train":
        # The float16 per-window `.npz` cache has no byte budget (~36 MB/window);
        # in `train` only the budgeted uint8 `V2DiskCache` may write to disk.
        cache_p = None

    v2_path = Path(v2_weights) if v2_weights else Path(find("convnext_tiny_v2_b01_b10_ema.pt", str(data_root)))
    v2_sha = sha256_file(v2_path)
    if not skip_sha_check:
        assert v2_sha.startswith(EXPECTED_V2_SHA_PREFIX), f"v2 SHA mismatch: {v2_sha}"

    wells = collect_wells(data_root, batches)
    idx = build_window_index(wells, out_p, refresh=refresh_index, max_wells=max_wells, batches=batches)
    print(f"[phase5] wells={len(wells)} windows={idx['n_windows']} mode={mode}", flush=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_cuda = str(device).startswith("cuda")
    if use_cuda:
        # `_bucket_hw` already collapses the window shapes to a few buckets, so
        # benchmark autotunes a handful of kernels once; the measured 0.831 s/warm
        # window on the A6000 was taken with this on.
        torch.backends.cudnn.benchmark = True
        try:
            # Leave VRAM headroom on native Linux; under WSL2/WDDM NVML reports
            # UINT64_MAX for per-process memory and WDDM commit governs limits.
            if not is_wsl() and os.environ.get("PHASE5_NO_MEM_FRAC") != "1":
                torch.cuda.set_per_process_memory_fraction(0.90)
        except (AttributeError, RuntimeError, ValueError):
            pass
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except (AttributeError, RuntimeError):
            pass
    print(f"[phase5] alloc_conf={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')} rss={_rss_gb():.2f}GB", flush=True)
    v2_model = load_frozen_v2_model(str(v2_path), device=device)

    attn_strides = tuple(int(s) for s in attn_strides)
    print(f"[phase5] attn_strides={attn_strides}", flush=True)
    model = build_window_query_segmenter(
        backbone=backbone,
        n_queries=int(n_queries),
        attn_strides=attn_strides,
        pretrained=bool(pretrained),
        grad_checkpointing=bool(grad_checkpointing),
    ).to(device)
    ema = build_window_query_segmenter(
        backbone=backbone,
        n_queries=int(n_queries),
        attn_strides=attn_strides,
        pretrained=False,
        grad_checkpointing=False,
    ).to(device)
    ema.load_state_dict(model.state_dict())
    ema.eval()

    accum = effective_grad_accum(mode, grad_accum)

    # ---- fixed train pool: one cold cache pass, then warm epochs -----------
    pool_indices: list[int] = []
    if mode == "train":
        pool_file = out_p / "phase5_train_pool.json"
        try:
            meta = json.loads(pool_file.read_text(encoding="utf-8")) if pool_file.is_file() else {}
        except (json.JSONDecodeError, OSError):
            meta = {}
        same_pool = (
            int(meta.get("requested", -1)) == int(windows_per_epoch)
            and int(meta.get("seed", -1)) == int(seed)
            and isinstance(meta.get("indices"), list)
        )
        if same_pool and bool(meta.get("warming_done", False)):
            pool_indices = [int(i) for i in meta["indices"]]
            cached_gb = train_cache.bytes / 1e9 if train_cache is not None else 0.0
            print(
                f"[phase5] train pool reused: {len(pool_indices)} windows (cache={cached_gb:.1f}GB)",
                flush=True,
            )
        else:
            # A partial (interrupted) warm pass resumes from the persisted list
            # instead of clearing the cache and paying the cold cost again.
            partial = same_pool and not bool(meta.get("warming_done", False))
            if partial:
                requested = [int(i) for i in meta["indices"]]
                print(f"[phase5] resuming warm pass with {len(requested)} windows", flush=True)
            else:
                requested = _select_train_pool(idx, int(windows_per_epoch), seed + 2000)
                pool_file.write_text(
                    json.dumps(
                        {
                            "requested": int(windows_per_epoch),
                            "seed": int(seed),
                            "indices": requested,
                            "warming_done": False,
                            "cache_gb": float(v2_cache_gb),
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                if train_cache is not None:
                    train_cache.clear()
            kept: list[int] = []
            added_bytes = 0
            t_warm = time.time()
            for j, i in enumerate(requested):
                b0 = train_cache.bytes if train_cache is not None else 0
                well = wells[idx["well_ids"][i]]
                _warm_window(
                    well,
                    int(idx["ya"][i]),
                    v2_model=v2_model,
                    device=device,
                    train_cache=train_cache,
                )
                kept.append(int(i))
                if train_cache is not None:
                    added_bytes += max(0, train_cache.bytes - b0)
                    if train_cache.budget and added_bytes > 0.90 * train_cache.budget:
                        print(
                            f"[phase5] WARN train pool truncated to {len(kept)}/{len(requested)} windows "
                            f"({train_cache.bytes/1e9:.1f}GB > 90% of {v2_cache_gb:.1f}GB); "
                            "raise --v2-cache-gb or lower --windows-per-epoch",
                            flush=True,
                        )
                        break
                if (j + 1) % 50 == 0 or j + 1 == len(requested):
                    el = (time.time() - t_warm) / 60.0
                    cached_gb = (train_cache.bytes / 1e9) if train_cache is not None else 0.0
                    print(
                        f"[phase5 warm cache {len(kept)}/{len(requested)}] "
                        f"{cached_gb:.1f}GB elapsed={el:.1f}min",
                        flush=True,
                    )
            pool_indices = kept
            pool_file.write_text(
                json.dumps(
                    {
                        "requested": int(windows_per_epoch),
                        "seed": int(seed),
                        "indices": pool_indices,
                        "warming_done": True,
                        "cache_gb": float(v2_cache_gb),
                        "cache_bytes": int(train_cache.bytes) if train_cache is not None else 0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        if not pool_indices:
            raise RuntimeError("train pool is empty (no windows selected)")
        if use_cuda and v2_model is not None and hasattr(v2_model, "to"):
            # All pool windows are cached on disk now; free v2 weights and
            # warm-pass allocator fragments before training starts.
            v2_model.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            print("[phase5] offloaded frozen v2_model to CPU after warm cache", flush=True)
        total_opt_steps = max(1, int(epochs) * int(math.ceil(len(pool_indices) / float(accum))))
        print(
            f"[phase5] train pool={len(pool_indices)} epochs={epochs} grad_accum={accum} "
            f"-> {total_opt_steps} optimizer steps",
            flush=True,
        )
    elif mode == "overfit":
        total_opt_steps = max(1, int(overfit_steps) // accum)
        print(f"[phase5] overfit grad_accum={accum} -> {total_opt_steps} optimizer steps", flush=True)
    else:
        total_opt_steps = 1

    opt = _make_optimizer(model, float(lr), float(backbone_lr_mult))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        _lr_lambda(warmup_steps, total_opt_steps, constant=(mode == "overfit")),
    )

    def _payload(epoch_index: int, chunk_pos: int, total_chunks: int, in_epoch: bool) -> dict[str, Any]:
        return build_ckpt_payload(
            {
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "v2_sha": v2_sha,
                "backbone": backbone,
                "n_queries": int(n_queries),
                "attn_strides": list(attn_strides),
            },
            epoch_index=epoch_index,
            chunk_pos=chunk_pos,
            global_step=global_step,
            in_epoch=in_epoch,
            total_chunks=total_chunks,
        )

    global_step = 0
    start_ep, start_chunk = 0, 0
    if mode == "train":
        ckpt_p = out_p / "last.pt"
        if resume_ckpt:
            ckpt_p = Path(resume_ckpt)
        if ckpt_p.is_file() and (auto_resume or resume_ckpt):
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"])
            ema.load_state_dict(ckpt["ema"])
            opt.load_state_dict(ckpt["opt"])
            if "sched" in ckpt:
                sched.load_state_dict(ckpt["sched"])
            cursor = resolve_resume_cursor(ckpt)
            start_ep, start_chunk, global_step = cursor.epoch, cursor.chunk, cursor.global_step
            print(f"[phase5] resumed from {ckpt_p} epoch={start_ep} chunk={start_chunk} step={global_step}", flush=True)

    rng = np.random.default_rng(seed)
    report: dict[str, Any] = {"mode": mode, "v2_sha": v2_sha, "n_windows": idx["n_windows"], "epochs": []}
    loss_hist: list[dict[str, float]] = []

    def _save(epoch_index: int, chunk_pos: int, total_chunks: int, in_epoch: bool) -> None:
        atomic_torch_save(_payload(epoch_index, chunk_pos, total_chunks, in_epoch), out_p / "last.pt")
        (out_p / "phase5_heartbeat.json").write_text(
            json.dumps(
                {
                    "mode": mode,
                    "epoch_index": int(epoch_index),
                    "chunk_pos": int(chunk_pos),
                    "total_chunks": int(total_chunks),
                    "global_step": int(global_step),
                    "in_epoch": bool(in_epoch),
                    "updated_unix": time.time(),
                    "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def _maybe_save(epoch_index: int, chunk_pos: int, total_chunks: int, last_step: int, last_s: float) -> tuple[int, float]:
        if should_checkpoint(global_step, last_step, time.time(), last_s, int(save_every_steps), float(save_every_min)):
            _save(epoch_index, chunk_pos, total_chunks, True)
            print(f"[phase5 ckpt] ep={epoch_index} chunk={chunk_pos}/{total_chunks} step={global_step}", flush=True)
            return global_step, time.time()
        return last_step, last_s

    if mode == "smoke":
        picks = _select_overfit_samples(wells, idx, int(smoke_windows), stratify=False)
        # `HANDOFF.md`: the smoke benchmark must include the highest well.
        tallest = max(range(len(wells)), key=lambda wi: wells[wi]["height"])
        tall_rows = [i for i in range(idx["n_windows"]) if idx["well_ids"][i] == tallest]
        if tall_rows and all(p[0]["wid"] != wells[tallest]["wid"] for p in picks):
            ti = tall_rows[0]
            tall = (wells[tallest], int(idx["ya"][ti]), int(idx["yb"][ti]))
            picks = (picks[: max(0, len(picks) - 1)] or [tall]) + [tall]
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        data_s, step_s = 0.0, 0.0
        for k, (well, ya, yb) in enumerate(picks):
            if use_cuda:
                torch.cuda.synchronize()
            d0 = time.time()
            x7, tgt, win, ridge = _window_arrays(well, ya, yb, v2_model=v2_model, device=device, v2_cache_dir=cache_p)
            x_t, gt = _to_torch([x7], [tgt], device, bucket_hw=_bucket_hw(win.height, int(well["width"])))
            if use_cuda:
                torch.cuda.synchronize()
            d1 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else _nullctx():
                pred = model(x_t)
                loss, parts = window_query_loss(pred, gt["masks"], gt["obj"], gt["overlap"], gt["valid"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            _ema_update(ema, model, float(ema_decay))
            if use_cuda:
                torch.cuda.synchronize()
            data_s += d1 - d0
            step_s += time.time() - d1
            global_step += 1
            print(
                f"[smoke {k + 1}/{len(picks)}] {well['wid']} win@y={ya} W={well['width']} "
                f"h={win.height} loss={parts['loss']:.3f} dice={parts['dice_coef']:.3f} "
                f"gt={int(parts['n_gt'])} t={(time.time() - t0):.1f}s",
                flush=True,
            )
        per_window = (time.time() - t0) / max(1, len(picks))
        # Second pass over the same windows: v2 maps + RGB crop are cached now,
        # which is the steady state of the long train run (it is what the
        # 10-14 h budget must be measured on).
        warm_s = 0.0
        for k, (well, ya, yb) in enumerate(picks):
            if use_cuda:
                torch.cuda.synchronize()
            d0 = time.time()
            x7, tgt, win, ridge = _window_arrays(well, ya, yb, v2_model=v2_model, device=device, v2_cache_dir=cache_p)
            x_t, gt = _to_torch([x7], [tgt], device, bucket_hw=_bucket_hw(win.height, int(well["width"])))
            with torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else _nullctx():
                pred = model(x_t)
                loss, parts = window_query_loss(pred, gt["masks"], gt["obj"], gt["overlap"], gt["valid"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            _ema_update(ema, model, float(ema_decay))
            if use_cuda:
                torch.cuda.synchronize()
            warm_s += time.time() - d0
        per_window_warm = warm_s / max(1, len(picks))
        per_window_data_cold = data_s / max(1, len(picks))
        peak_gb = float(torch.cuda.max_memory_allocated() / 1e9) if use_cuda else 0.0
        pool = int(windows_per_epoch)
        # Train samples ONE fixed pool, pays the cold data pass once, then runs
        # `epochs` warm passes over the same cache. The old estimate assumed all
        # `3*4000` windows were warm, which is impossible when every epoch draws
        # fresh windows (two 4k draws from ~194k overlap by ~80).
        plan_hours = (pool * per_window_data_cold + int(epochs) * pool * per_window_warm) / 3600.0
        plan_steps = int(epochs) * int(math.ceil(pool / float(max(1, int(grad_accum)))))
        rep = {
            "mode": "smoke",
            "windows": len(picks),
            "seconds_per_window": round(per_window, 3),
            "seconds_per_window_warm": round(per_window_warm, 3),
            "data_seconds_per_window": round(per_window_data_cold, 3),
            "step_seconds_per_window": round(step_s / max(1, len(picks)), 3),
            "peak_vram_gb": round(peak_gb, 3),
            "est_full_run_hours": round(plan_hours, 2),
            "est_full_run_hours_cold": round(per_window * pool * int(epochs) / 3600.0, 2),
            "est_full_run_hours_warm_only": round(per_window_warm * pool * int(epochs) / 3600.0, 2),
            "estimate_basis": "pool_once_then_warm_cache",
            "train_plan": {
                "pool_windows": pool,
                "epochs": int(epochs),
                "grad_accum": max(1, int(grad_accum)),
                "optimizer_steps": plan_steps,
                "cold_data_pass_hours": round(pool * per_window_data_cold / 3600.0, 2),
                "warm_epochs_hours": round(int(epochs) * pool * per_window_warm / 3600.0, 2),
            },
            "v2_sha": v2_sha,
            "channels": list(INPUT_CHANNEL_NAMES),
            "backbone": backbone,
            "attn_strides": list(attn_strides),
            "attn_tokens_full_window": estimate_attention_tokens(
                WINDOW_H + 2 * CONTEXT_PX, 3500, attn_strides
            ),
        }
        (out_p / "phase5_smoke_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2), flush=True)
        return rep

    def _diag_summary(diags: list[dict[str, Any]]) -> dict[str, Any]:
        pq = [float(d["pq"]) for d in diags if d["pq"] is not None]
        return {
            "mean_pq": float(np.mean(pq)) if pq else 0.0,
            "n_windows": len(diags),
            "n_pred_per_win": float(np.mean([d["n_pred_curves"] for d in diags])) if diags else 0.0,
            "n_gt_per_win": float(np.mean([d["n_gt_curves"] for d in diags])) if diags else 0.0,
            "n_selected_per_win": float(np.mean([d["n_selected_masks"] for d in diags])) if diags else 0.0,
            "p_obj_min": float(min(d["p_obj_min"] for d in diags)) if diags else 0.0,
            "p_obj_mean": float(np.mean([d["p_obj_mean"] for d in diags])) if diags else 0.0,
            "p_obj_max": float(max(d["p_obj_max"] for d in diags)) if diags else 0.0,
            "mask_prob_max": float(max(d["mask_prob_max"] for d in diags)) if diags else 0.0,
        }

    def _log_eval(tag: str, diags: list[dict[str, Any]]) -> dict[str, Any]:
        gate = overfit_gate_decision(
            [d["pq"] for d in diags],
            threshold=float(overfit_threshold),
            min_windows=min(10, len(diags)),
        )
        s = _diag_summary(diags)
        print(
            f"[overfit eval {tag}] mean_pq={gate['mean_pq']:.4f} passed={gate['passed']} "
            f"pred/win={s['n_pred_per_win']:.1f} gt/win={s['n_gt_per_win']:.1f} "
            f"sel/win={s['n_selected_per_win']:.1f} p_obj={s['p_obj_min']:.3f}/{s['p_obj_mean']:.3f}/{s['p_obj_max']:.3f} "
            f"mask_prob_max={s['mask_prob_max']:.3f} lr={opt.param_groups[-1]['lr']:.2e}",
            flush=True,
        )
        return {"step": int(tag.split(":")[0]) if ":" in tag else 0, "overfit_gate": gate, "summary": s, "windows": diags}

    if mode == "overfit":
        picks = _select_overfit_samples(wells, idx, int(overfit_windows))
        samples: list[tuple[dict[str, Any], int, int, np.ndarray]] = []
        prepared: list[tuple[np.ndarray, dict[str, Any], tuple[int, int]]] = []
        oracle_rows: list[dict[str, Any]] = []
        for well, ya, yb in picks:
            x7, tgt, win, ridge = _window_arrays(well, ya, yb, v2_model=v2_model, device=device, v2_cache_dir=cache_p)
            # float16 halves the resident set (16 x 169 MB -> 1.4 GB) and the
            # cast happens inside `_to_torch` anyway.
            x7 = np.asarray(x7, dtype=np.float16)
            samples.append((well, ya, yb, x7))
            prepared.append((x7, tgt, _bucket_hw(win.height, int(well["width"]))))
            pq, n_pred = oracle_decode_pq(tgt, ridge, win, well)
            oracle_rows.append(
                {
                    "well": str(well["wid"]),
                    "ya": int(ya),
                    "pq": pq,
                    "n_pred_curves": int(n_pred),
                    "n_gt_curves": int(tgt["n_curves"]),
                }
            )
        oracle_vals = [r["pq"] for r in oracle_rows if r["pq"] is not None]
        oracle_mean = float(np.mean(oracle_vals)) if oracle_vals else 0.0
        print(
            f"[phase5 overfit] prepared {len(samples)} windows (cache={cache_p}) rss={_rss_gb():.2f}GB",
            flush=True,
        )
        for r in oracle_rows:
            print(
                f"[oracle] {r['well']} win@y={r['ya']} pq={r['pq']} pred={r['n_pred_curves']} gt={r['n_gt_curves']}",
                flush=True,
            )
        print(f"[oracle] mean_pq={oracle_mean:.4f} (threshold {float(oracle_threshold):.2f})", flush=True)
        report["oracle_check"] = {
            "mean_pq": oracle_mean,
            "threshold": float(oracle_threshold),
            "passed": bool(oracle_mean >= float(oracle_threshold)),
            "windows": oracle_rows,
        }
        if float(oracle_threshold) > 0 and oracle_mean < float(oracle_threshold):
            (out_p / "phase5_overfit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            raise RuntimeError(
                f"oracle decode check failed: GT masks decode to mean_pq={oracle_mean:.4f} "
                f"< {float(oracle_threshold):.2f}; fix decode/coordinates/thresholds before training"
            )
        gc.collect()
        model.train()
        opt.zero_grad(set_to_none=True)
        last_step, last_s = 0, time.time()
        t0 = time.time()
        for step in range(int(overfit_steps)):
            x7b, tgt, bucket = prepared[step % len(prepared)]
            x_t, gt = _to_torch([x7b], [tgt], device, bucket_hw=bucket)
            with torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else _nullctx():
                pred = model(x_t)
                loss, parts = window_query_loss(
                    pred, gt["masks"], gt["obj"], gt["overlap"], gt["valid"], num_points=int(num_points)
                )
            (loss / float(accum)).backward()
            if (step + 1) % accum == 0 or step + 1 == int(overfit_steps):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                global_step += 1
                _ema_update(ema, model, float(ema_decay))
                last_step, last_s = _maybe_save(0, step + 1, int(overfit_steps), last_step, last_s)
            if step == 0 or (step + 1) % max(1, int(log_every)) == 0:
                loss_hist.append({"step": float(step + 1), **{k: float(v) for k, v in parts.items()}})
                print(
                    f"[overfit {step + 1}/{overfit_steps}] loss={parts['loss']:.3f} "
                    f"dice={parts['dice']:.3f} dice_coef={parts['dice_coef']:.3f} "
                    f"bce={parts['mask_bce']:.3f} obj={parts['obj_focal']:.3f} "
                    f"gt={int(parts['n_gt'])} rss={_rss_gb():.2f}GB",
                    flush=True,
                )
            if int(overfit_eval_every) > 0 and (step + 1) % int(overfit_eval_every) == 0:
                # Gate on the RAW model: with EMA decay 0.9985 the EMA is still
                # ~initialisation after a few hundred steps, which produced the
                # `mean_pq=0.0000` evaluations on the A6000.
                diags = evaluate_windows(model, device, samples, v2_model=v2_model, v2_cache_dir=cache_p, obj_thr=obj_thr, mask_thr=mask_thr)
                report["epochs"].append(_log_eval(f"{step + 1}", diags))
        diags = evaluate_windows(model, device, samples, v2_model=v2_model, v2_cache_dir=cache_p, obj_thr=obj_thr, mask_thr=mask_thr)
        final_eval = _log_eval(f"{int(overfit_steps)}:final", diags)
        gate = final_eval["overfit_gate"]
        report["epochs"].append(final_eval)
        atomic_torch_save(_payload(0, int(overfit_steps), int(overfit_steps), False), out_p / "last.pt")
        atomic_torch_save({"model": ema.state_dict(), "v2_sha": v2_sha, "backbone": backbone, "n_queries": int(n_queries), "attn_strides": list(attn_strides)}, out_p / FINAL_EMA_NAME)
        atomic_torch_save({"model": model.state_dict(), "v2_sha": v2_sha, "backbone": backbone, "n_queries": int(n_queries), "attn_strides": list(attn_strides)}, out_p / "phase5_overfit_model.pt")
        rep = {
            "mode": "overfit",
            "windows": len(samples),
            "steps": int(overfit_steps),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "mean_pq": gate["mean_pq"],
            "per_window_pq": [d["pq"] for d in diags],
            "oracle_check": report["oracle_check"],
            "gate": gate,
            "loss_hist": loss_hist,
        }
        (out_p / "phase5_overfit_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: rep[k] for k in ("windows", "steps", "elapsed_min", "mean_pq", "gate")}, indent=2), flush=True)
        return rep

    report["train_plan"] = {
        "pool_windows": len(pool_indices),
        "epochs": int(epochs),
        "grad_accum": int(accum),
        "optimizer_steps": int(total_opt_steps),
        "cache_bytes": int(train_cache.bytes) if train_cache is not None else 0,
        "lr": float(lr),
        "backbone_lr_mult": float(backbone_lr_mult),
        "warmup_steps": int(warmup_steps),
    }
    last_step, last_s = global_step, time.time()
    oom_skips_total = 0
    for ep in range(start_ep, int(epochs)):
        # Same fixed pool every epoch, reshuffled: epochs 2..E are warm cache
        # passes (~0.8 s/window) instead of a fresh cold draw (~11 s/window).
        local = np.random.default_rng(seed + 3000 + ep)
        order = local.permutation(len(pool_indices))
        chunks = [int(pool_indices[int(j)]) for j in order]
        ep_t0 = time.time()
        ep_losses: list[float] = []
        ep_oom_skips = 0
        accum_valid = 0
        opt.zero_grad(set_to_none=True)
        for ci in chunks_to_run(len(chunks), start_chunk if ep == start_ep else 0):
            i = chunks[ci]
            well = wells[idx["well_ids"][i]]
            do_hflip = bool(augment and rng.random() < 0.5)
            x7, tgt, win, ridge = _window_arrays(
                well,
                int(idx["ya"][i]),
                int(idx["yb"][i]),
                v2_model=v2_model,
                device=device,
                v2_cache_dir=cache_p,
                train_cache=train_cache,
                hflip=do_hflip,
            )
            if augment:
                augment_rgb_channels(x7, rng, p=0.5)
                augment_v2_channels(x7, rng)
            x_t = gt = pred = loss = None
            try:
                x_t, gt = _to_torch([x7], [tgt], device, bucket_hw=_bucket_hw(win.height, int(well["width"])))
                with torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else _nullctx():
                    pred = model(x_t)
                    loss, parts = window_query_loss(
                        pred, gt["masks"], gt["obj"], gt["overlap"], gt["valid"], num_points=int(num_points)
                    )
                (loss / float(accum)).backward()
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                x_t = gt = pred = loss = None
                opt.zero_grad(set_to_none=True)
                accum_valid = 0
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()
                oom_skips_total += 1
                ep_oom_skips += 1
                first_line = str(exc).splitlines()[0] if str(exc) else repr(exc)
                print(
                    f"[phase5 OOM skip #{oom_skips_total}] ep={ep} chunk={ci + 1}/{len(chunks)} "
                    f"wid={well['wid']} W={well['width']} H={win.height}: {first_line}",
                    flush=True,
                )
                continue
            finally:
                x_t = gt = pred = loss = None
            accum_valid += 1
            ep_losses.append(parts["loss"])
            if use_cuda and int(well["width"]) > 3072:
                # Release oversized allocator blocks after rare W>3072 outliers
                # so they do not pin 20-30 GB of WDDM commit across normal windows.
                torch.cuda.empty_cache()
            if ((ci + 1) % accum == 0 or ci + 1 == len(chunks)) and accum_valid > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                global_step += 1
                accum_valid = 0
                _ema_update(ema, model, float(ema_decay))
                last_step, last_s = _maybe_save(ep, ci + 1, len(chunks), last_step, last_s)
            if (ci + 1) % max(1, int(log_every)) == 0 or ci + 1 == len(chunks):
                mean_recent = float(np.mean(ep_losses[-max(1, log_every):])) if ep_losses else 0.0
                print(
                    f"[phase5 ep={ep} {ci + 1}/{len(chunks)}] step={global_step} loss={mean_recent:.4f} "
                    f"dice_coef={parts['dice_coef']:.3f} gt={int(parts['n_gt'])} oom={ep_oom_skips} "
                    f"cache={(train_cache.bytes / 1e9) if train_cache is not None else 0.0:.1f}GB rss={_rss_gb():.2f}GB "
                    f"elapsed={(time.time() - ep_t0) / 60.0:.1f}min",
                    flush=True,
                )
                (out_p / "phase5_heartbeat.json").write_text(
                    json.dumps(
                        {
                            "mode": mode,
                            "epoch_index": ep,
                            "chunk_pos": ci + 1,
                            "total_chunks": len(chunks),
                            "global_step": global_step,
                            "oom_skips": oom_skips_total,
                            "in_epoch": True,
                            "updated_unix": time.time(),
                            "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        ep_stat = {
            "epoch": ep + 1,
            "global_step": global_step,
            "mean_loss": float(np.mean(ep_losses)) if ep_losses else 0.0,
            "oom_skips": ep_oom_skips,
            "elapsed_min": round((time.time() - ep_t0) / 60.0, 2),
            "chunks": len(chunks),
        }
        report["epochs"].append(ep_stat)
        report["oom_skips_total"] = oom_skips_total
        print(f"[phase5 epoch {ep + 1}/{epochs}] {json.dumps(ep_stat)}", flush=True)
        _save(ep, len(chunks), len(chunks), False)
        atomic_torch_save(_payload(ep, len(chunks), len(chunks), False), out_p / f"epoch_{ep + 1}.pt")
        (out_p / "phase5_run_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    final_p = out_p / FINAL_EMA_NAME
    atomic_torch_save({"model": ema.state_dict(), "v2_sha": v2_sha, "backbone": backbone, "n_queries": int(n_queries), "attn_strides": list(attn_strides)}, final_p)
    report["final_ema"] = str(final_p)
    report["elapsed_min_total"] = round((time.time() - t_start) / 60.0, 2)
    (out_p / "phase5_run_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[phase5] saved EMA -> {final_p}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5 per-window query instance segmenter (b01..b10 only)")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--v2-weights", default="")
    ap.add_argument("--mode", choices=("train", "smoke", "overfit"), default="train")
    ap.add_argument("--batches", default=",".join(DEFAULT_BATCHES))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument(
        "--windows-per-epoch",
        type=int,
        default=4000,
        help="size of the FIXED train pool; every epoch reshuffles the same pool so epochs 2..E hit the warm cache",
    )
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument(
        "--backbone-lr-mult",
        type=float,
        default=0.15,
        help="LR multiplier for the pretrained ConvNeXt relative to the fresh query decoder",
    )
    ap.add_argument("--warmup-steps", type=int, default=100, help="linear LR warmup before constant/cosine schedule")
    ap.add_argument("--num-points", type=int, default=12544, help="Mask2Former point samples per matched mask")
    ap.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    ap.add_argument("--backbone", default="convnext_base.fb_in1k")
    ap.add_argument("--n-queries", type=int, default=N_QUERIES)
    ap.add_argument(
        "--attn-stride",
        default=",".join(str(s) for s in DEFAULT_ATTN_STRIDES),
        help="comma-separated backbone strides for query cross-attention, e.g. '16,32'",
    )
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--refresh-index", action="store_true")
    ap.add_argument("--v2-cache-dir", default="")
    ap.add_argument(
        "--v2-cache-gb",
        type=float,
        default=20.0,
        help="LRU budget for the uint8 train-mode v2/rgb cache (0 disables it)",
    )
    ap.add_argument(
        "--no-augment",
        action="store_true",
        help="disable train-only jitter of the frozen v2 channels (never used by gates/inference)",
    )
    ap.add_argument("--resume", default="")
    ap.add_argument("--no-auto-resume", action="store_true")
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--save-every-steps", type=int, default=DEFAULT_SAVE_EVERY_STEPS)
    ap.add_argument("--save-every-min", type=float, default=DEFAULT_SAVE_EVERY_MIN)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--smoke-windows", type=int, default=5)
    ap.add_argument("--overfit-windows", type=int, default=8, help="small representative gate set (mixed curve counts)")
    ap.add_argument("--overfit-steps", type=int, default=1200)
    ap.add_argument("--overfit-eval-every", type=int, default=200)
    ap.add_argument("--overfit-threshold", type=float, default=0.90)
    ap.add_argument(
        "--oracle-threshold",
        type=float,
        default=0.95,
        help="GT-mask decode+PQ sanity check that must pass before overfit training (0 disables)",
    )
    ap.add_argument("--obj-thr", type=float, default=0.5)
    ap.add_argument("--mask-thr", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    rep = run_phase5(
        data_root=args.data_root,
        out_dir=args.out_dir,
        v2_weights=args.v2_weights or None,
        mode=args.mode,
        batches=tuple(b.strip() for b in args.batches.split(",") if b.strip()),
        epochs=args.epochs,
        windows_per_epoch=args.windows_per_epoch,
        grad_accum=args.grad_accum,
        lr=args.lr,
        backbone_lr_mult=args.backbone_lr_mult,
        warmup_steps=args.warmup_steps,
        num_points=args.num_points,
        ema_decay=args.ema_decay,
        backbone=args.backbone,
        n_queries=args.n_queries,
        attn_strides=tuple(int(s) for s in args.attn_stride.split(",") if s.strip()),
        pretrained=not args.no_pretrained,
        grad_checkpointing=bool(args.grad_checkpointing),
        max_wells=args.max_wells,
        refresh_index=bool(args.refresh_index),
        v2_cache_dir=args.v2_cache_dir or None,
        v2_cache_gb=args.v2_cache_gb,
        augment=not args.no_augment,
        auto_resume=not args.no_auto_resume,
        resume_ckpt=args.resume,
        skip_sha_check=bool(args.skip_sha_check),
        save_every_steps=args.save_every_steps,
        save_every_min=args.save_every_min,
        log_every=args.log_every,
        smoke_windows=args.smoke_windows,
        overfit_windows=args.overfit_windows,
        overfit_steps=args.overfit_steps,
        overfit_eval_every=args.overfit_eval_every,
        overfit_threshold=args.overfit_threshold,
        oracle_threshold=args.oracle_threshold,
        obj_thr=args.obj_thr,
        mask_thr=args.mask_thr,
        seed=args.seed,
    )
    if args.mode == "overfit" and not rep.get("gate", {}).get("passed", False):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
