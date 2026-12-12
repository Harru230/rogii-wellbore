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


def build_window_index(
    wells: list[dict[str, Any]],
    out_dir: Path,
    *,
    refresh: bool = False,
    max_wells: int = 0,
) -> dict[str, Any]:
    """Flat `(well, window)` index with a hardness weight, cached on disk."""
    cache = out_dir / "phase5_window_index.json"
    if cache.is_file() and not refresh:
        try:
            idx = json.loads(cache.read_text(encoding="utf-8"))
            if (
                idx.get("n_wells") == len(wells)
                and idx.get("max_wells", 0) == int(max_wells)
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
                return z["maps_u8"], z["rgb_u8"]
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
        os.replace(tmp, p)
        self.bytes += p.stat().st_size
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


def _window_arrays(
    well: dict[str, Any],
    ya: int,
    yb: int,
    *,
    v2_model: Any,
    device: Any,
    v2_cache_dir: Path | None = None,
    train_cache: V2DiskCache | None = None,
) -> tuple[np.ndarray, dict[str, Any], Any]:
    """Load one window: `7ch` input, GT instance targets, window object, `v2_c10` ridge."""
    zone = np.asarray(json.loads(well["zone"]), dtype=np.float64).reshape(-1, 4)
    wins = plan_scoring_windows(well["height"], zone)
    win = next(w for w in wins if w.y_score0 == int(ya))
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
        # Pillow's `crop` still loads the whole TIFF, but cropping before
        # `convert` avoids a second full-image RGB copy. The uint8 cache above
        # is what actually removes the decode from warm steps.
        with Image.open(well["path"]) as im:
            rgb = np.asarray(
                im.crop((0, win.y_ctx0, w, win.y_ctx1)).convert("RGB"), dtype=np.uint8
            )
        if rgb.shape[0] != h:
            raise RuntimeError(f"{well['wid']}: decoded rows {rgb.shape[0]} != window height {h}")
    rel_u8 = np.rint(rel_x_values(w) * GX_LUT_SCALE).astype(np.uint8)

    if maps is None:
        cp = v2_cache_dir / f"{key}.npz" if v2_cache_dir is not None else None
        if cp is not None and cp.is_file():
            maps = np.load(cp)["maps"]
        if maps is None:
            maps = compute_frozen_v2_maps(v2_model, rgb, rel_u8, device)
            if cp is not None:
                v2_cache_dir.mkdir(parents=True, exist_ok=True)
                np.savez(cp, maps=maps)
        if train_cache is not None:
            maps_u8 = np.clip(np.rint(np.asarray(maps, dtype=np.float32) * 255.0), 0.0, 255.0).astype(
                np.uint8
            )
            train_cache.put(key, maps_u8, rgb)
    x7 = build_phase5_input(rgb, rel_u8, maps)

    parsed = [split_parts(c) for c in json.loads(well["curves"])]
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
) -> list[float | None]:
    """Decode + official `Curve-PQ` on already-cached/loaded windows (batch 1)."""
    import torch

    model.eval()
    out: list[float | None] = []
    with torch.inference_mode():
        for well, ya, yb, cached_x7 in samples:
            x7, tgt, win, ridge = _window_arrays(well, ya, yb, v2_model=v2_model, device=device, v2_cache_dir=v2_cache_dir)
            if cached_x7 is not None:
                x7 = cached_x7
            x_t, _ = _to_torch([x7], [tgt], device, bucket_hw=_bucket_hw(win.height, int(well["width"])))
            with torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else _nullctx():
                pred = model(x_t)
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
            out.append(pq if pq is None else float(pq))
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
) -> list[tuple[dict[str, Any], int, int]]:
    """Pick the hardest windows: most curves first (shared stems/crossings live there)."""
    order = sorted(range(len(idx["weights"])), key=lambda i: (-idx["n_curves"][i], idx["weights"][i]))
    out: list[tuple[dict[str, Any], int, int]] = []
    seen: set[tuple[str, int]] = set()
    for i in order:
        well = wells[idx["well_ids"][i]]
        key = (well["wid"], int(idx["ya"][i]))
        if key in seen:
            continue
        seen.add(key)
        out.append((well, int(idx["ya"][i]), int(idx["yb"][i])))
        if len(out) >= int(n_windows):
            break
    return out


def effective_grad_accum(mode: str, grad_accum: int) -> int:
    """Optimizer updates per logged step.

    `smoke`/`overfit` are small-set gates, not throughput benchmarks: with the
    default `grad_accum=8` a 300-step overfit run did only 37 AdamW updates,
    which is why `dice` never left its initial plateau. Every gate step must be
    an update; the long `train` run keeps the requested accumulation.
    """
    g = max(1, int(grad_accum))
    return 1 if str(mode) in ("smoke", "overfit") else g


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
    ema_decay: float = EMA_DECAY,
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
    overfit_windows: int = 16,
    overfit_steps: int = 300,
    overfit_eval_every: int = 100,
    overfit_threshold: float = 0.90,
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

    v2_path = Path(v2_weights) if v2_weights else Path(find("convnext_tiny_v2_b01_b10_ema.pt", str(data_root)))
    v2_sha = sha256_file(v2_path)
    if not skip_sha_check:
        assert v2_sha.startswith(EXPECTED_V2_SHA_PREFIX), f"v2 SHA mismatch: {v2_sha}"

    wells = collect_wells(data_root, batches)
    idx = build_window_index(wells, out_p, refresh=refresh_index, max_wells=max_wells)
    print(f"[phase5] wells={len(wells)} windows={idx['n_windows']} mode={mode}", flush=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_cuda = str(device).startswith("cuda")
    if use_cuda:
        torch.backends.cudnn.benchmark = True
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

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.01)
    accum = effective_grad_accum(mode, grad_accum)
    if mode == "overfit":
        total_opt_steps = max(1, int(overfit_steps) // accum)
        print(f"[phase5] overfit grad_accum={accum} -> {total_opt_steps} optimizer steps", flush=True)
    else:
        total_opt_steps = max(1, int(epochs) * max(1, int(windows_per_epoch)) // accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=1e-6)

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
        picks = _select_overfit_samples(wells, idx, int(smoke_windows))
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
        peak_gb = float(torch.cuda.max_memory_allocated() / 1e9) if use_cuda else 0.0
        rep = {
            "mode": "smoke",
            "windows": len(picks),
            "seconds_per_window": round(per_window, 3),
            "seconds_per_window_warm": round(per_window_warm, 3),
            "data_seconds_per_window": round(data_s / max(1, len(picks)), 3),
            "step_seconds_per_window": round(step_s / max(1, len(picks)), 3),
            "peak_vram_gb": round(peak_gb, 3),
            "est_full_run_hours": round(per_window_warm * int(windows_per_epoch) * int(epochs) / 3600.0, 2),
            "est_full_run_hours_cold": round(per_window * int(windows_per_epoch) * int(epochs) / 3600.0, 2),
            "estimate_basis": "warm_cache",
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

    if mode == "overfit":
        picks = _select_overfit_samples(wells, idx, int(overfit_windows))
        samples: list[tuple[dict[str, Any], int, int, np.ndarray]] = []
        prepared: list[tuple[np.ndarray, dict[str, Any], tuple[int, int]]] = []
        for well, ya, yb in picks:
            x7, tgt, win, ridge = _window_arrays(well, ya, yb, v2_model=v2_model, device=device, v2_cache_dir=cache_p)
            # float16 halves the resident set (16 x 169 MB -> 1.4 GB) and the
            # cast happens inside `_to_torch` anyway.
            x7 = np.asarray(x7, dtype=np.float16)
            samples.append((well, ya, yb, x7))
            prepared.append((x7, tgt, _bucket_hw(win.height, int(well["width"]))))
        print(
            f"[phase5 overfit] prepared {len(samples)} windows (cache={cache_p}) rss={_rss_gb():.2f}GB",
            flush=True,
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
                loss, parts = window_query_loss(pred, gt["masks"], gt["obj"], gt["overlap"], gt["valid"])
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
                    f"focal={parts['mask_focal']:.3f} pw={parts['pos_weight']:.1f} "
                    f"gt={int(parts['n_gt'])} rss={_rss_gb():.2f}GB",
                    flush=True,
                )
            if int(overfit_eval_every) > 0 and (step + 1) % int(overfit_eval_every) == 0:
                pqs = evaluate_windows(ema, device, samples, v2_model=v2_model, v2_cache_dir=cache_p, obj_thr=obj_thr, mask_thr=mask_thr)
                gate = overfit_gate_decision(pqs, threshold=float(overfit_threshold), min_windows=min(10, len(samples)))
                print(f"[overfit eval {step + 1}] mean_pq={gate['mean_pq']:.4f} passed={gate['passed']}", flush=True)
                report["epochs"].append({"step": step + 1, "overfit_gate": gate})
        pqs = evaluate_windows(ema, device, samples, v2_model=v2_model, v2_cache_dir=cache_p, obj_thr=obj_thr, mask_thr=mask_thr)
        gate = overfit_gate_decision(pqs, threshold=float(overfit_threshold), min_windows=min(10, len(samples)))
        atomic_torch_save(_payload(0, int(overfit_steps), int(overfit_steps), False), out_p / "last.pt")
        atomic_torch_save({"model": ema.state_dict(), "v2_sha": v2_sha, "backbone": backbone, "n_queries": int(n_queries), "attn_strides": list(attn_strides)}, out_p / FINAL_EMA_NAME)
        rep = {
            "mode": "overfit",
            "windows": len(samples),
            "steps": int(overfit_steps),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "mean_pq": gate["mean_pq"],
            "per_window_pq": pqs,
            "gate": gate,
            "loss_hist": loss_hist,
        }
        (out_p / "phase5_overfit_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: rep[k] for k in ("windows", "steps", "elapsed_min", "mean_pq", "gate")}, indent=2), flush=True)
        return rep

    last_step, last_s = global_step, time.time()
    for ep in range(start_ep, int(epochs)):
        local = np.random.default_rng(seed + 1000 + ep)
        picks = local.choice(
            idx["n_windows"],
            size=int(windows_per_epoch),
            replace=int(windows_per_epoch) > idx["n_windows"],
            p=np.asarray(idx["weights"], dtype=np.float64) / float(np.sum(idx["weights"])),
        )
        chunks = [int(k) for k in picks]
        ep_t0 = time.time()
        ep_losses: list[float] = []
        opt.zero_grad(set_to_none=True)
        for ci in chunks_to_run(len(chunks), start_chunk if ep == start_ep else 0):
            i = chunks[ci]
            well = wells[idx["well_ids"][i]]
            x7, tgt, win, ridge = _window_arrays(
                well,
                int(idx["ya"][i]),
                int(idx["yb"][i]),
                v2_model=v2_model,
                device=device,
                v2_cache_dir=cache_p,
                train_cache=train_cache,
            )
            if augment:
                augment_v2_channels(x7, rng)
            x_t, gt = _to_torch([x7], [tgt], device, bucket_hw=_bucket_hw(win.height, int(well["width"])))
            with torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else _nullctx():
                pred = model(x_t)
                loss, parts = window_query_loss(pred, gt["masks"], gt["obj"], gt["overlap"], gt["valid"])
            (loss / float(accum)).backward()
            ep_losses.append(parts["loss"])
            if (ci + 1) % accum == 0 or ci + 1 == len(chunks):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                global_step += 1
                _ema_update(ema, model, float(ema_decay))
                last_step, last_s = _maybe_save(ep, ci + 1, len(chunks), last_step, last_s)
            if (ci + 1) % max(1, int(log_every)) == 0 or ci + 1 == len(chunks):
                mean_recent = float(np.mean(ep_losses[-max(1, log_every):])) if ep_losses else 0.0
                print(
                    f"[phase5 ep={ep} {ci + 1}/{len(chunks)}] step={global_step} loss={mean_recent:.4f} "
                    f"dice_coef={parts['dice_coef']:.3f} gt={int(parts['n_gt'])} "
                    f"cache={train_cache.bytes / 1e9:.1f}GB rss={_rss_gb():.2f}GB "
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
            "elapsed_min": round((time.time() - ep_t0) / 60.0, 2),
            "chunks": len(chunks),
        }
        report["epochs"].append(ep_stat)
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
    ap.add_argument("--windows-per-epoch", type=int, default=4000)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema-decay", type=float, default=EMA_DECAY)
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
    ap.add_argument("--overfit-windows", type=int, default=16)
    ap.add_argument("--overfit-steps", type=int, default=300)
    ap.add_argument("--overfit-eval-every", type=int, default=100)
    ap.add_argument("--overfit-threshold", type=float, default=0.90)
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
        obj_thr=args.obj_thr,
        mask_thr=args.mask_thr,
        seed=args.seed,
    )
    if args.mode == "overfit" and not rep.get("gate", {}).get("passed", False):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
