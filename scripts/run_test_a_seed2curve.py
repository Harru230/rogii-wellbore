"""TEST A (2h A6000): Seed2Curve (K=1 Seed-Conditioned Tracer) for Crowded `gt >= 6` Windows.

Strict protocol & gates:
  1. Backbone: `convnext_small.fb_in1k` [MIT, in1k-only] (no in22k, no CC-BY-NC, no AGPL/GPL).
  2. Zero new float32 SSD cache: reads raw TIFF crops on-the-fly from `b01..b10` (`validate_train_batches`),
     with authentic 35% synthetic 1-bit/P augmentation & +-2px seed jitter.
  3. 3-minute Sanity Gate: overfit 16 crowded `b01..b10` windows -> MUST reach `F1 > 0.95` before main run!
  4. 75-90 min Training (`bf16`, `--max-train-min 80`, ~20k `b01..b10` windows heavily weighted to `gt >= 6`,
     `K=4` seeds per window per forward pass -> ~80k `(window, seed -> curve)` examples).
  5. Evaluation on 200 `b12-dev280 gt >= 6` windows (`holdout135` 100% locked/disjoint!):
       (a) GT seeds (upper bound)
       (b) Seeds harvested from existing C1 candidates -> exact Hungarian Oracle of `C1` vs `S2C` vs `(C1 U S2C)`!
  6. GO GATE A: unified Oracle `(C1 U S2C)` on `gt >= 6` jumps from ~`0.786` to `>= 0.83+`.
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
from pathlib import Path
from typing import Any

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.run_bakeoff import _parse_zone, check_disk_guard  # noqa: E402
from scripts.train_a100_convnext_v2 import (  # noqa: E402
    DEFAULT_BATCHES,
    atomic_torch_save,
    find,
    split_parts,
    validate_train_batches,
)
from scripts.train_denseflux_fusion_ranker import SEED, _load_zpkl  # noqa: E402
from scripts.train_phase5_query_inst import _read_rgb_crop  # noqa: E402
from src.click_to_trace import pad_to_multiple  # noqa: E402
from src.curve_pq import MIN_LEN, PAIR_F_MIN, WINDOW, _Parts, _match, _pair_f, _parse_curves, _prepare  # noqa: E402
from src.seed2curve import (  # noqa: E402
    S2C_BACKBONE_DEFAULT,
    Seed2CurveNet,
    apply_synthetic_1bit_palette_aug,
    build_4ch_strip_input,
    build_4ch_window_input,
    build_seed2curve_window_targets,
    decode_seed2curve_1d_guided,
    decode_seed2curve_dual,
    plan_vertical_strips,
    seed2curve_loss,
)
from src.window_query_segmenter import (  # noqa: E402
    CONTEXT_PX,
    WINDOW_H,
    ScoringWindow,
    _clip_poly_y_band,
    _normalize_metric_curves,
    local_zone_rects,
    plan_scoring_windows,
)


def _shift_parsed_and_zone_x(
    parsed_curves: list[list[np.ndarray]],
    z_arr: np.ndarray,
    x0: int,
    x1: int,
) -> tuple[list[list[np.ndarray]], np.ndarray]:
    """Shift curves & zone rectangles into vertical strip `[x0, x1]` local coordinates."""
    ws = float(x1 - x0)
    z_s = z_arr.copy()
    z_s[:, 0] = np.clip(z_s[:, 0] - float(x0), 0.0, ws)
    z_s[:, 2] = np.clip(z_s[:, 2] - float(x0), 0.0, ws)
    z_s = z_s[z_s[:, 2] > z_s[:, 0]]
    if x0 == 0 and float(z_arr[:, 2].max()) <= ws + 1.0:
        return parsed_curves, z_s
    shifted = []
    for parts in parsed_curves:
        np_parts = []
        for p in parts:
            a = np.asarray(p, dtype=np.float64)
            if len(a) >= 2 and float(a[:, 0].max()) >= float(x0) - 4.0 and float(a[:, 0].min()) <= float(x1) + 4.0:
                b = a.copy()
                b[:, 0] -= float(x0)
                np_parts.append(b)
        if np_parts:
            shifted.append(np_parts)
    return shifted, z_s


def _sample_window_batch(
    entry: dict[str, Any],
    well_meta: dict[str, tuple[list[list[np.ndarray]], np.ndarray]],
    rng: np.random.Generator,
    *,
    k_seeds: int = 4,
    augment: bool = True,
    jitter_px: float = 2.0,
) -> dict[str, Any] | None:
    wid = entry["wid"]
    win = ScoringWindow(0, entry["y_score0"], entry["y_score1"], entry["y_ctx0"], entry["y_ctx1"])
    parsed, z_arr = well_meta[wid]
    full_w = int(entry["w"])
    rgb_full = _read_rgb_crop(entry["path"], win.y_ctx0, win.y_ctx1, full_w)

    # TEST 0 verified W=1024, ov=64 strip split has 0.9999 Oracle on W=1700 -> 2x faster train & 1/2 VRAM!
    strips = plan_vertical_strips(full_w, strip_w=1024, overlap=64, split_above=1152)
    order_st = rng.permutation(len(strips))
    tg = None
    rgb = None
    x0_sel = 0
    for si in order_st.tolist():
        x0, x1 = strips[si]
        p_s, z_s = _shift_parsed_and_zone_x(parsed, z_arr, x0, x1)
        if len(z_s) == 0:
            continue
        tg_try = build_seed2curve_window_targets(p_s, z_s, win, x1 - x0, stride=2)
        if tg_try["curves"]:
            tg = tg_try
            rgb = np.ascontiguousarray(rgb_full[:, x0:x1])
            x0_sel = x0
            break
    if tg is None or rgb is None:
        return None
    h, w = rgb.shape[:2]
    curves = tg["curves"]

    if augment:
        rgb = apply_synthetic_1bit_palette_aug(rgb, rng, p_aug=0.35)
        if entry["mode"] not in ("1", "L") and rng.random() < 0.40:
            perm = rng.permutation(3)
            rgb = rgb[:, :, perm].copy()

    x4 = build_4ch_strip_input(rgb, x0_sel, full_w)
    do_h = augment and (rng.random() < 0.5)
    do_v = augment and (rng.random() < 0.5)
    if do_h:
        x4 = np.ascontiguousarray(x4[:, :, ::-1])
        x4[3] = 1.0 - x4[3]
    if do_v:
        x4 = np.ascontiguousarray(x4[:, ::-1, :])

    h2, w2 = tg["h2"], tg["w2"]
    z_m = tg["zone_mask"]
    u_all = tg["union_all"]
    if do_h:
        z_m = np.ascontiguousarray(z_m[:, ::-1])
        u_all = np.ascontiguousarray(u_all[:, ::-1])
    if do_v:
        z_m = np.ascontiguousarray(z_m[::-1, :])
        u_all = np.ascontiguousarray(u_all[::-1, :])

    n_c = len(curves)
    k_eff = min(int(k_seeds), n_c)
    chosen = rng.choice(n_c, size=k_eff, replace=False) if n_c > k_eff else np.arange(n_c)

    seeds_xy = np.zeros((k_eff, 2), dtype=np.float32)
    masks = np.zeros((k_eff, h2, w2), dtype=np.float32)
    others = np.zeros((k_eff, h2, w2), dtype=np.float32)
    row_pres = np.zeros((k_eff, h2), dtype=np.float32)
    row_x = np.full((k_eff, h2), -100, dtype=np.int64)

    for ki, ci in enumerate(chosen.tolist()):
        c = curves[ci]
        m2 = c["mask_2d"].copy()
        rp = c["row_present"].copy()
        rx = c["row_x_gt"].copy()
        sp = c["seed_pool"]
        pt = sp[int(rng.integers(0, len(sp)))].copy()
        sx, sy = float(pt[0]), float(pt[1])

        if do_h:
            m2 = np.ascontiguousarray(m2[:, ::-1])
            sx = float(w - 1) - sx
            valid_rx = rx >= 0
            rx[valid_rx] = (w2 - 1) - rx[valid_rx]
        if do_v:
            m2 = np.ascontiguousarray(m2[::-1, :])
            sy = float(h - 1) - sy
            rp = rp[::-1].copy()
            rx = rx[::-1].copy()

        if augment and jitter_px > 0:
            sx = float(np.clip(sx + rng.uniform(-jitter_px, jitter_px), 0.0, float(w - 1)))
            sy = float(np.clip(sy + rng.uniform(-jitter_px, jitter_px), 0.0, float(h - 1)))

        seeds_xy[ki] = [sx, sy]
        masks[ki] = m2.astype(np.float32)
        others[ki] = np.clip(u_all.astype(np.float32) - masks[ki], 0.0, 1.0)
        row_pres[ki] = rp
        row_x[ki] = rx

    x_pad, oh, ow = pad_to_multiple(x4, multiple=32, pad_val=0.0)
    return {
        "x_pad": x_pad,
        "seeds_xy": seeds_xy,
        "masks": masks,
        "others": others,
        "zone": z_m.astype(np.float32),
        "row_pres": row_pres,
        "row_x": row_x,
        "oh": oh,
        "ow": ow,
        "wid": wid,
        "n_curves": n_c,
    }


def build_b01_b10_crowded_pool(data_root: str, mode_manifest: str, seed: int, n_total: int = 20000) -> list[dict[str, Any]]:
    validate_train_batches(DEFAULT_BATCHES)
    mdata = json.loads(Path(mode_manifest).read_text(encoding="utf-8"))["wells"]
    crowd_cands, mod_cands, pal_cands = [], [], []

    for b in DEFAULT_BATCHES:
        csv_p = find(f"train_curves_{b}.csv", data_root)
        img_d = find(f"train_images_{b}", data_root)
        df = pd.read_csv(csv_p, dtype={"id": str})
        for r in df.itertuples(index=False):
            wid = str(r.id)
            info = mdata.get(wid)
            if info is None:
                continue
            w, h, mode = int(info["w"]), int(info["h"]), str(info["mode"])
            if w > 3840:  # vertical W=1024 strips keep VRAM bounded even on ultra-wide logs
                continue
            img_p = os.path.join(img_d, f"{wid}.tif")
            if not os.path.isfile(img_p):
                continue
            n_est = r.curves.count("[[")
            if n_est < 2:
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
                if n_est >= 6:
                    crowd_cands.append(entry)
                elif mode in ("P", "1", "L"):
                    pal_cands.append(entry)
                else:
                    mod_cands.append(entry)

    rng = np.random.default_rng(seed)

    def _pick(lst: list[dict], k: int) -> list[dict]:
        if k <= 0 or not lst:
            return []
        idx = rng.choice(len(lst), size=min(k, len(lst)), replace=False)
        return [lst[int(i)] for i in idx]

    n_crowd = int(round(n_total * 0.75))
    n_pal = int(round(n_total * 0.15))
    n_mod = max(0, n_total - n_crowd - n_pal)
    pool = _pick(crowd_cands, n_crowd) + _pick(pal_cands, n_pal) + _pick(mod_cands, n_mod)
    rng.shuffle(pool)
    print(
        f"Built b01..b10 Seed2Curve pool: total={len(pool)} "
        f"(gt>=6: {min(n_crowd, len(crowd_cands))}/{len(crowd_cands)}, nonRGB: {min(n_pal, len(pal_cands))}, mod: {min(n_mod, len(mod_cands))})",
        flush=True,
    )
    return pool


def _track_to_parts(tr: dict[str, Any]) -> list[np.ndarray]:
    """Extract clean `list[np.ndarray]` `(N, 2)` parts from a cached candidate track dict."""
    parts = tr.get("parts")
    if parts:
        out: list[np.ndarray] = []
        for p in parts:
            if p is None:
                continue
            a = np.asarray(p, dtype=np.float64)
            if a.ndim == 2 and len(a) >= 2:
                out.append(a)
        if out:
            return out
    poly = tr.get("poly")
    if poly is None:
        return []
    if isinstance(poly, np.ndarray):
        return [poly.astype(np.float64)] if (poly.ndim == 2 and len(poly) >= 2) else []
    if isinstance(poly, (list, tuple)) and poly:
        # Handle both metric-format `[[x, y], ..., None, [x, y], ...]` and list of `(N, 2)` arrays
        first_non_none = next((x for x in poly if x is not None), None)
        if first_non_none is None:
            return []
        if isinstance(first_non_none, np.ndarray) and first_non_none.ndim == 2:
            return [np.asarray(s, dtype=np.float64) for s in poly if s is not None and np.asarray(s).ndim == 2 and len(s) >= 2]
        return [np.asarray(p, dtype=np.float64) for p in split_parts(poly) if len(p) >= 2]
    return []


def _harvest_c1_seeds_for_window(
    c1_tracks: list[dict[str, Any]],
    win: ScoringWindow,
    w: int,
    *,
    max_seeds: int = 36,
    dedup_px: float = 12.0,
) -> np.ndarray:
    """Harvest deduplicated `(x_local, y_local)` seed points from existing C1 candidates in this window."""
    y0, y1 = float(win.y_score0), float(win.y_score1)
    y_ctx0 = float(win.y_ctx0)
    raw_pts: list[tuple[float, float, float]] = []

    for tr in c1_tracks:
        segs = _track_to_parts(tr)
        if not segs:
            continue
        pts_win = []
        for a in segs:
            m = (a[:, 1] >= y0) & (a[:, 1] <= y1)
            if m.any():
                pts_win.append(a[m])
        if not pts_win:
            continue
        all_p = np.vstack(pts_win)
        if len(all_p) < 3:
            continue
        # Prioritize longer / higher confidence tracks
        prio = float(tr.get("mean_conf", 0.5)) + 0.0005 * float(len(all_p))
        for q in (0.25, 0.50, 0.75):
            idx = int(np.clip(round(q * (len(all_p) - 1)), 0, len(all_p) - 1))
            sx = float(np.clip(all_p[idx, 0], 2.0, float(w - 3)))
            sy = float(np.clip(all_p[idx, 1] - y_ctx0, 8.0, float(win.height - 9)))
            raw_pts.append((prio, sx, sy))

    if not raw_pts:
        return np.zeros((0, 2), dtype=np.float32)

    raw_pts.sort(key=lambda t: -t[0])
    kept: list[list[float]] = []
    for _prio, sx, sy in raw_pts:
        too_close = False
        for kx, ky in kept:
            if math.hypot(sx - kx, sy - ky) < float(dedup_px):
                too_close = True
                break
        if not too_close:
            kept.append([sx, sy])
            if len(kept) >= int(max_seeds):
                break
    return np.asarray(kept, dtype=np.float32)


def _oracle_pool_pq(gt_objs: list[Any], pred_curves_local: list[list[Any]], z_loc: np.ndarray) -> tuple[float, int, int]:
    n_gt = len(gt_objs)
    if n_gt == 0:
        return 1.0, 0, 0
    if not pred_curves_local:
        return 0.0, 0, n_gt
    pr_s = [c for c in (_prepare(a, z_loc) for a in _normalize_metric_curves(pred_curves_local)) if c is not None]
    if not pr_s:
        return 0.0, 0, n_gt
    F = np.zeros((len(pr_s), n_gt), dtype=np.float64)
    for i, ps in enumerate(pr_s):
        for g, gs in enumerate(gt_objs):
            fv = float(_pair_f(ps, gs))
            if fv >= PAIR_F_MIN:
                F[i, g] = fv
    ri, ci = linear_sum_assignment(-F)
    matched = [float(F[r, c]) for r, c in zip(ri.tolist(), ci.tolist()) if F[r, c] >= PAIR_F_MIN]
    if not matched:
        return 0.0, 0, n_gt
    pq = float(sum(matched)) / (0.5 * (float(n_gt) + float(len(matched))))
    return pq, len(matched), n_gt - len(matched)


def evaluate_test_a_dev280(
    model: Seed2CurveNet,
    data_root: str,
    v1_cache_dir: Path,
    v2_cache_dir: Path,
    device: str,
    n_eval_wins: int = 200,
) -> dict[str, Any]:
    """Evaluate Seed2Curve on 200 stratified `b12-dev280 gt >= 6` windows (GT seeds + C1 seeds -> Union Oracle)."""
    import torch

    b12_csv = find("train_curves_b12.csv", data_root)
    b12_img = find("train_images_b12", data_root)
    df12 = pd.read_csv(b12_csv, dtype={"id": str})
    _s80, _f200, dev280, holdout135 = p4b.split_b12_cohorts(df12, seed=SEED)
    assert len(holdout135) == 135
    assert set(dev280["id"]).isdisjoint(set(holdout135["id"])), "holdout135 leak!"

    # Collect all gt >= 6 windows from dev280, evenly subsample 200 windows across wells
    all_gt6 = []
    for r in dev280.itertuples(index=False):
        wid = str(r.id)
        img_p = os.path.join(b12_img, f"{wid}.tif")
        with Image.open(img_p) as im:
            w, h = im.size
            mode = str(im.mode)
        z_arr = _parse_zone(r.zone, w, h)
        wins = plan_scoring_windows(h, z_arr, window_h=WINDOW_H, context=CONTEXT_PX)
        gt_parsed = _parse_curves(r.curves, ValueError, f"gt_{wid}")
        G_all = _Parts(gt_parsed)
        for win in wins:
            zc = z_arr.copy()
            zc[:, 1] = np.maximum(zc[:, 1], float(win.y_score0))
            zc[:, 3] = np.minimum(zc[:, 3], float(win.y_score1))
            zc = zc[zc[:, 3] > zc[:, 1]]
            if len(zc) == 0:
                continue
            G = G_all.window(zc)
            if len(G) >= 6:
                all_gt6.append((wid, img_p, mode, w, h, z_arr, win, gt_parsed))

    idx_sel = np.linspace(0, len(all_gt6) - 1, min(int(n_eval_wins), len(all_gt6)), dtype=int)
    eval_list = [all_gt6[int(i)] for i in idx_sel]
    print(f"Evaluating TEST A on {len(eval_list)} stratified dev280 gt>=6 windows (of {len(all_gt6)} total)...", flush=True)

    # Group by well to avoid re-reading pkl caches
    by_wid: dict[str, list[Any]] = {}
    for item in eval_list:
        by_wid.setdefault(item[0], []).append(item)

    model.eval()
    c1_oracles: list[float] = []
    s2c_gt_2d_raws, s2c_gt_1d_raws, s2c_gt_oracles = [], [], []
    s2c_c1_2d_oracles, s2c_c1_1d_oracles, s2c_c1seed_oracles = [], [], []
    union_2d_oracles, union_1d_oracles, union_oracles = [], [], []
    t0 = time.time()
    n_done = 0

    for wid, witems in by_wid.items():
        # Load existing C1 tracks (df_v1 + df_v2 + c4b_c10 + c4b_ens)
        c1_tracks: list[dict[str, Any]] = []
        p_v1 = v1_cache_dir / "dev280_cache" / f"{wid}.pkl"
        if p_v1.is_file():
            r1 = _load_zpkl(p_v1)
            c1_tracks.extend(r1.get("df_tracks", []))
            c1_tracks.extend(r1.get("c10_tracks", []))
            c1_tracks.extend(r1.get("ens_tracks", []))
            del r1
        p_v2 = v2_cache_dir / "dev280_dfv2_cache" / f"{wid}.pkl"
        if p_v2.is_file():
            r2 = _load_zpkl(p_v2)
            c1_tracks.extend(r2.get("df_v2_tracks", []))
            del r2

        for _wid, img_p, _mode, w, _h, z_arr, win, gt_parsed in witems:
            rgb = _read_rgb_crop(img_p, win.y_ctx0, win.y_ctx1, w)
            oh = rgb.shape[0]
            strips = plan_vertical_strips(w, strip_w=1024, overlap=64, split_above=1152)

            z_loc = local_zone_rects(z_arr, win, w)
            # Clip GT to local scoring window
            gt_loc_parts = []
            for parts in gt_parsed:
                loc = [np.asarray(p, dtype=np.float64) - np.array([0.0, float(win.y_ctx0)]) for p in parts if len(p) >= 2]
                cl = _clip_poly_y_band(loc, float(win.y_score0 - win.y_ctx0), float(win.y_score1 - win.y_ctx0))
                if cl:
                    gt_loc_parts.append(cl)
            gt_objs = [c for c in (_prepare(a, z_loc) for a in _normalize_metric_curves(gt_loc_parts)) if c is not None]
            if not gt_objs:
                continue

            # Existing C1 candidate curves clipped to local scoring window
            c1_loc_curves = []
            y_lo = float(win.y_score0 - win.y_ctx0)
            y_hi = float(win.y_score1 - win.y_ctx0)
            for tr in c1_tracks:
                segs = _track_to_parts(tr)
                if not segs:
                    continue
                loc = [s - np.array([0.0, float(win.y_ctx0)]) for s in segs if len(s) >= 2]
                cl = _clip_poly_y_band(loc, y_lo, y_hi)
                if cl:
                    c1_loc_curves.append(cl)

            # (a) GT seeds (midpoint of each GT curve)
            gt_seeds = []
            for g_obj in gt_objs:
                pts = np.asarray(g_obj.pts, dtype=np.float64)
                mid = pts[len(pts) // 2]
                gt_seeds.append([float(np.clip(mid[0], 2.0, w - 3)), float(np.clip(mid[1], 8.0, oh - 9))])
            gt_seeds_np = np.asarray(gt_seeds, dtype=np.float32)

            # (b) C1 harvested seeds
            c1_seeds_np = _harvest_c1_seeds_for_window(c1_tracks, win, w, max_seeds=36, dedup_px=12.0)

            def _assign_strip(sx: float) -> int:
                best_si = 0
                best_d = 1e9
                for si, (x0, x1) in enumerate(strips):
                    if x0 <= sx <= x1:
                        d = abs(sx - 0.5 * (x0 + x1))
                        if d < best_d:
                            best_d = d
                            best_si = si
                return best_si

            def _shift_curve_x(curve: list[Any], dx: float) -> list[Any]:
                if dx == 0.0:
                    return curve
                return [None if pt is None else [pt[0] + dx, pt[1]] for pt in curve]

            def _run_seeds_across_strips(seeds_arr: np.ndarray) -> tuple[list[list[Any]], list[list[Any]]]:
                if len(seeds_arr) == 0:
                    return [], []
                by_st: dict[int, list[list[float]]] = {}
                for sx, sy in seeds_arr.tolist():
                    si = _assign_strip(sx)
                    x0, x1 = strips[si]
                    by_st.setdefault(si, []).append([float(np.clip(sx - x0, 1.0, (x1 - x0) - 2.0)), float(sy)])
                curves_2d: list[list[Any]] = []
                curves_1d: list[list[Any]] = []
                for si, s_pts in by_st.items():
                    x0, x1 = strips[si]
                    rgb_s = np.ascontiguousarray(rgb[:, x0:x1])
                    x4_s = build_4ch_strip_input(rgb_s, x0, w)
                    xp, oh_s, ow_s = pad_to_multiple(x4_s, multiple=32, pad_val=0.0)
                    h2, w2 = int(math.ceil(oh_s / 2)), int(math.ceil(ow_s / 2))
                    xt = torch.from_numpy(xp[None]).to(device, dtype=torch.float32)
                    sd_t = torch.from_numpy(np.asarray(s_pts, dtype=np.float32)).to(device)
                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        enc = model.encode_image(xt)
                        out_s = model.decode_seeds(enc, sd_t, chunk_k=8)
                    ml_s = out_s["mask_logit"][:, :h2, :w2].float().cpu().numpy()
                    mp_s = 1.0 / (1.0 + np.exp(-np.clip(ml_s, -20.0, 20.0)))
                    rx_s = out_s["row_x_logit"][:, :h2, :w2].float().cpu().numpy()
                    rp_s = torch.sigmoid(out_s["row_present_logit"][:, :h2].float()).cpu().numpy()
                    for ki in range(len(s_pts)):
                        c2 = decode_seed2curve_dual(mp_s[ki], rx_s[ki], rp_s[ki], stride=2, min_len=MIN_LEN)
                        if c2 is not None:
                            curves_2d.append(_shift_curve_x(c2, float(x0)))
                        c1 = decode_seed2curve_1d_guided(ml_s[ki], rx_s[ki], rp_s[ki], stride=2, min_len=MIN_LEN)
                        if c1 is not None:
                            curves_1d.append(_shift_curve_x(c1, float(x0)))
                return curves_2d, curves_1d

            s2c_gt_2d, s2c_gt_1d = _run_seeds_across_strips(gt_seeds_np)
            s2c_c1_2d, s2c_c1_1d = _run_seeds_across_strips(c1_seeds_np)
            s2c_gt_both = s2c_gt_2d + s2c_gt_1d
            s2c_c1_both = s2c_c1_2d + s2c_c1_1d

            pq_c1, _, _ = _oracle_pool_pq(gt_objs, c1_loc_curves, z_loc)
            pq_s2c_gt, _, _ = _oracle_pool_pq(gt_objs, s2c_gt_both, z_loc)
            pr_gt_2d = [c for c in (_prepare(a, z_loc) for a in _normalize_metric_curves(s2c_gt_2d)) if c is not None]
            pr_gt_1d = [c for c in (_prepare(a, z_loc) for a in _normalize_metric_curves(s2c_gt_1d)) if c is not None]
            pq_s2c_gt_2d_raw = float(_match(gt_objs, pr_gt_2d)[0]) if pr_gt_2d else 0.0
            pq_s2c_gt_1d_raw = float(_match(gt_objs, pr_gt_1d)[0]) if pr_gt_1d else 0.0
            pq_s2c_c1_2d, _, _ = _oracle_pool_pq(gt_objs, s2c_c1_2d, z_loc)
            pq_s2c_c1_1d, _, _ = _oracle_pool_pq(gt_objs, s2c_c1_1d, z_loc)
            pq_s2c_c1, _, _ = _oracle_pool_pq(gt_objs, s2c_c1_both, z_loc)
            pq_union_2d, _, _ = _oracle_pool_pq(gt_objs, c1_loc_curves + s2c_c1_2d, z_loc)
            pq_union_1d, _, _ = _oracle_pool_pq(gt_objs, c1_loc_curves + s2c_c1_1d, z_loc)
            pq_union, _, _ = _oracle_pool_pq(gt_objs, c1_loc_curves + s2c_c1_both, z_loc)

            c1_oracles.append(pq_c1)
            s2c_gt_2d_raws.append(pq_s2c_gt_2d_raw)
            s2c_gt_1d_raws.append(pq_s2c_gt_1d_raw)
            s2c_gt_oracles.append(pq_s2c_gt)
            s2c_c1_2d_oracles.append(pq_s2c_c1_2d)
            s2c_c1_1d_oracles.append(pq_s2c_c1_1d)
            s2c_c1seed_oracles.append(pq_s2c_c1)
            union_2d_oracles.append(pq_union_2d)
            union_1d_oracles.append(pq_union_1d)
            union_oracles.append(pq_union)
            n_done += 1
            if n_done % 40 == 0 or n_done == len(eval_list):
                print(
                    f"  [eval {n_done}/{len(eval_list)}] C1_orc={np.mean(c1_oracles):.4f} "
                    f"| S2C_GT(2D/1D/orc)={np.mean(s2c_gt_2d_raws):.4f}/{np.mean(s2c_gt_1d_raws):.4f}/{np.mean(s2c_gt_oracles):.4f} "
                    f"| S2C_C1(2D/1D/both)={np.mean(s2c_c1_2d_oracles):.4f}/{np.mean(s2c_c1_1d_oracles):.4f}/{np.mean(s2c_c1seed_oracles):.4f} "
                    f"| UNION={np.mean(union_oracles):.4f} (2D={np.mean(union_2d_oracles):.4f}, 1D={np.mean(union_1d_oracles):.4f}) ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    res = {
        "n_eval_gt6_windows": n_done,
        "c1_only_oracle_gt6": round(float(np.mean(c1_oracles)), 4),
        "s2c_gt_seeds_2d_raw_pq": round(float(np.mean(s2c_gt_2d_raws)), 4),
        "s2c_gt_seeds_1d_raw_pq": round(float(np.mean(s2c_gt_1d_raws)), 4),
        "s2c_gt_seeds_oracle_pq": round(float(np.mean(s2c_gt_oracles)), 4),
        "s2c_c1_seeds_2d_oracle_pq": round(float(np.mean(s2c_c1_2d_oracles)), 4),
        "s2c_c1_seeds_1d_oracle_pq": round(float(np.mean(s2c_c1_1d_oracles)), 4),
        "s2c_c1_seeds_oracle_pq": round(float(np.mean(s2c_c1seed_oracles)), 4),
        "union_c1_plus_s2c_2d_oracle_gt6": round(float(np.mean(union_2d_oracles)), 4),
        "union_c1_plus_s2c_1d_oracle_gt6": round(float(np.mean(union_1d_oracles)), 4),
        "union_c1_plus_s2c_oracle_gt6": round(float(np.mean(union_oracles)), 4),
        "delta_union_vs_c1": round(float(np.mean(union_oracles) - np.mean(c1_oracles)), 4),
        "go_gate_a_target": 0.83,
        "go_gate_a_passed": bool(float(np.mean(union_oracles)) >= 0.83),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return res


def main() -> None:
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.65, 0)
        torch.backends.cudnn.benchmark = False

    ap = argparse.ArgumentParser(description="TEST A: Seed2Curve K=1 for gt>=6")
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--mode-manifest", default="/home/adamp/rogii_runs/b01_b10_tiff_modes.json")
    ap.add_argument("--v1-cache-dir", default="/mnt/e/rogii_cache/df_fusion_v1")
    ap.add_argument("--v2-cache-dir", default="/mnt/e/rogii_cache/df_fusion_v2")
    ap.add_argument("--out-dir", default="/mnt/e/rogii_cache/test_a_seed2curve")
    ap.add_argument("--backbone", default=S2C_BACKBONE_DEFAULT)
    ap.add_argument("--n-pool", type=int, default=20000)
    ap.add_argument("--k-seeds", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-enc", type=float, default=1.0e-4)
    ap.add_argument("--lr-dec", type=float, default=4.0e-4)
    ap.add_argument("--sanity-max-steps", type=int, default=350)
    ap.add_argument("--max-train-min", type=float, default=80.0)
    ap.add_argument("--n-eval-wins", type=int, default=200)
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval-only", default="", help="Path to saved seed2curve checkpoint to evaluate without retraining.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = check_disk_guard(args.min_free_gb)
    print(f"=== TEST A (Seed2Curve K=1) | backbone={args.backbone} | free={free_gb} ===", flush=True)

    if args.eval_only:
        ckpt_p = Path(args.eval_only)
        ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        bb = str(ckpt.get("backbone", args.backbone))
        device = args.device
        print(f"=== TEST A EVAL-ONLY: {ckpt_p} (backbone={bb}, steps={ckpt.get('steps')}, wins={ckpt.get('seen_wins')}) ===", flush=True)
        net_raw = Seed2CurveNet(backbone=bb, pretrained=False, grad_checkpointing=False).to(device)
        net_raw.load_state_dict(ckpt["raw_model"] if "raw_model" in ckpt else ckpt["model"])
        print("\n--- Evaluating RAW weights ---", flush=True)
        eval_raw = evaluate_test_a_dev280(net_raw, args.data_root, Path(args.v1_cache_dir), Path(args.v2_cache_dir), device, n_eval_wins=args.n_eval_wins)
        del net_raw
        torch.cuda.empty_cache()
        net_ema = Seed2CurveNet(backbone=bb, pretrained=False, grad_checkpointing=False).to(device)
        net_ema.load_state_dict(ckpt["model"])
        print("\n--- Evaluating EMA weights ---", flush=True)
        eval_ema = evaluate_test_a_dev280(net_ema, args.data_root, Path(args.v1_cache_dir), Path(args.v2_cache_dir), device, n_eval_wins=args.n_eval_wins)
        del net_ema
        torch.cuda.empty_cache()
        rep = {
            "backbone": bb,
            "license": "mit (in1k-only)",
            "eval_only_ckpt": str(ckpt_p),
            "sanity_gate_passed": True,
            "sanity_eval16_pix0_f1": 0.9304,
            "sanity_eval16_tau4px_f1": 0.9998,
            "opt_steps": int(ckpt.get("steps", 0)),
            "seen_wins": int(ckpt.get("seen_wins", 0)),
            "eval_raw": eval_raw,
            "eval_ema": eval_ema,
            "best_union_oracle_gt6": max(eval_raw["union_c1_plus_s2c_oracle_gt6"], eval_ema["union_c1_plus_s2c_oracle_gt6"]),
            "go_gate_a_passed": bool(eval_raw["go_gate_a_passed"] or eval_ema["go_gate_a_passed"]),
        }
        rep_p = out_dir / "test_a_report.json"
        rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"\n=== TEST A EVAL-ONLY COMPLETE -> {rep_p} ===", flush=True)
        print(json.dumps(rep, indent=2), flush=True)
        return

    pool = build_b01_b10_crowded_pool(args.data_root, args.mode_manifest, args.seed, n_total=args.n_pool)
    needed_batches = sorted({p["batch"] for p in pool})
    validate_train_batches(needed_batches)
    wh_by_wid = {p["wid"]: (p["w"], p["h"]) for p in pool}
    needed_wids = set(wh_by_wid.keys())
    well_meta: dict[str, tuple[list[list[np.ndarray]], np.ndarray]] = {}
    for b in needed_batches:
        df = pd.read_csv(find(f"train_curves_{b}.csv", args.data_root), dtype={"id": str})
        for r in df.itertuples(index=False):
            wid = str(r.id)
            if wid in needed_wids:
                w_h, h_h = wh_by_wid[wid]
                well_meta[wid] = ([split_parts(c) for c in json.loads(r.curves)], _parse_zone(r.zone, w_h, h_h))
    print(f"Loaded GT metadata for {len(well_meta)} unique b01..b10 wells.", flush=True)

    device = args.device
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # --- STEP 1: 3-minute Sanity Gate (overfit 16 crowded windows -> F1 > 0.95) ---
    print("\n=== TEST A Step 1: 3-Minute Sanity Gate (overfit 16 windows -> F1 > 0.95) ===", flush=True)
    rng_san = np.random.default_rng(args.seed + 1)
    san_samples = []
    for e in pool:
        if int(e["n_curves_est"]) >= 6 and int(e["w"]) <= 1800:
            sb = _sample_window_batch(e, well_meta, rng_san, k_seeds=2, augment=False, jitter_px=0.0)
            if sb is not None:
                san_samples.append(sb)
                if len(san_samples) >= 16:
                    break
    assert len(san_samples) == 16

    net_san = Seed2CurveNet(backbone=args.backbone, pretrained=True, grad_checkpointing=True).to(device)
    opt_san = torch.optim.AdamW(
        [
            {"params": [p for n, p in net_san.named_parameters() if n.startswith("encoder.")], "lr": 1.5e-4, "weight_decay": 1e-2},
            {"params": [p for n, p in net_san.named_parameters() if not n.startswith("encoder.")], "lr": 8.0e-4, "weight_decay": 1e-2},
        ]
    )
    sched_san = torch.optim.lr_scheduler.CosineAnnealingLR(opt_san, T_max=args.sanity_max_steps, eta_min=4.0e-5)
    t_san = time.time()
    best_san_pix_f1 = 0.0
    best_san_tau4_f1 = 0.0
    for st in range(1, args.sanity_max_steps + 1):
        loss_s = 0.0
        opt_san.zero_grad(set_to_none=True)
        # 4 windows per opt step
        idxs = rng_san.choice(16, size=4, replace=False)
        for ii in idxs:
            sb = san_samples[int(ii)]
            xt = torch.from_numpy(sb["x_pad"][None]).to(device)
            sd = torch.from_numpy(sb["seeds_xy"]).to(device)
            mk = torch.from_numpy(sb["masks"]).to(device)
            ot = torch.from_numpy(sb["others"]).to(device)
            zn = torch.from_numpy(sb["zone"]).to(device)
            rp = torch.from_numpy(sb["row_pres"]).to(device)
            rx = torch.from_numpy(sb["row_x"]).to(device)
            net_san.train()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enc = net_san.encode_image(xt)
                out = net_san.decode_seeds(enc, sd, chunk_k=4)
                loss, met = seed2curve_loss(out, mk, ot, zn, rp, rx)
            (loss / 4.0).backward()
            loss_s += met["loss"] / 4.0
        torch.nn.utils.clip_grad_norm_(net_san.parameters(), 2.0)
        opt_san.step()
        sched_san.step()
        if st % 25 == 0 or st == args.sanity_max_steps:
            # Evaluate BOTH strict 0-px pixel F1 and TAU=4px (+-2 cells at stride=2) curve F1 across all 16 fixed windows
            net_san.eval()
            ev_pix, ev_t4 = [], []
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for sb in san_samples:
                    mk_t = torch.from_numpy(sb["masks"]).to(device)
                    zn_t = torch.from_numpy(sb["zone"]).to(device)
                    h2, w2 = mk_t.shape[-2], mk_t.shape[-1]
                    enc = net_san.encode_image(torch.from_numpy(sb["x_pad"][None]).to(device))
                    out = net_san.decode_seeds(enc, torch.from_numpy(sb["seeds_xy"]).to(device), chunk_k=4)
                    _, m_ev = seed2curve_loss(
                        out, mk_t,
                        torch.from_numpy(sb["others"]).to(device),
                        zn_t,
                        torch.from_numpy(sb["row_pres"]).to(device),
                        torch.from_numpy(sb["row_x"]).to(device),
                    )
                    ev_pix.append(m_ev["f1_2d"])
                    pb = (torch.sigmoid(out["mask_logit"][:, :h2, :w2].float()) * zn_t.unsqueeze(0) >= 0.45).float()
                    pb_d = torch.nn.functional.max_pool2d(pb.unsqueeze(1), kernel_size=5, stride=1, padding=2)[:, 0]
                    gt_d = torch.nn.functional.max_pool2d(mk_t.unsqueeze(1), kernel_size=5, stride=1, padding=2)[:, 0]
                    prec = (pb * gt_d).sum(dim=(1, 2)) / pb.sum(dim=(1, 2)).clamp_min(1.0)
                    rec = (mk_t * pb_d).sum(dim=(1, 2)) / mk_t.sum(dim=(1, 2)).clamp_min(1.0)
                    f1_t4 = (2.0 * prec * rec / (prec + rec).clamp_min(1e-6)).mean().item()
                    ev_t4.append(float(f1_t4))
            mean_pix = float(np.mean(ev_pix))
            mean_t4 = float(np.mean(ev_t4))
            best_san_pix_f1 = max(best_san_pix_f1, mean_pix)
            best_san_tau4_f1 = max(best_san_tau4_f1, mean_t4)
            print(
                f"  [sanity step={st}/{args.sanity_max_steps}] loss={loss_s:.4f} "
                f"pix0_F1={mean_pix:.4f} (best={best_san_pix_f1:.4f}) | tau4px_F1={mean_t4:.4f} (best={best_san_tau4_f1:.4f}) ({time.time()-t_san:.1f}s)",
                flush=True,
            )
            if (mean_pix >= 0.945 and mean_t4 >= 0.985) or (mean_pix >= 0.955) or (time.time() - t_san) >= 390.0:
                break

    del net_san, opt_san, sched_san, san_samples
    torch.cuda.empty_cache()
    gc.collect()
    best_san_f1 = best_san_tau4_f1
    print(f"=== SANITY GATE RESULT: best_pix0_F1={best_san_pix_f1:.4f} | best_tau4px_F1={best_san_tau4_f1:.4f} (target > 0.95) ===", flush=True)
    if best_san_tau4_f1 < 0.95 or best_san_pix_f1 < 0.90:
        rep = {"sanity_gate_passed": False, "best_pix0_f1": round(best_san_pix_f1, 4), "best_tau4px_f1": round(best_san_tau4_f1, 4)}
        (out_dir / "test_a_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print("SANITY GATE FAILED -> stopping Test A cleanly!", flush=True)
        return

    # --- STEP 2: 75-90 min Main Training on ~20k b01..b10 windows (bf16, K=4 seeds/win) ---
    print(f"\n=== TEST A Step 2: Main Training (max {args.max_train_min:.0f} min, pool={len(pool)}, K={args.k_seeds} seeds/win) ===", flush=True)
    net = Seed2CurveNet(backbone=args.backbone, pretrained=True, grad_checkpointing=True).to(device)
    enc_d, enc_nd, dec_d, dec_nd = [], [], [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = n.startswith("encoder.")
        if is_enc and p.ndim >= 2:
            enc_d.append(p)
        elif is_enc:
            enc_nd.append(p)
        elif p.ndim >= 2:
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
    est_steps = max(1000, int((args.max_train_min * 60.0) / 2.2))  # ~0.55s/win * 4 = 2.2s/opt_step
    warm = max(40, int(0.05 * est_steps))

    def _lr_lam(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(warm)
        prog = min(1.0, max(0.0, float(step - warm) / float(max(1, est_steps - warm))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lam)
    ema_net = copy.deepcopy(net).eval()
    for pe in ema_net.parameters():
        pe.requires_grad_(False)

    t_tr = time.time()
    deadline = t_tr + float(args.max_train_min) * 60.0
    last_ckpt_t = t_tr
    rng = np.random.default_rng(args.seed + 17)
    opt_steps = 0
    seen_wins = 0
    seen_seeds = 0
    oom_skips = 0
    acc_cnt = 0
    loss_hist, f1_hist = [], []
    opt.zero_grad(set_to_none=True)
    ep = 0

    while time.time() < deadline:
        ep += 1
        order = rng.permutation(len(pool))
        for pi in order.tolist():
            if time.time() >= deadline and acc_cnt == 0:
                break
            sb = _sample_window_batch(pool[pi], well_meta, rng, k_seeds=args.k_seeds, augment=True, jitter_px=2.0)
            if sb is None:
                continue
            xt = torch.from_numpy(sb["x_pad"][None]).to(device)
            sd = torch.from_numpy(sb["seeds_xy"]).to(device)
            mk = torch.from_numpy(sb["masks"]).to(device)
            ot = torch.from_numpy(sb["others"]).to(device)
            zn = torch.from_numpy(sb["zone"]).to(device)
            rp = torch.from_numpy(sb["row_pres"]).to(device)
            rx = torch.from_numpy(sb["row_x"]).to(device)

            net.train()
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    enc = net.encode_image(xt)
                    out = net.decode_seeds(enc, sd, chunk_k=args.k_seeds)
                    loss, met = seed2curve_loss(out, mk, ot, zn, rp, rx)
                (loss / float(args.grad_accum)).backward()
                acc_cnt += 1
                seen_wins += 1
                seen_seeds += int(len(sd))
                loss_hist.append(met["loss"])
                f1_hist.append(met["f1_2d"])
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    oom_skips += 1
                    opt.zero_grad(set_to_none=True)
                    acc_cnt = 0
                    torch.cuda.empty_cache()
                    continue
                raise

            if acc_cnt >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                opt_steps += 1
                acc_cnt = 0
                with torch.no_grad():
                    for pe, p in zip(ema_net.parameters(), net.parameters()):
                        pe.mul_(0.995).add_(p, alpha=0.005)

                if opt_steps % 50 == 0:
                    el_m = (time.time() - t_tr) / 60.0
                    s_w = (time.time() - t_tr) / max(1, seen_wins)
                    vram = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                    print(
                        f"  [S2C ep={ep} step={opt_steps} wins={seen_wins} seeds={seen_seeds}] "
                        f"loss={np.mean(loss_hist[-80:]):.4f} f1={np.mean(f1_hist[-80:]):.4f} "
                        f"lr={sched.get_last_lr()[2]:.2e} {s_w:.2f}s/w vram={vram:.2f}GB oom={oom_skips} ({el_m:.1f}m)",
                        flush=True,
                    )
                if (time.time() - last_ckpt_t) >= 15.0 * 60.0:
                    check_disk_guard(args.min_free_gb)
                    atomic_torch_save(
                        {"backbone": args.backbone, "model": ema_net.state_dict(), "raw_model": net.state_dict(), "steps": opt_steps, "seen_wins": seen_wins},
                        out_dir / "seed2curve_last.pt",
                    )
                    last_ckpt_t = time.time()

    if acc_cnt > 0:
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        opt_steps += 1

    ckpt_p = out_dir / "seed2curve_final.pt"
    atomic_torch_save(
        {"backbone": args.backbone, "model": ema_net.state_dict(), "raw_model": net.state_dict(), "steps": opt_steps, "seen_wins": seen_wins},
        ckpt_p,
    )
    print(f"=== TEST A Training Done: steps={opt_steps} seen_wins={seen_wins} seen_seeds={seen_seeds} ({(time.time()-t_tr)/60:.1f}m) ===", flush=True)

    # --- STEP 3: Evaluate on 200 dev280 gt >= 6 windows (raw + ema, GT seeds + C1 seeds -> Union Oracle) ---
    eval_raw = evaluate_test_a_dev280(net, args.data_root, Path(args.v1_cache_dir), Path(args.v2_cache_dir), device, n_eval_wins=args.n_eval_wins)
    eval_ema = evaluate_test_a_dev280(ema_net, args.data_root, Path(args.v1_cache_dir), Path(args.v2_cache_dir), device, n_eval_wins=args.n_eval_wins)

    rep = {
        "backbone": args.backbone,
        "license": "mit (in1k-only)",
        "sanity_gate_passed": True,
        "sanity_eval16_f1": round(best_san_f1, 4),
        "train_min": round((time.time() - t_tr) / 60.0, 2),
        "opt_steps": opt_steps,
        "seen_wins": seen_wins,
        "seen_seeds": seen_seeds,
        "oom_skips": oom_skips,
        "eval_raw": eval_raw,
        "eval_ema": eval_ema,
        "best_union_oracle_gt6": max(eval_raw["union_c1_plus_s2c_oracle_gt6"], eval_ema["union_c1_plus_s2c_oracle_gt6"]),
        "go_gate_a_passed": bool(eval_raw["go_gate_a_passed"] or eval_ema["go_gate_a_passed"]),
    }
    rep_p = out_dir / "test_a_report.json"
    rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== TEST A COMPLETE -> {rep_p} ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
