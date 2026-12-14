"""Test 0: Fast Mode-Stratified `v2` Audit on `b12-dev280` (`RGBA`, `RGB`, `P`, `1`).

Strictly uses ONLY `b12-dev280` (NEVER touches `holdout135`).
Evaluates one or more `v2` checkpoints side-by-side on 18 wells x 2 windows = 36 windows
per TIFF mode (`144` windows total) under exact `fp16` V-flip TTA tiled inference:
  - `c10_mean`: mean `center_10` prob on GT curve points inside `zone`
  - `rec@0.45`, `rec@0.60`: fraction of GT curve points with `c10 >= 0.45 / 0.60`
  - `hn_fp@0.45`: % of hard-negative dark/colored non-curve ink pixels (>5px from GT) with `c10 >= 0.45`
  - `iz_iou`: `in_zone_prob >= 0.5` IoU against GT plot zone mask
  - `tan_p50`: median downward tangent error (deg) on isolated GT points
  - Optional `--reeb-pq`: per-window `Curve-PQ` via `extract_scored_curves_reeb` + unmodified `src/curve_pq.score_well`
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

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
    CORE_H,
    CORE_W,
    CROP_H,
    CROP_W,
    OVERLAP,
    RAMP_PX,
    SEED,
    build_convnext_v2_unet,
    extract_scored_curves_reeb,
    format_curves_at_conf,
    make_tile_blend_weights,
    split_b12_cohorts,
    split_parts,
)
from scripts.train_phase5_query_inst import _read_rgb_crop
from src.curve_pq import score_well
from src.v2_extra_infer import fuse_v2_dual_tangents_vtta
from src.window_query_segmenter import WINDOW_H as WINDOW_HEIGHT, _normalize_metric_curves


def select_dev280_stratified_windows(
    data_root: str,
    wells_per_mode: int = 18,
    windows_per_well: int = 2,
    seed: int = 20261214,
) -> list[dict]:
    """Deterministically select `wells_per_mode` wells per mode (`RGBA`, `RGB`, `P`, `1`) from `b12-dev280`."""
    b12_csv = Path(data_root) / "train_curves_b12.csv"
    b12_img = Path(data_root) / "train_images_b12"
    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    _, _, dev280, _ = split_b12_cohorts(sol_full, seed=SEED)

    by_mode: dict[str, list[dict]] = {"RGBA": [], "RGB": [], "P": [], "1": []}
    for r in dev280.itertuples(index=False):
        wid = str(r.id)
        img_p = b12_img / f"{wid}.tif"
        if not img_p.is_file():
            continue
        with Image.open(img_p) as im:
            m = str(im.mode)
            w, h = im.size
        if m not in by_mode:
            continue
        by_mode[m].append(
            {
                "wid": wid,
                "mode": m,
                "path": str(img_p),
                "w": int(w),
                "h": int(h),
                "curves_str": r.curves,
                "zone_str": getattr(r, "zone", ""),
            }
        )

    rng = np.random.default_rng(seed)
    items: list[dict] = []
    for m in ("RGBA", "RGB", "P", "1"):
        pool = sorted(by_mode[m], key=lambda d: d["wid"])
        order = rng.permutation(len(pool))
        picked = [pool[int(i)] for i in order[: min(wells_per_mode, len(pool))]]
        for info in picked:
            curves = json.loads(info["curves_str"])
            z_raw = info["zone_str"]
            z_arr = np.asarray(json.loads(z_raw), dtype=np.float64) if (isinstance(z_raw, str) and z_raw.strip()) else np.array([[0.0, 0.0, float(info["w"]), float(info["h"])]])
            if z_arr.ndim != 2 or len(z_arr) == 0:
                z_arr = np.array([[0.0, 0.0, float(info["w"]), float(info["h"])]], dtype=np.float64)
            # Find windows that actually contain GT points inside zone
            ys_gt = []
            for c in curves:
                for pt in c:
                    if pt is not None:
                        ys_gt.append(float(pt[1]))
            if not ys_gt:
                continue
            y_lo = max(0, int(min(ys_gt)) // WINDOW_HEIGHT * WINDOW_HEIGHT)
            y_hi = min(info["h"] - WINDOW_HEIGHT, int(max(ys_gt)) // WINDOW_HEIGHT * WINDOW_HEIGHT)
            cand_starts = list(range(y_lo, max(y_lo + 1, y_hi + 1), WINDOW_HEIGHT))
            cand_starts = [y0 for y0 in cand_starts if y0 + WINDOW_HEIGHT <= info["h"]]
            if not cand_starts:
                cand_starts = [0]
            sel_idx = rng.choice(len(cand_starts), size=min(windows_per_well, len(cand_starts)), replace=False)
            for si in sorted(sel_idx.tolist()):
                y0 = int(cand_starts[si])
                y1 = min(info["h"], y0 + WINDOW_HEIGHT)
                items.append(
                    {
                        "wid": info["wid"],
                        "mode": m,
                        "path": info["path"],
                        "w": info["w"],
                        "h": info["h"],
                        "y0": y0,
                        "y1": y1,
                        "curves": curves,
                        "z_arr": z_arr,
                    }
                )
    return items


def predict_window_v2_tta(
    v2_net,
    rgb: np.ndarray,
    full_w: int,
    device: str,
    tile_batch: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact `fp16` V-flip TTA tiled `v2` inference on a `(H, W, 3)` window.

    Returns `(c10_f32, in_zone_f32, mult2_f32, tan_4hw_f32)`.
    """
    import torch

    H, W, _ = rgb.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, full_w))).astype(np.uint8)
    ys = list(range(0, H, CORE_H))
    xs = list(range(0, W, CORE_W))
    tiles = [(yi, y, xi, x) for yi, y in enumerate(ys) for xi, x in enumerate(xs)]

    prob_acc = np.zeros((3, H, W), dtype=np.float32)  # c10, in_zone, mult2
    vec_acc = np.zeros((4, H, W), dtype=np.float32)
    w_acc = np.zeros((H, W), dtype=np.float32)

    with torch.inference_mode():
        for b0 in range(0, len(tiles), tile_batch):
            sel = tiles[b0:b0 + tile_batch]
            bs = len(sel)
            batch_np = np.full((2 * bs, CROP_H, CROP_W, 4), 255, dtype=np.uint8)
            meta = []
            for j, (yi, y, xi, x) in enumerate(sel):
                y0 = max(0, y - OVERLAP)
                x0 = max(0, x - OVERLAP)
                y1 = min(H, y + CORE_H + OVERLAP)
                x1 = min(W, x + CORE_W + OVERLAP)
                crop = rgb[y0:y1, x0:x1]
                hh, ww = crop.shape[:2]
                gx_sl = gx_lut[x0:x0 + ww][None, :]
                batch_np[j, :hh, :ww, :3] = crop
                batch_np[j, :, :ww, 3] = gx_sl
                batch_np[bs + j, :hh, :ww, :3] = crop[::-1]
                batch_np[bs + j, :, :ww, 3] = gx_sl
                meta.append((yi, xi, y0, x0, hh, ww))

            t = torch.from_numpy(batch_np).to(device).permute(0, 3, 1, 2).float() * (1.0 / 255.0)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                out = v2_net(t)
            out_np = out.float().cpu().numpy()

            for j, (yi, xi, y0, x0, hh, ww) in enumerate(meta):
                w = make_tile_blend_weights(
                    hh, ww,
                    top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)),
                    left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                    ramp_px=RAMP_PX,
                ).astype(np.float32)
                l_c10 = 0.5 * (out_np[j, 0, :hh, :ww] + out_np[bs + j, 0, :hh, :ww][::-1, :])
                l_m2 = 0.5 * (out_np[j, 3, :hh, :ww] + out_np[bs + j, 3, :hh, :ww][::-1, :])
                l_iz = 0.5 * (out_np[j, 4, :hh, :ww] + out_np[bs + j, 4, :hh, :ww][::-1, :])
                vec_j = fuse_v2_dual_tangents_vtta(
                    out_np[j, 6:10, :hh, :ww],
                    out_np[bs + j, 6:10, :hh, :ww],
                )
                prob_acc[0, y0:y0 + hh, x0:x0 + ww] += w * l_c10
                prob_acc[1, y0:y0 + hh, x0:x0 + ww] += w * l_iz
                prob_acc[2, y0:y0 + hh, x0:x0 + ww] += w * l_m2
                vec_acc[:, y0:y0 + hh, x0:x0 + ww] += w[None, :, :] * vec_j
                w_acc[y0:y0 + hh, x0:x0 + ww] += w

    inv_w = 1.0 / np.maximum(w_acc, 1e-6)
    logits = np.clip(prob_acc * inv_w[None, :, :], -20.0, 20.0)
    probs = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    vecs = (vec_acc * inv_w[None, :, :]).astype(np.float32)
    return probs[0], probs[1], probs[2], vecs


def _build_window_gt_masks(rgb: np.ndarray, curves: list, z_arr: np.ndarray, y0: int, y1: int):
    H, W = rgb.shape[:2]
    zone_m = np.zeros((H, W), dtype=np.uint8)
    for zx0, zy0, zx1, zy1 in z_arr:
        ix0, iy0 = max(0, int(np.floor(zx0))), max(0, int(np.floor(zy0 - y0)))
        ix1, iy1 = min(W, int(np.ceil(zx1))), min(H, int(np.ceil(zy1 - y0)))
        if ix1 > ix0 and iy1 > iy0:
            zone_m[iy0:iy1, ix0:ix1] = 1

    raw_1px = np.zeros((H, W), dtype=np.uint8)
    gt_pts_xy = []
    gt_tans = []
    win_curves_local = []

    for c in curves:
        parts = split_parts(c)
        loc_c = []
        for arr in parts:
            if arr[:, 1].max() < y0 - 8 or arr[:, 1].min() > y1 + 8:
                continue
            diffs = arr[1:] - arr[:-1]
            sl = np.hypot(diffs[:, 0], diffs[:, 1])
            for si in range(len(sl)):
                ya, yb = float(arr[si, 1]), float(arr[si + 1, 1])
                if max(ya, yb) < y0 or min(ya, yb) > y1:
                    continue
                xa, xb = float(arr[si, 0]), float(arr[si + 1, 0])
                pa = (int(round(xa)), int(round(ya - y0)))
                pb = (int(round(xb)), int(round(yb - y0)))
                cv2.line(raw_1px, pa, pb, 1, thickness=1, lineType=cv2.LINE_8)
                L = float(sl[si])
                if L >= 1e-3:
                    dx, dy = xb - xa, yb - ya
                    if dy < 0:
                        dx, dy = -dx, -dy
                    uy = dy / L
                    n_s = max(2, int(math.ceil(L / 4.0)) + 1)
                    xs_s = np.linspace(xa, xb, n_s)
                    ys_s = np.linspace(ya - y0, yb - y0, n_s)
                    m_in = (xs_s >= 0) & (xs_s < W) & (ys_s >= 0) & (ys_s < H)
                    if m_in.any():
                        px_i = np.clip(np.rint(xs_s[m_in]).astype(np.int32), 0, W - 1)
                        py_i = np.clip(np.rint(ys_s[m_in]).astype(np.int32), 0, H - 1)
                        in_z = zone_m[py_i, px_i] > 0
                        if in_z.any():
                            gt_pts_xy.append(np.column_stack([px_i[in_z], py_i[in_z]]))
                            if uy >= 0.15:
                                gt_tans.append(
                                    np.column_stack([
                                        px_i[in_z], py_i[in_z],
                                        np.full(int(in_z.sum()), dx / L),
                                        np.full(int(in_z.sum()), uy),
                                    ])
                                )
            # Clip local curve for optional Reeb Curve-PQ
            sub = arr[(arr[:, 1] >= y0 - 10) & (arr[:, 1] <= y1 + 10)]
            if len(sub) >= 2:
                loc_arr = sub.copy()
                loc_arr[:, 1] -= float(y0)
                if loc_c:
                    loc_c.append(None)
                loc_c.extend(loc_arr.tolist())
        if loc_c:
            win_curves_local.append(loc_c)

    if raw_1px.any():
        dc = cv2.distanceTransform(1 - raw_1px, cv2.DIST_L2, 5)
    else:
        dc = np.full((H, W), 1e4, dtype=np.float32)

    min_rgb = rgb.min(axis=2)
    sat_rgb = rgb.max(axis=2) - min_rgb
    hard_neg_ink = ((min_rgb < 215) | (sat_rgb > 25)) & (zone_m > 0) & (dc > 5.0)
    pts_arr = np.vstack(gt_pts_xy) if gt_pts_xy else np.zeros((0, 2), dtype=np.int32)
    tan_arr = np.vstack(gt_tans) if gt_tans else np.zeros((0, 4), dtype=np.float64)
    z_local = z_arr.copy()
    z_local[:, 1] = np.clip(z_local[:, 1] - y0, 0.0, float(H))
    z_local[:, 3] = np.clip(z_local[:, 3] - y0, 0.0, float(H))
    z_local = z_local[z_local[:, 3] > z_local[:, 1] + 1.0]
    if len(z_local) == 0:
        z_local = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    return zone_m, hard_neg_ink, pts_arr, tan_arr, win_curves_local, z_local.tolist()


def evaluate_checkpoint(
    name: str,
    weights_path: str,
    windows: list[dict],
    device: str,
    tile_batch: int = 8,
    run_reeb_pq: bool = False,
) -> dict:
    import torch

    ck = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = ck["model"] if (isinstance(ck, dict) and "model" in ck) else ck
    net = build_convnext_v2_unet(pretrained=False).to(device).eval()
    net.load_state_dict(sd, strict=True)
    del ck, sd

    t0 = time.time()
    stats = {
        m: {
            "c10_vals": [],
            "hn_total": 0,
            "hn_fp": 0,
            "iz_inter": 0,
            "iz_union": 0,
            "tan_errs": [],
            "reeb_pqs": [],
        }
        for m in ("RGBA", "RGB", "P", "1")
    }

    for item in windows:
        m = item["mode"]
        rgb = _read_rgb_crop(item["path"], item["y0"], item["y1"], item["w"])
        zone_m, hn_m, pts_xy, tan_gt, gt_local, z_local = _build_window_gt_masks(
            rgb, item["curves"], item["z_arr"], item["y0"], item["y1"]
        )
        c10, iz, _m2, vecs = predict_window_v2_tta(net, rgb, item["w"], device, tile_batch=tile_batch)

        st = stats[m]
        if len(pts_xy) > 0:
            vals = c10[pts_xy[:, 1], pts_xy[:, 0]]
            st["c10_vals"].append(vals)
        hn_cnt = int(hn_m.sum())
        if hn_cnt > 0:
            st["hn_total"] += hn_cnt
            st["hn_fp"] += int((c10[hn_m] >= 0.45).sum())

        iz_pred = iz >= 0.50
        iz_gt = zone_m > 0
        st["iz_inter"] += int((iz_pred & iz_gt).sum())
        st["iz_union"] += int((iz_pred | iz_gt).sum())

        if len(tan_gt) > 0:
            tx = tan_gt[:, 0].astype(np.int32)
            ty = tan_gt[:, 1].astype(np.int32)
            ulx, uly = vecs[0, ty, tx], vecs[1, ty, tx]
            urx, ury = vecs[2, ty, tx], vecs[3, ty, tx]
            ax = 0.5 * (ulx / np.maximum(np.hypot(ulx, uly), 1e-6) + urx / np.maximum(np.hypot(urx, ury), 1e-6))
            ay = 0.5 * (uly / np.maximum(np.hypot(ulx, uly), 1e-6) + ury / np.maximum(np.hypot(urx, ury), 1e-6))
            an = np.maximum(np.hypot(ax, ay), 1e-6)
            dot = np.clip((ax / an) * tan_gt[:, 2] + (ay / an) * tan_gt[:, 3], -1.0, 1.0)
            st["tan_errs"].append(np.degrees(np.arccos(dot)).astype(np.float32))

        if run_reeb_pq:
            p_u8 = np.clip(np.rint(c10 * 255.0), 0.0, 255.0).astype(np.uint8)
            scored = extract_scored_curves_reeb(p_u8, rgb, pixel_thresh=0.55, lo_thresh=0.35)
            pred_c = format_curves_at_conf(scored, 0.68)
            det = score_well(_normalize_metric_curves(gt_local), _normalize_metric_curves(pred_c), np.asarray(z_local, dtype=np.float64), details=True)
            if det is not None:
                st["reeb_pqs"].append(float(det[0]))

    del net
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    summary: dict[str, dict] = {"name": name, "weights": weights_path, "elapsed_s": round(time.time() - t0, 1), "modes": {}}
    for m in ("RGBA", "RGB", "P", "1"):
        st = stats[m]
        arr = np.concatenate(st["c10_vals"]) if st["c10_vals"] else np.zeros(0, dtype=np.float32)
        t_arr = np.concatenate(st["tan_errs"]) if st["tan_errs"] else np.zeros(0, dtype=np.float32)
        summary["modes"][m] = {
            "n_pts": int(len(arr)),
            "c10_mean": round(float(arr.mean()), 4) if len(arr) else 0.0,
            "rec_045": round(float((arr >= 0.45).mean() * 100.0), 2) if len(arr) else 0.0,
            "rec_060": round(float((arr >= 0.60).mean() * 100.0), 2) if len(arr) else 0.0,
            "hn_fp_045_pct": round(100.0 * st["hn_fp"] / max(1, st["hn_total"]), 3),
            "iz_iou": round(st["iz_inter"] / max(1, st["iz_union"]), 4),
            "tan_p50_deg": round(float(np.median(t_arr)), 2) if len(t_arr) else 0.0,
            "reeb_pq": round(float(np.mean(st["reeb_pqs"])), 4) if st["reeb_pqs"] else None,
        }
    return summary


def main():
    ap = argparse.ArgumentParser(description="Test 0: Mode-stratified v2 audit on b12-dev280")
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--weights", nargs="+", required=True, help="List of name=path or path entries")
    ap.add_argument("--wells-per-mode", type=int, default=18)
    ap.add_argument("--windows-per-well", type=int, default=2)
    ap.add_argument("--tile-batch", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reeb-pq", action="store_true")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    windows = select_dev280_stratified_windows(
        args.data_root,
        wells_per_mode=args.wells_per_mode,
        windows_per_well=args.windows_per_well,
        seed=args.seed,
    )
    mc = {}
    for w in windows:
        mc[w["mode"]] = mc.get(w["mode"], 0) + 1
    print(f"Selected {len(windows)} b12-dev280 windows: {mc} (holdout135 untouched)", flush=True)

    results = []
    for entry in args.weights:
        if "=" in entry:
            nm, wp = entry.split("=", 1)
        else:
            wp = entry
            nm = Path(wp).stem
        res = evaluate_checkpoint(nm, wp, windows, args.device, tile_batch=args.tile_batch, run_reeb_pq=args.reeb_pq)
        results.append(res)
        print(f"\n=== {res['name']} ({res['elapsed_s']}s) ===", flush=True)
        hdr = f"{'Mode':6s} {'c10_mean':>9s} {'rec@0.45':>9s} {'rec@0.60':>9s} {'hnFP@45%':>9s} {'iz_IoU':>8s} {'tan_p50':>8s}"
        if args.reeb_pq:
            hdr += f" {'Reeb_PQ':>9s}"
        print(hdr, flush=True)
        for m in ("RGBA", "RGB", "P", "1"):
            d = res["modes"][m]
            row = f"{m:6s} {d['c10_mean']:9.4f} {d['rec_045']:8.2f}% {d['rec_060']:8.2f}% {d['hn_fp_045_pct']:8.3f}% {d['iz_iou']:8.4f} {d['tan_p50_deg']:7.2f}d"
            if args.reeb_pq:
                row += f" {d['reeb_pq']:9.4f}" if d["reeb_pq"] is not None else f" {'N/A':>9s}"
            print(row, flush=True)

    if len(results) >= 2:
        base = results[0]
        for cand in results[1:]:
            print(f"\n=== DELTA: {cand['name']} vs {base['name']} ===", flush=True)
            for m in ("RGBA", "RGB", "P", "1"):
                a, b = base["modes"][m], cand["modes"][m]
                line = (
                    f"  {m:5s}: c10={b['c10_mean']-a['c10_mean']:+.4f} "
                    f"rec@45={b['rec_045']-a['rec_045']:+.2f}% "
                    f"rec@60={b['rec_060']-a['rec_060']:+.2f}% "
                    f"hnFP={b['hn_fp_045_pct']-a['hn_fp_045_pct']:+.3f}% "
                    f"izIoU={b['iz_iou']-a['iz_iou']:+.4f} "
                    f"tan={b['tan_p50_deg']-a['tan_p50_deg']:+.2f}d"
                )
                if args.reeb_pq and a["reeb_pq"] is not None and b["reeb_pq"] is not None:
                    line += f" ReebPQ={b['reeb_pq']-a['reeb_pq']:+.4f}"
                print(line, flush=True)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
