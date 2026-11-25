"""oracle.py - Diagnostic GT-Mask Oracle & Error Decomposition on validation data (e.g. b12).

Follows `SOLAR_KNOWHOW.md`:
  - Uses tag `[b12-oracle]` (no trained model; extraction upper bound only).
  - Runs unmodified official `metric.py` (if present, else `src.curve_pq` with native Rust kernel).
  - Computes 10,000x well-level bootstrap (`SE`, `95% CI`) and paired bootstrap (`delta`, `P`)
    comparing `curves_from_mask_v2` against baseline `curves_from_mask`.

Usage:
  python oracle.py --csv data/train_curves_b12.csv [--masks-dir data/train_masks_b12] [--images-dir data/train_images_b12] [--limit 60]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src import curve_pq as local_metric
from src.baseline_post import (
    MAX_CURVES,
    curves_from_mask,
    infer_canvas_shape,
    rasterize_curves,
    split_curve_parts,
)
from src.bootstrap import bootstrap_mean, paired_bootstrap
from src.tracker import curves_from_mask_v2

Image.MAX_IMAGE_PIXELS = None


def load_metric_module(metric_path: str | None = None):
    candidates = [metric_path] if metric_path else ["metric.py", "data/metric.py"]
    for c in candidates:
        if c and os.path.isfile(c):
            spec = importlib.util.spec_from_file_location("official_metric", c)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, os.path.abspath(c)
    return local_metric, "src/curve_pq.py"


def _arc_len(part: np.ndarray) -> float:
    if len(part) < 2:
        return 0.0
    return float(np.hypot(np.diff(part[:, 0]), np.diff(part[:, 1])).sum())


def break_at_null_gaps(curves: list) -> list:
    """Turn every `null`-separated segment into an independent curve, sorted by length before MAX_CURVES.

    Sorting by arc length prevents short (<50 px) dashes from filling the 300-curve submission cap
    and artificially truncating real curves on dense dashed wells.
    """
    scored = []
    for c in curves:
        for part in split_curve_parts(c):
            scored.append((_arc_len(part), np.rint(part).astype(int).tolist()))
    scored.sort(key=lambda t: -t[0])
    return [poly for _, poly in scored[:MAX_CURVES]]


def jumps_as_null_gaps(curves: list, jump_dx: float = 150.0, jump_dy: float = 30.0) -> tuple[list, int, int]:
    """Replace horizontal wrap-around steps (`|dx| >= jump_dx, |dy| <= jump_dy`) with `None` inside the same curve.

    Does NOT increase curve count (zero MAX_CURVES truncation), isolating the exact recall penalty
    of emitting `null` instead of a straight horizontal jump bridge across a track.
    """
    out = []
    n_jumps_no_null = 0
    n_jumps_with_null = 0
    for c in curves:
        parts = split_curve_parts(c)
        for k in range(len(parts) - 1):
            p0, p1 = parts[k][-1], parts[k + 1][0]
            if abs(p1[0] - p0[0]) >= jump_dx and abs(p1[1] - p0[1]) <= jump_dy:
                n_jumps_with_null += 1

        new_parts = []
        for part in parts:
            s = 0
            for i in range(len(part) - 1):
                dx = abs(part[i + 1, 0] - part[i, 0])
                dy = abs(part[i + 1, 1] - part[i, 1])
                if dx >= jump_dx and dy <= jump_dy:
                    n_jumps_no_null += 1
                    chunk = part[s:i + 1]
                    if len(chunk) >= 2:
                        new_parts.append(chunk)
                    s = i + 1
            rem = part[s:]
            if len(rem) >= 2:
                new_parts.append(rem)

        poly = []
        for idx, np_part in enumerate(new_parts):
            if idx > 0:
                poly.append(None)
            poly.extend(np.rint(np_part).astype(int).tolist())
        if len([pt for pt in poly if pt is not None]) >= 2:
            out.append(poly)
    return out[:MAX_CURVES], n_jumps_no_null, n_jumps_with_null


def break_at_jumping_lines(curves: list, jump_dx: float = 150.0, jump_dy: float = 30.0) -> list:
    """Split curves into separate curves at wrap-around steps while preserving existing `null` gaps within sub-curves."""
    scored = []
    for c in curves:
        parts = split_curve_parts(c)
        cur_sub = []
        cur_len = 0.0
        for part in parts:
            s = 0
            for i in range(len(part) - 1):
                dx = abs(part[i + 1, 0] - part[i, 0])
                dy = abs(part[i + 1, 1] - part[i, 1])
                if dx >= jump_dx and dy <= jump_dy:
                    chunk = part[s:i + 1]
                    if len(chunk) >= 2:
                        if cur_sub:
                            cur_sub.append(None)
                        cur_sub.extend(np.rint(chunk).astype(int).tolist())
                        cur_len += _arc_len(chunk)
                    if len([pt for pt in cur_sub if pt is not None]) >= 2:
                        scored.append((cur_len, cur_sub))
                    cur_sub, cur_len = [], 0.0
                    s = i + 1
            rem = part[s:]
            if len(rem) >= 2:
                if cur_sub:
                    cur_sub.append(None)
                cur_sub.extend(np.rint(rem).astype(int).tolist())
                cur_len += _arc_len(rem)
        if len([pt for pt in cur_sub if pt is not None]) >= 2:
            scored.append((cur_len, cur_sub))
    scored.sort(key=lambda t: -t[0])
    return [poly for _, poly in scored[:MAX_CURVES]]


def isolated_baseline_cropped(curve: list, H: int, W: int, line_width: int, pad: int = 16) -> list:
    """Fast bbox-cropped exact equivalent of `curves_from_mask` on a single isolated GT curve."""
    parts = split_curve_parts(curve)
    if not parts:
        return []
    all_pts = np.concatenate(parts, axis=0)
    x0 = max(0, int(np.floor(all_pts[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(all_pts[:, 1].min())) - pad)
    x1 = min(W, int(np.ceil(all_pts[:, 0].max())) + pad + 1)
    y1 = min(H, int(np.ceil(all_pts[:, 1].max())) + pad + 1)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return []
    ch, cw = y1 - y0, x1 - x0
    m = np.zeros((ch, cw), dtype=np.uint8)
    for p in parts:
        shifted = np.rint(p - np.array([x0, y0])).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(m, [shifted], False, 1, thickness=line_width, lineType=cv2.LINE_8)
    white = np.full((ch, cw, 3), 255, dtype=np.uint8)
    sub_polys = curves_from_mask(m > 0, white)
    out = []
    for poly in sub_polys:
        out.append([None if pt is None else [int(pt[0] + x0), int(pt[1] + y0)] for pt in poly])
    return out


def count_short_parts_under_50px(curves: list) -> tuple[int, int]:
    """Count total continuous parts and how many have arc length < 50 px."""
    total, short = 0, 0
    for c in curves:
        for part in split_curve_parts(c):
            total += 1
            if _arc_len(part) < 50.0:
                short += 1
    return total, short


def run_oracle(
    df: pd.DataFrame,
    source_file: str,
    eval_tag: str = "[b12-oracle]",
    widths: tuple[int, ...] = (1, 5),
    masks_dir: str | None = None,
    images_dir: str | None = None,
    metric_path: str | None = None,
) -> pd.DataFrame:
    metric_mod, metric_src = load_metric_module(metric_path)
    sol = df.copy().reset_index(drop=True)
    sol["id"] = sol["id"].astype(str)
    sol["Usage"] = "Public"

    preds: dict[str, list[str]] = {
        "0_gt_identity": [],
        "1_break_null_gaps_sorted": [],
        "2a_jumps_replaced_by_null": [],
        "2b_jumps_split_sorted": [],
    }
    for w in widths:
        preds[f"3_isolated_curves_baseline_w{w}"] = []
        preds[f"4_combined_mask_baseline_w{w}"] = []
        preds[f"5_combined_mask_tracker_v2_gray_w{w}"] = []
        preds[f"6_combined_mask_tracker_v2_rgb_w{w}"] = []
    if masks_dir and os.path.isdir(masks_dir):
        preds["7_official_png_baseline_rgb"] = []
        preds["8_official_png_tracker_v2_gray"] = []
        preds["9_official_png_tracker_v2_rgb"] = []

    total_curves = 0
    total_parts, short_parts = 0, 0
    wells_with_null = 0
    jumps_joined, jumps_null = 0, 0

    t0 = time.time()
    for row in sol.itertuples(index=False):
        wid = str(row.id)
        gt_curves = json.loads(row.curves) if isinstance(row.curves, str) else row.curves
        zone = json.loads(row.zone) if isinstance(row.zone, str) else row.zone
        total_curves += len(gt_curves)
        tp, sp = count_short_parts_under_50px(gt_curves)
        total_parts += tp
        short_parts += sp
        if any(any(pt is None for pt in c) for c in gt_curves):
            wells_with_null += 1

        preds["0_gt_identity"].append(json.dumps(gt_curves, separators=(",", ":")))
        preds["1_break_null_gaps_sorted"].append(json.dumps(break_at_null_gaps(gt_curves), separators=(",", ":")))

        j_null_poly, j_no_null, j_null = jumps_as_null_gaps(gt_curves)
        jumps_joined += j_no_null
        jumps_null += j_null
        preds["2a_jumps_replaced_by_null"].append(json.dumps(j_null_poly, separators=(",", ":")))
        preds["2b_jumps_split_sorted"].append(json.dumps(break_at_jumping_lines(gt_curves), separators=(",", ":")))

        real_img = None
        if images_dir and os.path.isfile(os.path.join(images_dir, f"{wid}.tif")):
            real_img = np.asarray(Image.open(os.path.join(images_dir, f"{wid}.tif")).convert("RGB"))
            H, W = real_img.shape[:2]
        elif masks_dir and os.path.isfile(os.path.join(masks_dir, f"{wid}.png")):
            m_tmp = Image.open(os.path.join(masks_dir, f"{wid}.png"))
            W, H = m_tmp.size
        else:
            H, W = infer_canvas_shape(gt_curves, zone)

        white_img = np.full((H, W, 3), 255, dtype=np.uint8)

        for w in widths:
            iso_out = []
            for single_c in gt_curves:
                iso_out.extend(isolated_baseline_cropped(single_c, H, W, line_width=w))
            preds[f"3_isolated_curves_baseline_w{w}"].append(json.dumps(iso_out[:MAX_CURVES], separators=(",", ":")))

            m_comb, syn_rgb = rasterize_curves(gt_curves, H, W, line_width=w)
            ref_rgb = real_img if real_img is not None else syn_rgb
            preds[f"4_combined_mask_baseline_w{w}"].append(
                json.dumps(curves_from_mask(m_comb, white_img), separators=(",", ":"))
            )
            preds[f"5_combined_mask_tracker_v2_gray_w{w}"].append(
                json.dumps(curves_from_mask_v2(m_comb, image=None), separators=(",", ":"))
            )
            preds[f"6_combined_mask_tracker_v2_rgb_w{w}"].append(
                json.dumps(curves_from_mask_v2(m_comb, image=ref_rgb), separators=(",", ":"))
            )

        if masks_dir and os.path.isdir(masks_dir):
            m_path = os.path.join(masks_dir, f"{wid}.png")
            m_png = np.asarray(Image.open(m_path)) > 0
            img_for_png = real_img if real_img is not None else white_img
            preds["7_official_png_baseline_rgb"].append(
                json.dumps(curves_from_mask(m_png, img_for_png), separators=(",", ":"))
            )
            preds["8_official_png_tracker_v2_gray"].append(
                json.dumps(curves_from_mask_v2(m_png, image=None), separators=(",", ":"))
            )
            preds["9_official_png_tracker_v2_rgb"].append(
                json.dumps(curves_from_mask_v2(m_png, image=real_img), separators=(",", ":"))
            )

    elapsed = time.time() - t0
    print(f"\n=== DATASET & ANNOTATION DIAGNOSTICS {eval_tag} (file: {source_file}) ===")
    print(f"Wells analysed:                  {len(sol)}  ({elapsed:.1f}s)")
    print(f"Total GT curves:                 {total_curves}  (mean {total_curves / max(1, len(sol)):.2f} / well)")
    print(f"Wells with `null` gaps:          {wells_with_null} / {len(sol)} ({100 * wells_with_null / max(1, len(sol)):.1f}%)")
    print(f"Continuous parts < 50 px:        {short_parts} / {total_parts} ({100 * short_parts / max(1, total_parts):.1f}%)")
    print(f"Wrap-around steps (|dx|>=150, |dy|<=30): joined={jumps_joined} | across_null={jumps_null}")
    print(f"Official scorer module:          {metric_src}")

    records = []
    per_well_store: dict[str, dict] = {}
    for stage_name, cur_list in preds.items():
        sub_df = pd.DataFrame({"id": sol["id"], "curves": cur_list})
        official_val = float(metric_mod.score(sol, sub_df, "id"))
        pw = metric_mod.score_per_well(sol, sub_df, "id")
        per_well_store[stage_name] = pw
        bm = bootstrap_mean(pw)
        det = local_metric.score_summary(sol, sub_df, "id")
        records.append({
            "stage": stage_name,
            "tag": eval_tag,
            "source_file": os.path.basename(source_file),
            "metric_key": "curve_pq",
            "curve_pq": official_val,
            "boot_se": bm["se"],
            "ci95": f"[{bm['ci95_lo']:.4f}, {bm['ci95_hi']:.4f}]",
            "pairs/win": det["pairs_per_win"],
            "missed/win": det["missed_per_win"],
            "spurious/win": det["spurious_per_win"],
        })

    res_df = pd.DataFrame(records)
    print("\n=== ORACLE & ERROR DECOMPOSITION TABLE ===")
    print(
        res_df.to_string(
            index=False,
            formatters={
                "curve_pq": "{:.4f}".format,
                "boot_se": "{:.4f}".format,
                "pairs/win": "{:.2f}".format,
                "missed/win": "{:.2f}".format,
                "spurious/win": "{:.2f}".format,
            },
        )
    )

    if "7_official_png_baseline_rgb" in per_well_store and "9_official_png_tracker_v2_rgb" in per_well_store:
        pb = paired_bootstrap(
            per_well_store["7_official_png_baseline_rgb"],
            per_well_store["9_official_png_tracker_v2_rgb"],
        )
        print("\n=== PAIRED BOOTSTRAP ON OFFICIAL PNG MASKS (tracker_v2_rgb vs baseline_rgb) ===")
        print(
            f"  n={pb['n_wells']} wells | baseline={pb['ref_mean']:.4f} -> tracker_v2={pb['cand_mean']:.4f} "
            f"| delta={pb['delta']:+.4f} (SE={pb['se']:.4f}, 95% CI=[{pb['ci95_lo']:+.4f}, {pb['ci95_hi']:+.4f}], P={pb['p_better']:.4f})"
        )

    return res_df


def main():
    ap = argparse.ArgumentParser(description="GT-Mask Oracle and Curve-PQ Error Decomposition")
    ap.add_argument("--csv", required=True, help="Path to ground-truth CSV, e.g. data/train_curves_b12.csv")
    ap.add_argument("--masks-dir", default=None, help="Optional path to train_masks_b12/")
    ap.add_argument("--images-dir", default=None, help="Optional path to train_images_b12/")
    ap.add_argument("--metric-path", default=None, help="Optional path to official metric.py")
    ap.add_argument("--widths", default="1,5", help="Comma-separated raster line widths to test (default: 1,5)")
    ap.add_argument("--limit", type=int, default=60, help="Max wells to evaluate (0 = all wells in CSV)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="[b12-oracle]", help="Evaluation tag printed in table")
    ap.add_argument("--out", default=None, help="Optional CSV path to save decomposition table")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, dtype={"id": str})
    if args.limit and len(df) > args.limit:
        df = df.sample(args.limit, random_state=args.seed).reset_index(drop=True)
    widths = tuple(int(x) for x in args.widths.split(",") if x.strip())
    res = run_oracle(
        df=df,
        source_file=args.csv,
        eval_tag=args.tag,
        widths=widths,
        masks_dir=args.masks_dir,
        images_dir=args.images_dir,
        metric_path=args.metric_path,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(args.out, index=False)
        print(f"\nSaved table to {args.out}")


if __name__ == "__main__":
    main()
