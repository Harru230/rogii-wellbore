"""oracle.py - Diagnostic GT-Mask Oracle & Error Decomposition on validation data (e.g. b12).

Runs unmodified official `metric.py` (if present, else `src.curve_pq` with native Rust kernel)
to decompose Curve-PQ losses BEFORE spending GPU hours:
  1. GT identity check (`1.0000`)
  2. Loss from `null` gaps / dashed lines when unlinked (`MIN_LEN = 50 px` + fragmentation in 1600-row windows)
  3. Loss from "jumping lines" (large |dx| wrap-arounds across tracks)
  4. Loss from isolated curve rasterization + skeletonization (no crossings) at 2 line widths (e.g. 1 px and 5 px)
  5. Loss from junction merging in unmodified baseline `curves_from_mask` (combined GT mask at 2 widths + PNG masks)
  6. Recovery by `curves_from_mask_v2` (junction-splitting + Hungarian tangent/color linking)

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


def break_at_null_gaps(curves: list) -> list:
    """Turn every `null`-separated segment into an independent curve (isolates gap/dashed fragmentation + MIN_LEN<50 loss)."""
    out = []
    for c in curves:
        for part in split_curve_parts(c):
            out.append(np.rint(part).astype(int).tolist())
    return out[:MAX_CURVES]


def break_at_jumping_lines(curves: list, jump_dx: float = 150.0, jump_dy: float = 80.0) -> tuple[list, int, int]:
    """Detect and split large horizontal wrap-around steps inside continuous parts."""
    out = []
    n_jumps_no_null = 0
    n_jumps_with_null = 0
    for c in curves:
        # Check jumps across `null` boundaries too for dataset statistics
        parts = split_curve_parts(c)
        for k in range(len(parts) - 1):
            p0, p1 = parts[k][-1], parts[k + 1][0]
            if abs(p1[0] - p0[0]) >= jump_dx and abs(p1[1] - p0[1]) <= jump_dy:
                n_jumps_with_null += 1

        # Split continuous parts where a single segment jumps horizontally across track
        new_c = []
        for p_idx, part in enumerate(parts):
            if p_idx > 0 and new_c:
                new_c.append(None)
            seg_start = 0
            for i in range(len(part) - 1):
                dx = abs(part[i + 1, 0] - part[i, 0])
                dy = abs(part[i + 1, 1] - part[i, 1])
                if dx >= jump_dx and dy <= jump_dy:
                    n_jumps_no_null += 1
                    chunk = part[seg_start:i + 1]
                    if len(chunk) >= 2:
                        if new_c and new_c[-1] is not None:
                            out.append(new_c)
                            new_c = []
                        out.append(np.rint(chunk).astype(int).tolist())
                    seg_start = i + 1
            rem = part[seg_start:]
            if len(rem) >= 2:
                new_c.extend(np.rint(rem).astype(int).tolist())
        if len([x for x in new_c if x is not None]) >= 2:
            out.append(new_c)
    return out[:MAX_CURVES], n_jumps_no_null, n_jumps_with_null


def count_short_parts_under_50px(curves: list) -> tuple[int, int]:
    """Count total continuous parts and how many have arc length < 50 px."""
    total, short = 0, 0
    for c in curves:
        for part in split_curve_parts(c):
            total += 1
            length = float(np.hypot(np.diff(part[:, 0]), np.diff(part[:, 1])).sum())
            if length < 50.0:
                short += 1
    return total, short


def run_oracle(
    df: pd.DataFrame,
    source_file: str,
    eval_tag: str = "[b12-oof]",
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
        "1_break_null_gaps (no linking + MIN_LEN<50 drop)": [],
        "2_break_jumping_lines (wrap-around split)": [],
    }
    for w in widths:
        preds[f"3_isolated_curves_baseline_w{w} (no crossings)"] = []
        preds[f"4_combined_mask_baseline_w{w} (junction merge)"] = []
        preds[f"5_combined_mask_tracker_v2_gray_w{w}"] = []
        preds[f"6_combined_mask_tracker_v2_rgb_w{w}"] = []
    if masks_dir and os.path.isdir(masks_dir):
        preds["7_official_png_mask_baseline"] = []
        preds["8_official_png_mask_tracker_v2"] = []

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

        # 0. Identity
        preds["0_gt_identity"].append(json.dumps(gt_curves, separators=(",", ":")))

        # 1. Break at null gaps
        preds["1_break_null_gaps (no linking + MIN_LEN<50 drop)"].append(
            json.dumps(break_at_null_gaps(gt_curves), separators=(",", ":"))
        )

        # 2. Break at jumping lines
        j_split, j_no_null, j_null = break_at_jumping_lines(gt_curves)
        jumps_joined += j_no_null
        jumps_null += j_null
        preds["2_break_jumping_lines (wrap-around split)"].append(json.dumps(j_split, separators=(",", ":")))

        # Canvas size (use real image/mask dimensions if available)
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
            # 3. Isolated per-curve rasterization (zero inter-curve crossings)
            iso_out = []
            for single_c in gt_curves:
                m_iso, _ = rasterize_curves([single_c], H, W, line_width=w)
                iso_out.extend(curves_from_mask(m_iso, white_img))
            preds[f"3_isolated_curves_baseline_w{w} (no crossings)"].append(
                json.dumps(iso_out[:MAX_CURVES], separators=(",", ":"))
            )

            # 4-6. Combined GT mask at width `w`
            m_comb, syn_rgb = rasterize_curves(gt_curves, H, W, line_width=w)
            ref_rgb = real_img if real_img is not None else syn_rgb
            preds[f"4_combined_mask_baseline_w{w} (junction merge)"].append(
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
            preds["7_official_png_mask_baseline"].append(
                json.dumps(curves_from_mask(m_png, img_for_png), separators=(",", ":"))
            )
            preds["8_official_png_mask_tracker_v2"].append(
                json.dumps(curves_from_mask_v2(m_png, image=real_img), separators=(",", ":"))
            )

    elapsed = time.time() - t0
    print(f"\n=== DATASET & ANNOTATION DIAGNOSTICS {eval_tag} (file: {source_file}) ===")
    print(f"Wells analysed:                {len(sol)}  ({elapsed:.1f}s)")
    print(f"Total GT curves:               {total_curves}  (mean {total_curves / max(1, len(sol)):.2f} / well)")
    print(f"Wells with `null` gaps:        {wells_with_null} / {len(sol)} ({100 * wells_with_null / max(1, len(sol)):.1f}%)")
    print(f"Continuous parts < 50 px:      {short_parts} / {total_parts} ({100 * short_parts / max(1, total_parts):.1f}%)")
    print(f"Jumping steps (joined, no null): {jumps_joined} | Jumping steps (across null): {jumps_null}")
    print(f"Official scorer module:        {metric_src}")

    records = []
    for stage_name, cur_list in preds.items():
        sub_df = pd.DataFrame({"id": sol["id"], "curves": cur_list})
        official_val = float(metric_mod.score(sol, sub_df, "id"))
        det = local_metric.score_summary(sol, sub_df, "id")
        records.append({
            "stage": stage_name,
            "tag": eval_tag,
            "source_file": os.path.basename(source_file),
            "metric_key": "curve_pq",
            "curve_pq": official_val,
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
                "pairs/win": "{:.2f}".format,
                "missed/win": "{:.2f}".format,
                "spurious/win": "{:.2f}".format,
            },
        )
    )

    # Explicit loss attribution summary
    by_stage = dict(zip(res_df["stage"], res_df["curve_pq"]))
    s_gt = by_stage["0_gt_identity"]
    s_gap = by_stage["1_break_null_gaps (no linking + MIN_LEN<50 drop)"]
    s_jmp = by_stage["2_break_jumping_lines (wrap-around split)"]
    print("\n=== ISOLATED LOSS ATTRIBUTION (DELTA Curve-PQ) ===")
    print(f"  Delta from unlinked null/dashed gaps + MIN_LEN<50: {s_gap - s_gt:+.4f}  ({eval_tag}, {os.path.basename(source_file)}, key=curve_pq)")
    print(f"  Delta from splitting jumping lines:                {s_jmp - s_gt:+.4f}  ({eval_tag}, {os.path.basename(source_file)}, key=curve_pq)")
    for w in widths:
        s_iso = by_stage[f"3_isolated_curves_baseline_w{w} (no crossings)"]
        s_comb = by_stage[f"4_combined_mask_baseline_w{w} (junction merge)"]
        s_v2g = by_stage[f"5_combined_mask_tracker_v2_gray_w{w}"]
        s_v2c = by_stage[f"6_combined_mask_tracker_v2_rgb_w{w}"]
        print(f"  [width={w}px] Pure raster+skeleton loss (no crossings): {s_iso - s_gt:+.4f}")
        print(f"  [width={w}px] Pure junction-merging loss (baseline):    {s_comb - s_iso:+.4f}  (combined={s_comb:.4f} vs isolated={s_iso:.4f})")
        print(f"  [width={w}px] Tracker v2 recovery (gray / RGB):         {s_v2g - s_comb:+.4f} / {s_v2c - s_comb:+.4f}  (v2_gray={s_v2g:.4f}, v2_rgb={s_v2c:.4f})")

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
    ap.add_argument("--tag", default="[b12-oof]", help="Evaluation tag printed in table")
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
