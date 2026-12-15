"""Fast `b11_eval80` inference ablation for DenseFlux + 16D:
  - Group A: V-flip / H-flip / VH-flip / Raw+EMA map TTA
  - Group B: Decoder threshold & linking sweep
  - Group C: `mult2_prob` Twin / Coincident Curve Cloner (full & stem modes)
  - Group D: Multi-threshold + Dual-view + Twin Candidate Pool Oracle Upper Bound
             (measuring exact headroom available to `WindowRanker2Round`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

cv2.setNumThreads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_bakeoff import (
    DEFAULT_B11_WINDOWS_JSON,
    _load_or_compute_v2_4maps,
    _score_window_details,
    load_b11_eval_windows,
)
from scripts.train_phase5_query_inst import _read_rgb_crop
from src.click_to_trace import build_8ch_window_input, pad_to_multiple
from src.curve_pq import MIN_LEN, PAIR_F_MIN, _pair_f, _prepare
from src.dense_flux_emb import build_dense_flux_emb_net, decode_flux_emb_window
from src.window_query_segmenter import (
    _normalize_metric_curves,
    local_zone_rects,
    parts_to_curve,
)


def _curve_to_parts(curve: list[Any]) -> list[np.ndarray]:
    parts: list[np.ndarray] = []
    buf: list[Any] = []
    for p in curve:
        if p is None:
            if len(buf) >= 2:
                parts.append(np.asarray(buf, dtype=np.float64))
            buf = []
        else:
            buf.append(p)
    if len(buf) >= 2:
        parts.append(np.asarray(buf, dtype=np.float64))
    return parts


def _parts_arc(parts: list[np.ndarray]) -> float:
    tot = 0.0
    for p in parts:
        if len(p) >= 2:
            tot += float(np.hypot(*np.diff(p, axis=0).T).sum())
    return tot


def _sample_pts_dense(parts: list[np.ndarray], step: float = 2.0) -> np.ndarray:
    pts_all = []
    for p in parts:
        if len(p) < 2:
            continue
        seg = np.hypot(*np.diff(p, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(cum[-1])
        if total < 1e-6:
            continue
        n_s = max(2, int(math.ceil(total / step)) + 1)
        t = np.linspace(0.0, total, n_s)
        xs = np.interp(t, cum, p[:, 0])
        ys = np.interp(t, cum, p[:, 1])
        pts_all.append(np.column_stack([xs, ys]))
    return np.vstack(pts_all) if pts_all else np.zeros((0, 2), dtype=np.float64)


def add_mult2_twin_clones(
    curves: list[list[Any]],
    mult2_prob: np.ndarray,
    *,
    stride: int = 2,
    m2_thr: float = 0.45,
    mode: str = "full",
    frac_thr: float = 0.45,
    min_stem_arc: float = 150.0,
    sibling_cov_thr: float = 0.50,
    max_clones: int = 8,
) -> list[list[Any]]:
    """Emit Twin clones for curves running on un-duplicated high-`mult2_prob` stems."""
    if not curves:
        return []
    h2, w2 = mult2_prob.shape
    parsed = [_curve_to_parts(c) for c in curves]
    sampled = [_sample_pts_dense(ps, step=3.0) for ps in parsed]
    trees = [cKDTree(s) if len(s) > 0 else None for s in sampled]

    clones: list[tuple[float, list[Any]]] = []
    for i, (parts, pts) in enumerate(zip(parsed, sampled)):
        if len(pts) < 10:
            continue
        ys = np.clip(np.rint(pts[:, 1] / float(stride)).astype(np.int32), 0, h2 - 1)
        xs = np.clip(np.rint(pts[:, 0] / float(stride)).astype(np.int32), 0, w2 - 1)
        m2_vals = mult2_prob[ys, xs]
        hi_mask = m2_vals >= float(m2_thr)
        frac_hi = float(hi_mask.mean())
        mean_hi = float(m2_vals.mean())

        if mode == "full":
            if frac_hi < float(frac_thr):
                continue
            hi_pts = pts[hi_mask]
            # Check if another decoded curve already covers this high-mult2 stem
            covered = False
            for j, tr in enumerate(trees):
                if j == i or tr is None:
                    continue
                d, _ = tr.query(hi_pts, distance_upper_bound=4.0)
                if float(np.isfinite(d).mean()) >= float(sibling_cov_thr):
                    covered = True
                    break
            if not covered:
                clones.append((mean_hi * frac_hi, curves[i]))
        elif mode == "stem":
            # Smooth binary mask along curve points to bridge tiny 1-2 pt dips
            k_close = 7
            hm_u8 = hi_mask.astype(np.uint8)
            if len(hm_u8) >= k_close:
                ker = np.ones(k_close, dtype=np.uint8)
                hm_u8 = (np.convolve(hm_u8, ker, mode="same") > 0).astype(np.uint8)
                hm_u8 = (np.convolve(hm_u8, ker, mode="same") >= (k_close // 2 + 1)).astype(np.uint8)
            # Find contiguous runs
            runs = []
            st = None
            for idx_p, v in enumerate(hm_u8):
                if v and st is None:
                    st = idx_p
                elif (not v) and st is not None:
                    runs.append((st, idx_p))
                    st = None
            if st is not None:
                runs.append((st, len(hm_u8)))

            stem_parts = []
            for r0, r1 in runs:
                seg = pts[r0:r1]
                if len(seg) < 4:
                    continue
                arc = float(np.hypot(*np.diff(seg, axis=0).T).sum())
                if arc >= 50.0:
                    stem_parts.append(seg)
            tot_arc = _parts_arc(stem_parts)
            if tot_arc < float(min_stem_arc):
                continue
            hi_pts = np.vstack(stem_parts)
            covered = False
            for j, tr in enumerate(trees):
                if j == i or tr is None:
                    continue
                d, _ = tr.query(hi_pts, distance_upper_bound=4.0)
                if float(np.isfinite(d).mean()) >= float(sibling_cov_thr):
                    covered = True
                    break
            if not covered:
                c_clone = parts_to_curve(stem_parts, min_len=MIN_LEN)
                if c_clone is not None:
                    clones.append((mean_hi * tot_arc, c_clone))

    clones.sort(key=lambda t: -t[0])
    return list(curves) + [c for _, c in clones[:max_clones]]


def oracle_pool_pq(
    gt_loc: list[list[np.ndarray]],
    pool_curves: list[list[Any]],
    z_loc: np.ndarray,
) -> tuple[float, int, int, int]:
    """Exact oracle subset selection upper-bound PQ for a candidate pool on one window."""
    gt_s = [c for c in (_prepare(a, z_loc) for a in _normalize_metric_curves(gt_loc)) if c is not None]
    n_gt = len(gt_s)
    if n_gt == 0:
        return (1.0 if len(pool_curves) == 0 else 0.0), 0, 0, 0
    if not pool_curves:
        return 0.0, 0, n_gt, 0

    pr_s = [c for c in (_prepare(a, z_loc) for a in _normalize_metric_curves(pool_curves)) if c is not None]
    n_pr = len(pr_s)
    if n_pr == 0:
        return 0.0, 0, n_gt, 0

    F = np.zeros((n_pr, n_gt), dtype=np.float64)
    for i, ps in enumerate(pr_s):
        for g, gs in enumerate(gt_s):
            f_val = _pair_f(ps, gs)
            if f_val >= PAIR_F_MIN:
                F[i, g] = f_val

    # Optimal subset of candidates to keep: at most 1 best candidate per GT (Hungarian max weight!)
    # Because any extra unmatched candidate strictly increases denominator without adding numerator.
    ri, ci = linear_sum_assignment(-F)
    matched_fs = [float(F[r, c]) for r, c in zip(ri.tolist(), ci.tolist()) if F[r, c] >= PAIR_F_MIN]
    n_sel = len(matched_fs)
    if n_sel == 0:
        return 0.0, 0, n_gt, 0
    pq = float(sum(matched_fs)) / (0.5 * (float(n_gt) + float(n_sel)))
    return pq, n_sel, n_gt - n_sel, 0


def _run_forward(model, x8: np.ndarray, device: str, flip_v: bool = False, flip_h: bool = False):
    import torch

    x = x8
    if flip_h:
        x = np.ascontiguousarray(x[:, :, ::-1])
        x[3] = 1.0 - x[3]
    if flip_v:
        x = np.ascontiguousarray(x[:, ::-1, :])

    x_pad, oh, ow = pad_to_multiple(x, multiple=32, pad_val=0.0)
    h2, w2 = int(math.ceil(oh / 2)), int(math.ceil(ow / 2))
    x_t = torch.from_numpy(x_pad[None]).to(device, dtype=torch.float32)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        out = model(x_t)

    fg = torch.sigmoid(out["fg_logit"][0, 0, :h2, :w2].float()).cpu().numpy()
    flux = out["flux_xy"][0, :, :h2, :w2].float().cpu().numpy()
    emb = out["emb_16"][0, :, :h2, :w2].float().cpu().numpy()
    m2 = torch.sigmoid(out["mult2_logit"][0, 0, :h2, :w2].float()).cpu().numpy()

    if flip_v:
        fg = np.ascontiguousarray(fg[::-1, :])
        flux = np.ascontiguousarray(flux[:, ::-1, :])
        flux[1] = -flux[1]
        emb = np.ascontiguousarray(emb[:, ::-1, :])
        m2 = np.ascontiguousarray(m2[::-1, :])
    if flip_h:
        fg = np.ascontiguousarray(fg[:, ::-1])
        flux = np.ascontiguousarray(flux[:, :, ::-1])
        flux[0] = -flux[0]
        emb = np.ascontiguousarray(emb[:, :, ::-1])
        m2 = np.ascontiguousarray(m2[:, ::-1])

    return fg, flux, emb, m2


def _summarize(name: str, rows: list[dict[str, Any]], elapsed_s: float) -> dict[str, Any]:
    pqs = [r["pq"] for r in rows]
    mean_pq = float(np.mean(pqs)) if pqs else 0.0
    med_pq = float(np.median(pqs)) if pqs else 0.0
    spur_w = float(np.mean([r["spur"] for r in rows])) if rows else 0.0
    miss_w = float(np.mean([r["missed"] for r in rows])) if rows else 0.0
    n_pred = float(np.mean([r["n_pred"] for r in rows])) if rows else 0.0

    def _b(fn):
        s = [r["pq"] for r in rows if fn(r)]
        return round(float(np.mean(s)), 4) if s else 0.0

    rep = {
        "name": name,
        "mean_pq": round(mean_pq, 4),
        "med_pq": round(med_pq, 4),
        "gt_1_2": _b(lambda r: 1 <= r["n_gt"] <= 2),
        "gt_3_5": _b(lambda r: 3 <= r["n_gt"] <= 5),
        "gt_6p": _b(lambda r: r["n_gt"] >= 6),
        "RGBA": _b(lambda r: r["mode"] == "RGBA"),
        "RGB": _b(lambda r: r["mode"] == "RGB"),
        "mode_1": _b(lambda r: r["mode"] == "1"),
        "spur_w": round(spur_w, 2),
        "miss_w": round(miss_w, 2),
        "pred_w": round(n_pred, 2),
        "dec_ms_w": round(1000.0 * elapsed_s / max(1, len(rows)), 1),
    }
    return rep


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--b11-windows-json", default=DEFAULT_B11_WINDOWS_JSON)
    ap.add_argument("--cache-dir", default="/mnt/e/rogii_cache/bakeoff_v2_ft/b11_eval80")
    ap.add_argument("--weights", default="/mnt/e/rogii_cache/overnight_winner/denseflux_final.pt")
    ap.add_argument("--out-json", default="/mnt/e/rogii_cache/overnight_winner/ablate_b11_eval80.json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = False

    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    net_raw = build_dense_flux_emb_net(pretrained=False, emb_dim=16).to(args.device).eval()
    net_raw.load_state_dict(ck["raw_model"], strict=True)
    net_ema = build_dense_flux_emb_net(pretrained=False, emb_dim=16).to(args.device).eval()
    net_ema.load_state_dict(ck["model"], strict=True)
    del ck

    items = load_b11_eval_windows(args.data_root, args.b11_windows_json)
    cache_dir = Path(args.cache_dir)

    results: dict[str, list[dict[str, Any]]] = {}
    timings: dict[str, float] = {}

    def _rec(name: str, item: dict[str, Any], det: tuple[float, int, int, int] | None, n_pred: int, dt: float):
        if det is None:
            return
        pq, matched, missed, spur = det
        results.setdefault(name, []).append(
            {
                "wid": item["wid"],
                "mode": item["mode"],
                "pq": float(pq),
                "matched": int(matched),
                "missed": int(missed),
                "spur": int(spur),
                "n_gt": int(matched + missed),
                "n_pred": int(n_pred),
            }
        )
        timings[name] = timings.get(name, 0.0) + dt

    t_all = time.time()
    t_fwd_orig = t_fwd_vflip = t_fwd_hflip = t_fwd_ema = 0.0

    from scripts.run_bakeoff import _clip_gt_for_score_well

    for idx, item in enumerate(items):
        win = item["win"]
        rgb = _read_rgb_crop(item["path"], win.y_ctx0, win.y_ctx1, item["w"])
        v2_4 = _load_or_compute_v2_4maps(cache_dir, item["wid"], win, rgb, item["w"], None, args.device)
        x8 = build_8ch_window_input(rgb, v2_4)
        c10 = v2_4[0]

        t0 = time.time()
        fg0, fl0, em0, m20 = _run_forward(net_raw, x8, args.device, False, False)
        t_fwd_orig += time.time() - t0

        t0 = time.time()
        fgv, flv, emv, m2v = _run_forward(net_raw, x8, args.device, True, False)
        t_fwd_vflip += time.time() - t0

        t0 = time.time()
        fgh, flh, emh, m2h = _run_forward(net_raw, x8, args.device, False, True)
        t_fwd_hflip += time.time() - t0

        t0 = time.time()
        fge, fle, eme, m2e = _run_forward(net_ema, x8, args.device, False, False)
        t_fwd_ema += time.time() - t0

        fg_vf = 0.5 * (fg0 + fgv)
        fl_vf = 0.5 * (fl0 + flv)
        m2_vf = 0.5 * (m20 + m2v)

        fg_hf = 0.5 * (fg0 + fgh)
        fl_hf = 0.5 * (fl0 + flh)

        fg_vh = (fg0 + fgv + fgh) / 3.0
        fl_vh = (fl0 + flv + flh) / 3.0
        m2_vh = (m20 + m2v + m2h) / 3.0

        fg_re = 0.5 * (fg0 + fge)
        fl_re = 0.5 * (fl0 + fle)

        fg_rev = (fg0 + fgv + fge) / 3.0
        fl_rev = (fl0 + flv + fle) / 3.0

        def _eval_dec(name: str, fg, fl, em, **kw):
            ts = time.time()
            pred = decode_flux_emb_window(fg, fl, em, c10, **kw)
            dt = time.time() - ts
            det = _score_window_details(item["parsed_curves"], pred, item["z_arr"], win, item["w"])
            _rec(name, item, det, len(pred), dt)
            return pred

        # Group A: TTA & raw/ema
        p_raw50 = _eval_dec("A1_raw_50_30", fg0, fl0, em0, hi_thr=0.50, lo_thr=0.30)
        p_raw55 = _eval_dec("A2_raw_55_32", fg0, fl0, em0, hi_thr=0.55, lo_thr=0.32)
        p_vf55 = _eval_dec("A3_vflip_maps_55_32", fg_vf, fl_vf, em0, hi_thr=0.55, lo_thr=0.32)
        _eval_dec("A4_hflip_maps_55_32", fg_hf, fl_hf, em0, hi_thr=0.55, lo_thr=0.32)
        p_vh55 = _eval_dec("A5_vhflip_maps_55_32", fg_vh, fl_vh, em0, hi_thr=0.55, lo_thr=0.32)
        _eval_dec("A6_raw_ema_maps_55_32", fg_re, fl_re, em0, hi_thr=0.55, lo_thr=0.32)
        _eval_dec("A7_raw_ema_vf_55_32", fg_rev, fl_rev, em0, hi_thr=0.55, lo_thr=0.32)
        p_vf_emv = _eval_dec("A8_vflip_emb_view_55_32", fg_vf, fl_vf, emv, hi_thr=0.55, lo_thr=0.32)

        # Group B: Decoder sweeps on vflip maps
        p_vf58 = _eval_dec("B1_vf_58_35_e45", fg_vf, fl_vf, em0, hi_thr=0.58, lo_thr=0.35, emb_link_thr=0.45)
        p_vf62 = _eval_dec("B2_vf_62_38_e48", fg_vf, fl_vf, em0, hi_thr=0.62, lo_thr=0.38, emb_link_thr=0.48)
        p_vf44 = _eval_dec("B3_vf_44_24_e36", fg_vf, fl_vf, em0, hi_thr=0.44, lo_thr=0.24, emb_link_thr=0.36)
        _eval_dec("B4_vf_55_32_e50_c60", fg_vf, fl_vf, em0, hi_thr=0.55, lo_thr=0.32, emb_link_thr=0.50, cos_split_thr=0.60)
        _eval_dec("B5_vf_55_32_e35_c50", fg_vf, fl_vf, em0, hi_thr=0.55, lo_thr=0.32, emb_link_thr=0.35, cos_split_thr=0.50)

        # Group C: Twin Cloner over mult2_vf on p_vf55
        for cname, kw in (
            ("C1_twin_full_m40_f45", dict(m2_thr=0.40, mode="full", frac_thr=0.45)),
            ("C2_twin_full_m50_f50", dict(m2_thr=0.50, mode="full", frac_thr=0.50)),
            ("C3_twin_full_m35_f35", dict(m2_thr=0.35, mode="full", frac_thr=0.35)),
            ("C4_twin_stem_m45_a150", dict(m2_thr=0.45, mode="stem", min_stem_arc=150.0)),
            ("C5_twin_stem_m55_a250", dict(m2_thr=0.55, mode="stem", min_stem_arc=250.0)),
        ):
            ts = time.time()
            p_tw = add_mult2_twin_clones(p_vf55, m2_vf, **kw)
            dt = time.time() - ts
            det = _score_window_details(item["parsed_curves"], p_tw, item["z_arr"], win, item["w"])
            _rec(cname, item, det, len(p_tw), dt)

        # Group D: Oracle Candidate Pool Upper Bounds
        gt_loc = _clip_gt_for_score_well(item["parsed_curves"], win)
        z_loc = local_zone_rects(item["z_arr"], win, item["w"])
        if z_loc.size > 0:
            p_tw_pool = add_mult2_twin_clones(p_vf55, m2_vf, m2_thr=0.35, mode="full", frac_thr=0.25, sibling_cov_thr=0.70)
            p_tw_stem = add_mult2_twin_clones(p_vf55, m2_vf, m2_thr=0.40, mode="stem", min_stem_arc=100.0, sibling_cov_thr=0.70)
            p_hf_emh = decode_flux_emb_window(fg_vh, fl_vh, emh, c10, hi_thr=0.55, lo_thr=0.32)

            pools = {
                "D1_oracle_single_raw55": p_raw55,
                "D2_oracle_single_vf55": p_vf55,
                "D3_oracle_multi_thr_vf": p_vf58 + p_vf55 + p_vf44,
                "D4_oracle_mthr_plus_vflip_emb": p_vf58 + p_vf55 + p_vf44 + p_vf_emv,
                "D5_oracle_mthr_vf_plus_twins": p_vf58 + p_vf55 + p_vf44 + p_vf_emv + p_tw_pool + p_tw_stem,
                "D6_oracle_mthr_vh_plus_twins": p_vf58 + p_vf55 + p_vf44 + p_vf_emv + p_hf_emh + p_tw_pool + p_tw_stem,
            }
            for pname, pcands in pools.items():
                det_o = oracle_pool_pq(gt_loc, pcands, z_loc)
                _rec(pname, item, det_o, len(pcands), 0.0)

        if (idx + 1) % 20 == 0:
            print(f"  progress {idx+1}/{len(items)} elapsed={time.time()-t_all:.1f}s", flush=True)

    summary = [_summarize(k, results[k], timings.get(k, 0.0)) for k in results]
    fwd_stats = {
        "orig_ms_w": round(1000.0 * t_fwd_orig / len(items), 1),
        "vflip_ms_w": round(1000.0 * t_fwd_vflip / len(items), 1),
        "hflip_ms_w": round(1000.0 * t_fwd_hflip / len(items), 1),
        "ema_ms_w": round(1000.0 * t_fwd_ema / len(items), 1),
        "total_s": round(time.time() - t_all, 1),
    }

    print("\n=== GPU FORWARD TIMING (ms/window) ===", flush=True)
    print(json.dumps(fwd_stats, indent=2), flush=True)
    print("\n=== b11_eval80 ABLATION TABLE ===", flush=True)
    hdr = f"{'Config':<32} {'PQ':>6} {'Med':>6} {'g12':>6} {'g35':>6} {'g6p':>6} {'RGBA':>6} {'RGB':>6} {'1bit':>6} {'spur':>5} {'miss':>5} {'pred':>5} {'ms':>5}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for s in summary:
        print(
            f"{s['name']:<32} {s['mean_pq']:6.4f} {s['med_pq']:6.4f} {s['gt_1_2']:6.4f} {s['gt_3_5']:6.4f} "
            f"{s['gt_6p']:6.4f} {s['RGBA']:6.4f} {s['RGB']:6.4f} {s['mode_1']:6.4f} {s['spur_w']:5.2f} "
            f"{s['miss_w']:5.2f} {s['pred_w']:5.1f} {s['dec_ms_w']:5.1f}",
            flush=True,
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"fwd_stats": fwd_stats, "summary": summary}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
