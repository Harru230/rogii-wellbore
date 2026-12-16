"""Fast b11_eval80 ablation of Bridge-Aware 16D Decoder & Crowded Twin Cloner on DenseFlux v2."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

cv2.setNumThreads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ablate_denseflux_infer import oracle_pool_pq
from scripts.run_bakeoff import (
    DEFAULT_B11_WINDOWS_JSON,
    _clip_gt_for_score_well,
    _load_or_compute_v2_4maps,
    _score_window_details,
    load_b11_eval_windows,
)
from scripts.train_phase5_query_inst import _read_rgb_crop
from src.click_to_trace import build_8ch_window_input, pad_to_multiple
from src.dense_flux_emb import build_dense_flux_emb_net, decode_flux_emb_window
from src.denseflux_fusion import (
    _bidir_overlap,
    _generate_mult2_twins,
    _parts_arc,
    _sample_parts_dense,
    extract_denseflux_window_pool,
)
from src.phase5_streams import curve_list_to_parts
from src.window_query_segmenter import MIN_LEN, local_zone_rects, parts_to_curve


def _generate_crowded_twins(
    parts_list: list[list[np.ndarray]],
    sampled: list[np.ndarray],
    trees: list[cKDTree | None],
    m2_prob: np.ndarray,
    *,
    stride: int = 2,
    crowded: bool = False,
) -> list[tuple[list[np.ndarray], float]]:
    if not parts_list:
        return []
    if not crowded:
        return _generate_mult2_twins(parts_list, sampled, trees, m2_prob, stride=stride, max_twins=6)

    h2, w2 = m2_prob.shape
    raw_twins: list[tuple[float, list[np.ndarray], np.ndarray, bool]] = []
    # Aggressive thresholds for crowded windows (gt >= 6 regime)
    m2_full_thr = 0.28
    frac_full_thr = 0.18
    cov_thr = 0.82
    m2_stem_thr = 0.34
    min_stem_arc = 75.0
    max_twins = 12

    for i, (parts, pts) in enumerate(zip(parts_list, sampled)):
        if len(pts) < 10:
            continue
        ys = np.clip(np.rint(pts[:, 1] / float(stride)).astype(np.int32), 0, h2 - 1)
        xs = np.clip(np.rint(pts[:, 0] / float(stride)).astype(np.int32), 0, w2 - 1)
        m2_vals = m2_prob[ys, xs]

        hi_full = m2_vals >= m2_full_thr
        frac_full = float(hi_full.mean())
        if frac_full >= frac_full_thr:
            hi_pts = pts[hi_full]
            n_cov = 0
            for j, tr in enumerate(trees):
                if j == i or tr is None:
                    continue
                d, _ = tr.query(hi_pts, distance_upper_bound=4.0)
                if float(np.isfinite(d).mean()) >= cov_thr:
                    n_cov += 1
            if n_cov == 0:
                raw_twins.append((float(m2_vals.mean()) * frac_full + 0.15, list(parts), pts, False))
                # Extra 3rd copy on very strong shared stems (k >= 3 curves)
                if float((m2_vals >= 0.55).mean()) >= 0.35:
                    raw_twins.append((float(m2_vals.mean()) * frac_full + 0.05, list(parts), pts, True))
            elif n_cov == 1 and float((m2_vals >= 0.55).mean()) >= 0.35:
                raw_twins.append((float(m2_vals.mean()) * frac_full + 0.08, list(parts), pts, False))

        hi_stem = (m2_vals >= m2_stem_thr).astype(np.uint8)
        if hi_stem.sum() >= 12:
            k_close = 7
            if len(hi_stem) >= k_close:
                ker = np.ones(k_close, dtype=np.uint8)
                hi_stem = (np.convolve(hi_stem, ker, mode="same") > 0).astype(np.uint8)
                hi_stem = (np.convolve(hi_stem, ker, mode="same") >= (k_close // 2 + 1)).astype(np.uint8)
            runs = []
            st = None
            for idx_p, v in enumerate(hi_stem):
                if v and st is None:
                    st = idx_p
                elif (not v) and st is not None:
                    runs.append((st, idx_p))
                    st = None
            if st is not None:
                runs.append((st, len(hi_stem)))
            stem_parts = []
            for r0, r1 in runs:
                seg = pts[r0:r1]
                if len(seg) >= 4 and float(np.hypot(*np.diff(seg, axis=0).T).sum()) >= 50.0:
                    stem_parts.append(seg)
            tot_arc = _parts_arc(stem_parts)
            if tot_arc >= min_stem_arc and frac_full < 0.78:
                hi_pts = np.vstack(stem_parts)
                covered = False
                for j, tr in enumerate(trees):
                    if j == i or tr is None:
                        continue
                    d, _ = tr.query(hi_pts, distance_upper_bound=4.0)
                    if float(np.isfinite(d).mean()) >= cov_thr:
                        covered = True
                        break
                if not covered:
                    raw_twins.append((float(m2_vals[m2_vals >= m2_stem_thr].mean()) * (tot_arc / 1600.0), stem_parts, hi_pts, False))

    raw_twins.sort(key=lambda t: -t[0])
    kept: list[tuple[list[np.ndarray], float]] = []
    kept_pts: list[np.ndarray] = []
    kept_trees: list[cKDTree] = []
    for score, parts, pts, allow_dup in raw_twins:
        if len(pts) < 4:
            continue
        tr = cKDTree(pts)
        if not allow_dup:
            dup = False
            for kp, kt in zip(kept_pts, kept_trees):
                if _bidir_overlap(pts, tr, kp, kt, tau=2.5) >= 0.85:
                    dup = True
                    break
            if dup:
                continue
        kept.append((parts, score))
        kept_pts.append(pts)
        kept_trees.append(tr)
        if len(kept) >= max_twins:
            break
    return kept


def _extract_custom_pool(
    fg: np.ndarray,
    fl: np.ndarray,
    em: np.ndarray,
    m2: np.ndarray,
    c10: np.ndarray,
    *,
    main_bridge: bool = False,
    alt_configs: tuple[tuple[float, float, float, bool, float], ...] = ((0.44, 0.24, 0.36, False, 0.55),),
    crowded_twins: bool = False,
    crowded_min_main: int = 5,
) -> list[list[Any]]:
    c_main = decode_flux_emb_window(
        fg, fl, em, c10, stride=2, hi_thr=0.55, lo_thr=0.32, emb_link_thr=0.42, bridge_mode=main_bridge
    )
    main_parts = curve_list_to_parts(c_main)
    main_sampled = [_sample_parts_dense(ps, step=3.0) for ps in main_parts]
    main_trees = [cKDTree(s) if len(s) > 0 else None for s in main_sampled]

    alt_entries: list[tuple[list[np.ndarray], np.ndarray, cKDTree]] = []
    for hi_t, lo_t, emb_t, b_mode, cos_sp in alt_configs:
        c_alt = decode_flux_emb_window(
            fg, fl, em, c10, stride=2, hi_thr=hi_t, lo_thr=lo_t, emb_link_thr=emb_t,
            cos_split_thr=cos_sp, bridge_mode=b_mode
        )
        for ps in curve_list_to_parts(c_alt):
            pts = _sample_parts_dense(ps, step=3.0)
            if len(pts) < 4:
                continue
            tr = cKDTree(pts)
            dup = False
            for mp, mt in zip(main_sampled, main_trees):
                if _bidir_overlap(pts, tr, mp, mt, tau=2.5) >= 0.85:
                    dup = True
                    break
            if dup:
                continue
            for _ap, apts, atr in alt_entries:
                if _bidir_overlap(pts, tr, apts, atr, tau=2.5) >= 0.85:
                    dup = True
                    break
            if not dup:
                alt_entries.append((ps, pts, tr))

    is_crowded = bool(crowded_twins and (len(main_parts) >= crowded_min_main))
    if is_crowded:
        all_p = list(main_parts) + [e[0] for e in alt_entries]
        all_s = list(main_sampled) + [e[1] for e in alt_entries]
        all_t = list(main_trees) + [e[2] for e in alt_entries]
        twins = _generate_crowded_twins(all_p, all_s, all_t, m2, stride=2, crowded=True)
    else:
        twins = _generate_crowded_twins(main_parts, main_sampled, main_trees, m2, stride=2, crowded=False)

    out_curves: list[list[Any]] = []
    for ps in main_parts:
        c = parts_to_curve(ps, min_len=MIN_LEN)
        if c is not None:
            out_curves.append(c)
    for ps, _pts, _tr in alt_entries:
        c = parts_to_curve(ps, min_len=MIN_LEN)
        if c is not None:
            out_curves.append(c)
    for ps, _sc in twins:
        c = parts_to_curve(ps, min_len=MIN_LEN)
        if c is not None:
            out_curves.append(c)
    return out_curves


def main() -> None:
    import torch

    data_root = "/home/adamp/rogii_data"
    cache_dir = Path("/mnt/e/rogii_cache/bakeoff_v2_ft/b11_eval80")
    ckpt_p = Path("/mnt/e/rogii_cache/denseflux_v2/denseflux_v2_final.pt")
    device = "cuda:0"

    items = load_b11_eval_windows(data_root, DEFAULT_B11_WINDOWS_JSON)
    print(f"Loaded {len(items)} b11_eval80 windows.", flush=True)

    model = build_dense_flux_emb_net(pretrained=False).to(device)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("raw_model", ck.get("model", ck)))
    model.eval()

    # Single GPU forward pass on all 80 windows
    t0 = time.time()
    cached_outs = []
    for it in items:
        win = it["win"]
        rgb = _read_rgb_crop(it["path"], win.y_ctx0, win.y_ctx1, it["w"])
        v2_4 = _load_or_compute_v2_4maps(cache_dir, it["wid"], win, rgb, it["w"], None, device)
        x8 = build_8ch_window_input(rgb, v2_4)
        xp, oh, ow = pad_to_multiple(x8, multiple=32, pad_val=0.0)
        h2, w2 = int(math.ceil(oh / 2)), int(math.ceil(ow / 2))
        xt = torch.from_numpy(xp[None]).to(device, dtype=torch.float32)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(xt)
        fg = torch.sigmoid(out["fg_logit"][0, 0, :h2, :w2].float()).cpu().numpy()
        fl = out["flux_xy"][0, :, :h2, :w2].float().cpu().numpy()
        em = out["emb_16"][0, :, :h2, :w2].float().cpu().numpy()
        m2 = torch.sigmoid(out["mult2_logit"][0, 0, :h2, :w2].float()).cpu().numpy()
        z_loc = local_zone_rects(it["z_arr"], win, it["w"])
        gt_loc = _clip_gt_for_score_well(it["parsed_curves"], win)
        cached_outs.append((it, fg, fl, em, m2, v2_4[0], z_loc, gt_loc))
    print(f"GPU forward 80 windows done in {time.time() - t0:.1f}s", flush=True)

    def _eval_mode(name: str, fn, is_pool: bool = True) -> dict[str, Any]:
        ts = time.time()
        pqs, g12, g35, g6p, cands = [], [], [], [], []
        for it, fg, fl, em, m2, c10, z_loc, gt_loc in cached_outs:
            curves = fn(fg, fl, em, m2, c10)
            cands.append(len(curves))
            if is_pool:
                pq, m_cnt, ms_cnt, _sp = oracle_pool_pq(gt_loc, curves, z_loc)
                ng = int(m_cnt + ms_cnt)
            else:
                det = _score_window_details(it["parsed_curves"], curves, it["z_arr"], it["win"], it["w"])
                if det is None:
                    continue
                pq, m_cnt, ms_cnt, _sp = det
                ng = int(m_cnt + ms_cnt)
            pqs.append(pq)
            if ng <= 2:
                g12.append(pq)
            elif ng <= 5:
                g35.append(pq)
            else:
                g6p.append(pq)
        res = {
            "name": name,
            "kind": "oracle_pool" if is_pool else "raw",
            "pq": round(float(np.mean(pqs)), 4),
            "g12": round(float(np.mean(g12)), 4),
            "g35": round(float(np.mean(g35)), 4),
            "g6p": round(float(np.mean(g6p)), 4),
            "cand_w": round(float(np.mean(cands)), 2),
            "sec": round(time.time() - ts, 1),
        }
        print(
            f"  {name:34s} | PQ={res['pq']:.4f} | g12={res['g12']:.4f} | g35={res['g35']:.4f} | g6p={res['g6p']:.4f} | cand={res['cand_w']:5.2f} | {res['sec']:4.1f}s",
            flush=True,
        )
        return res

    results = []
    print("=== RAW DECODER (DenseFlux v2 on b11_eval80) ===", flush=True)
    results.append(_eval_mode("RAW_base_55_32", lambda fg, fl, em, m2, c10: decode_flux_emb_window(fg, fl, em, c10, hi_thr=0.55, lo_thr=0.32, emb_link_thr=0.42, bridge_mode=False), is_pool=False))
    results.append(_eval_mode("RAW_bridge_55_32", lambda fg, fl, em, m2, c10: decode_flux_emb_window(fg, fl, em, c10, hi_thr=0.55, lo_thr=0.32, emb_link_thr=0.42, bridge_mode=True), is_pool=False))
    results.append(_eval_mode("RAW_base_50_30", lambda fg, fl, em, m2, c10: decode_flux_emb_window(fg, fl, em, c10, hi_thr=0.50, lo_thr=0.30, emb_link_thr=0.42, bridge_mode=False), is_pool=False))
    results.append(_eval_mode("RAW_bridge_50_30", lambda fg, fl, em, m2, c10: decode_flux_emb_window(fg, fl, em, c10, hi_thr=0.50, lo_thr=0.30, emb_link_thr=0.42, bridge_mode=True), is_pool=False))

    print("=== CANDIDATE POOL ORACLE CEILING (DenseFlux v2 on b11_eval80) ===", flush=True)
    results.append(_eval_mode(
        "POOL_P0_baseline",
        lambda fg, fl, em, m2, c10: _extract_custom_pool(
            fg, fl, em, m2, c10,
            main_bridge=False,
            alt_configs=((0.44, 0.24, 0.36, False, 0.55),),
            crowded_twins=False,
        ),
        is_pool=True,
    ))
    results.append(_eval_mode(
        "POOL_P1_alt_bridge",
        lambda fg, fl, em, m2, c10: _extract_custom_pool(
            fg, fl, em, m2, c10,
            main_bridge=False,
            alt_configs=((0.44, 0.24, 0.36, True, 0.55),),
            crowded_twins=False,
        ),
        is_pool=True,
    ))
    results.append(_eval_mode(
        "POOL_P2_main_and_alt_bridge",
        lambda fg, fl, em, m2, c10: _extract_custom_pool(
            fg, fl, em, m2, c10,
            main_bridge=True,
            alt_configs=((0.44, 0.24, 0.36, True, 0.55),),
            crowded_twins=False,
        ),
        is_pool=True,
    ))
    results.append(_eval_mode(
        "POOL_P3_3view_bridge",
        lambda fg, fl, em, m2, c10: _extract_custom_pool(
            fg, fl, em, m2, c10,
            main_bridge=False,
            alt_configs=(
                (0.44, 0.24, 0.36, True, 0.55),
                (0.52, 0.30, 0.32, True, 0.48),
            ),
            crowded_twins=False,
        ),
        is_pool=True,
    ))
    results.append(_eval_mode(
        "POOL_P4_bridge_plus_crowded_twins",
        lambda fg, fl, em, m2, c10: _extract_custom_pool(
            fg, fl, em, m2, c10,
            main_bridge=True,
            alt_configs=(
                (0.44, 0.24, 0.36, True, 0.55),
                (0.52, 0.30, 0.32, True, 0.48),
            ),
            crowded_twins=True,
            crowded_min_main=5,
        ),
        is_pool=True,
    ))
    results.append(_eval_mode(
        "POOL_P5_base_plus_crowded_twins",
        lambda fg, fl, em, m2, c10: _extract_custom_pool(
            fg, fl, em, m2, c10,
            main_bridge=False,
            alt_configs=((0.44, 0.24, 0.36, True, 0.55),),
            crowded_twins=True,
            crowded_min_main=5,
        ),
        is_pool=True,
    ))

    out_p = Path("/mnt/e/rogii_cache/df_fusion_v2/ablate_c1_bridge_twin.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
