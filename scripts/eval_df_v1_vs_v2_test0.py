"""Apples-to-Apples DenseFlux v1 vs v2 (+ V1+V2 Blend & Union Oracle + frozen_v2 RGB check) on EXACT 142 Test 0 windows.

Reads the exact `(wid, y_score0, mode)` window list from `/mnt/e/rogii_cache/overnight_winner/winner_test0_raw.json`
so every single model is evaluated on the 100% identical 142 windows (`RGBA=36, RGB=34, P=36, '1'=36`).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
import torch

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_bakeoff import (  # noqa: E402
    _clip_gt_for_score_well,
    _load_or_compute_v2_4maps,
    _load_v2_model,
    _normalize_metric_curves,
    _parse_zone,
    _score_window_details,
)
from src.window_query_segmenter import CONTEXT_PX, WINDOW_H, ScoringWindow, local_zone_rects  # noqa: E402
from scripts.train_a100_convnext_v2 import find, split_parts  # noqa: E402
from scripts.train_phase5_query_inst import _read_rgb_crop  # noqa: E402
from src.click_to_trace import build_8ch_window_input, pad_to_multiple  # noqa: E402
from src.curve_pq import PAIR_F_MIN, _Parts, _pair_f, _parse_zone as _pz_unused  # noqa: E402
from src.dense_flux_emb import build_dense_flux_emb_net, decode_flux_emb_window  # noqa: E402
from src.window_query_segmenter import CONTEXT_PX, WINDOW_H, ScoringWindow  # noqa: E402


def _load_df_model(ckpt_path: str, key: str, device: str) -> torch.nn.Module:
    net = build_dense_flux_emb_net(pretrained=False)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get(key) or ck.get("raw_model") or ck.get("model") or ck
    net.load_state_dict(sd, strict=True)
    net.to(device).eval()
    return net


def _forward_df(net: torch.nn.Module, x8: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_pad, oh, ow = pad_to_multiple(x8, multiple=32, pad_val=0.0)
    h2, w2 = int(math.ceil(oh / 2)), int(math.ceil(ow / 2))
    x_t = torch.from_numpy(x_pad[None]).to(device, dtype=torch.float32)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        out = net(x_t)
    fg = torch.sigmoid(out["fg_logit"][0, 0, :h2, :w2].float()).cpu().numpy()
    flux = out["flux_xy"][0, :, :h2, :w2].float().cpu().numpy()
    emb = out["emb_16"][0, :, :h2, :w2].float().cpu().numpy()
    return fg, flux, emb


def _oracle_pool_pq(gt_parts_all: list[list[np.ndarray]], pred_list: list[list[Any]], z_arr: np.ndarray, win: ScoringWindow, w: int) -> float | None:
    """Exact Oracle Curve-PQ achievable by choosing best subset of `pred_list` in `win`."""
    z_loc = local_zone_rects(z_arr, win, w)
    if z_loc.size == 0:
        return None
    gt_loc = _clip_gt_for_score_well(gt_parts_all, win)
    G = _Parts(_normalize_metric_curves(gt_loc)).window(z_loc)
    if not G:
        return None
    if not pred_list:
        return 0.0
    P = _Parts(_normalize_metric_curves(pred_list)).window(z_loc)
    if not P:
        return 0.0
    n_p, n_g = len(P), len(G)
    F = np.zeros((n_p, n_g), dtype=np.float64)
    for i, p in enumerate(P):
        for j, g in enumerate(G):
            F[i, j] = float(_pair_f(p, g))
    Fv = np.where(F >= float(PAIR_F_MIN), F, 0.0)
    r_ind, c_ind = linear_sum_assignment(-Fv)
    valid = Fv[r_ind, c_ind] >= float(PAIR_F_MIN)
    scores = np.sort(Fv[r_ind[valid], c_ind[valid]])[::-1]
    best_pq = 0.0
    csum = 0.0
    for k, s in enumerate(scores, 1):
        csum += float(s)
        pq_k = csum / (0.5 * (float(n_g) + float(k)))
        if pq_k > best_pq:
            best_pq = pq_k
    return float(best_pq)


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pqs = [r["pq"] for r in rows]

    def _b(fn):
        s = [r["pq"] for r in rows if fn(r)]
        return {"n": len(s), "pq": round(float(np.mean(s)), 4)} if s else None

    return {
        "n": len(rows),
        "mean_pq": round(float(np.mean(pqs)), 4),
        "median_pq": round(float(np.median(pqs)), 4),
        "spur_w": round(float(np.mean([r["spur"] for r in rows])), 3),
        "miss_w": round(float(np.mean([r["missed"] for r in rows])), 3),
        "buckets": {
            "gt_1_2": _b(lambda r: 1 <= r["n_gt"] <= 2),
            "gt_3_5": _b(lambda r: 3 <= r["n_gt"] <= 5),
            "gt_6p": _b(lambda r: r["n_gt"] >= 6),
        },
        "by_mode": {m: _b(lambda r, _m=m: r["mode"] == _m) for m in ("RGBA", "RGB", "P", "1")},
    }


def main() -> None:
    t0 = time.time()
    torch.backends.cudnn.benchmark = False
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    data_root = "/home/adamp/rogii_data"
    ref_json = Path("/mnt/e/rogii_cache/overnight_winner/winner_test0_raw.json")
    out_json = Path("/mnt/e/rogii_cache/denseflux_v2/v1_vs_v2_exact142_test0.json")

    ref_data = json.loads(ref_json.read_text())
    win_specs = ref_data["windows"]
    print(f"=== Apples-to-Apples DenseFlux v1 vs v2 on EXACT {len(win_specs)} Test 0 windows ===", flush=True)

    b12_csv = find("train_curves_b12.csv", data_root)
    b12_img = find("train_images_b12", data_root)
    df12 = pd.read_csv(b12_csv, dtype={"id": str}).set_index("id")

    v2_wise = _load_v2_model("/mnt/e/rogii_cache/v2_bilevel_ft/convnext_tiny_v2_wise_ft_50.pt", device)
    v2_froz = _load_v2_model("/home/adamp/rogii_weights/convnext_tiny_v2_b01_b10_ema.pt", device)

    m_v1_raw = _load_df_model("/mnt/e/rogii_cache/overnight_winner/denseflux_final.pt", "raw_model", device)
    m_v2_raw = _load_df_model("/mnt/e/rogii_cache/denseflux_v2/denseflux_v2_final.pt", "raw_model", device)
    m_v2_ema = _load_df_model("/mnt/e/rogii_cache/denseflux_v2/denseflux_v2_ema.pt", "model", device)

    variants = [
        "v1_raw_50_30",
        "v1_raw_55_32",
        "v2_raw_50_30",
        "v2_raw_55_32",
        "v2_ema_50_30",
        "v2_ema_55_32",
        "blend_raw_50_30",
        "blend_raw_55_32",
        "v1_raw_55_32_mode_routed_v2",
        "v2_raw_55_32_mode_routed_v2",
    ]
    res_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in variants}
    oracle_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in ("orc_v1_55", "orc_v2_55", "orc_union_v1_v2_55")}

    # Cache per-well parsed GT & size
    well_info: dict[str, tuple[str, int, int, list[list[np.ndarray]], np.ndarray]] = {}
    for idx, spec in enumerate(win_specs, 1):
        wid = str(spec["wid"])
        y0 = int(spec["y_score0"])
        mode = str(spec["mode"])
        if wid not in well_info:
            img_p = os.path.join(b12_img, f"{wid}.tif")
            with Image.open(img_p) as im:
                w, h = im.size
            row = df12.loc[wid]
            z_arr = _parse_zone(str(row["zone"]), w, h)
            parsed = [split_parts(c) for c in json.loads(str(row["curves"]))]
            well_info[wid] = (img_p, w, h, parsed, z_arr)
        img_p, w, h, parsed, z_arr = well_info[wid]

        y1 = min(h, y0 + WINDOW_H)
        yc0 = max(0, y0 - CONTEXT_PX)
        yc1 = min(h, y1 + CONTEXT_PX)
        win = ScoringWindow(index=int(y0 // WINDOW_H), y_score0=y0, y_score1=y1, y_ctx0=yc0, y_ctx1=yc1)

        rgb = _read_rgb_crop(img_p, win.y_ctx0, win.y_ctx1, w)
        v2_4 = _load_or_compute_v2_4maps(None, wid, win, rgb, w, v2_wise, device)
        x8 = build_8ch_window_input(rgb, v2_4)

        fg1, fl1, em1 = _forward_df(m_v1_raw, x8, device)
        fg2, fl2, em2 = _forward_df(m_v2_raw, x8, device)
        fg2e, fl2e, em2e = _forward_df(m_v2_ema, x8, device)

        # Blend v1_raw + v2_raw (L2-normalized average embedding; v2 was warm-started from v1!)
        fg_b = 0.5 * (fg1 + fg2)
        fl_b = 0.5 * (fl1 + fl2)
        em_b = 0.5 * (em1 + em2)
        em_b = em_b / np.maximum(np.linalg.norm(em_b, axis=0, keepdims=True), 1e-6)

        def _rec(name: str, pred_local: list[list[np.ndarray]]) -> None:
            det = _score_window_details(parsed, pred_local, z_arr, win, w)
            if det is None:
                return
            pq, m_c, ms_c, sp_c = det
            res_rows[name].append(
                {"wid": wid, "y_score0": y0, "mode": mode, "pq": pq, "matched": m_c, "missed": ms_c, "spur": sp_c, "n_gt": m_c + ms_c}
            )

        p_v1_50 = decode_flux_emb_window(fg1, fl1, em1, v2_4[0], hi_thr=0.50, lo_thr=0.30)
        p_v1_55 = decode_flux_emb_window(fg1, fl1, em1, v2_4[0], hi_thr=0.55, lo_thr=0.32)
        p_v2_50 = decode_flux_emb_window(fg2, fl2, em2, v2_4[0], hi_thr=0.50, lo_thr=0.30)
        p_v2_55 = decode_flux_emb_window(fg2, fl2, em2, v2_4[0], hi_thr=0.55, lo_thr=0.32)
        p_v2e_50 = decode_flux_emb_window(fg2e, fl2e, em2e, v2_4[0], hi_thr=0.50, lo_thr=0.30)
        p_v2e_55 = decode_flux_emb_window(fg2e, fl2e, em2e, v2_4[0], hi_thr=0.55, lo_thr=0.32)
        p_b_50 = decode_flux_emb_window(fg_b, fl_b, em_b, v2_4[0], hi_thr=0.50, lo_thr=0.30)
        p_b_55 = decode_flux_emb_window(fg_b, fl_b, em_b, v2_4[0], hi_thr=0.55, lo_thr=0.32)

        _rec("v1_raw_50_30", p_v1_50)
        _rec("v1_raw_55_32", p_v1_55)
        _rec("v2_raw_50_30", p_v2_50)
        _rec("v2_raw_55_32", p_v2_55)
        _rec("v2_ema_50_30", p_v2e_50)
        _rec("v2_ema_55_32", p_v2e_55)
        _rec("blend_raw_50_30", p_b_50)
        _rec("blend_raw_55_32", p_b_55)

        # Mode-routed v2 check: frozen_v2 for RGB, wise50 for RGBA/P/1
        if mode == "RGB":
            v2_4_f = _load_or_compute_v2_4maps(None, wid, win, rgb, w, v2_froz, device)
            x8_f = build_8ch_window_input(rgb, v2_4_f)
            fg1_f, fl1_f, em1_f = _forward_df(m_v1_raw, x8_f, device)
            fg2_f, fl2_f, em2_f = _forward_df(m_v2_raw, x8_f, device)
            _rec("v1_raw_55_32_mode_routed_v2", decode_flux_emb_window(fg1_f, fl1_f, em1_f, v2_4_f[0], hi_thr=0.55, lo_thr=0.32))
            _rec("v2_raw_55_32_mode_routed_v2", decode_flux_emb_window(fg2_f, fl2_f, em2_f, v2_4_f[0], hi_thr=0.55, lo_thr=0.32))
        else:
            _rec("v1_raw_55_32_mode_routed_v2", p_v1_55)
            _rec("v2_raw_55_32_mode_routed_v2", p_v2_55)

        # Oracle union pool check (v1 alone vs v2 alone vs v1 U v2)
        n_gt_w = res_rows["v1_raw_55_32"][-1]["n_gt"]
        for oname, plist in (("orc_v1_55", p_v1_55), ("orc_v2_55", p_v2_55), ("orc_union_v1_v2_55", list(p_v1_55) + list(p_v2_55))):
            opq = _oracle_pool_pq(parsed, plist, z_arr, win, w)
            if opq is not None:
                oracle_rows[oname].append({"mode": mode, "n_gt": n_gt_w, "pq": opq, "spur": 0, "missed": 0})

        if idx % 30 == 0 or idx == len(win_specs):
            print(f"  progress: {idx}/{len(win_specs)} ({time.time()-t0:.1f}s)", flush=True)

    print("\n================ APPLES-TO-APPLES TEST 0 (EXACT SAME 142 WINDOWS) ================")
    hdr = f"{'Variant':<29} {'MeanPQ':>7} {'MedPQ':>6} {'RGBA':>6} {'RGB':>6} {'P':>6} {'1-bit':>6} {'g12':>6} {'g35':>6} {'g6p':>6} {'Spur':>5} {'Miss':>5}"
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for nm in variants:
        s = _summarize(res_rows[nm])
        summary[nm] = s
        bm = s["by_mode"]
        bk = s["buckets"]
        print(
            f"{nm:<29} {s['mean_pq']:7.4f} {s['median_pq']:6.4f} "
            f"{bm['RGBA']['pq']:6.4f} {bm['RGB']['pq']:6.4f} {bm['P']['pq']:6.4f} {bm['1']['pq']:6.4f} "
            f"{bk['gt_1_2']['pq']:6.4f} {bk['gt_3_5']['pq']:6.4f} {bk['gt_6p']['pq']:6.4f} "
            f"{s['spur_w']:5.2f} {s['miss_w']:5.2f}"
        )

    print("\n================ ORACLE UNION POOL CHECK (v1_55 vs v2_55 vs v1 U v2) ================")
    orc_sum = {}
    for oname in ("orc_v1_55", "orc_v2_55", "orc_union_v1_v2_55"):
        s = _summarize(oracle_rows[oname])
        orc_sum[oname] = s
        bm = s["by_mode"]
        bk = s["buckets"]
        print(
            f"{oname:<29} {s['mean_pq']:7.4f} {s['median_pq']:6.4f} "
            f"{bm['RGBA']['pq']:6.4f} {bm['RGB']['pq']:6.4f} {bm['P']['pq']:6.4f} {bm['1']['pq']:6.4f} "
            f"{bk['gt_1_2']['pq']:6.4f} {bk['gt_3_5']['pq']:6.4f} {bk['gt_6p']['pq']:6.4f}"
        )

    out_payload = {"elapsed_s": round(time.time() - t0, 1), "variants": summary, "oracle_union": orc_sum}
    out_json.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"\nSaved -> {out_json} ({out_payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
