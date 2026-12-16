"""C2 Diverse Architecture Overnight Trainer: Swin-Base (`swin_base_patch4_window7_224.ms_in1k`, MIT, in1k-only) DenseFlux + 16D.

Key design & guardrails:
  * Exact same 8-ch input & 4-head stride=2 output interface (`fg_logit, flux_xy, emb_16, mult2_logit`) as
    `DenseFlux v1/v2`, so tomorrow morning it plugs into C1 fusion in ~35 min with zero new decoder work.
  * Commercial-clean hard license gate: strictly verifies `MIT`/`Apache-2.0`/`BSD-3-Clause` and `in1k`-only
    (zero `in22k`, zero `CC-BY-NC`, zero `AGPL/GPL`).
  * 0 GB new float32 SSD cache: reuses existing `wise50` `.npz` windows (`bakeoff_v2_ft/train_pool` +
    `denseflux_v2/extra_pool`) and computes `wise50` on-the-fly in `bf16` for extra `RGB gt>=6` & `mode='P'` windows.
  * Heavy targeting of `RGB gt>=6` + `mode='P'` (both sampling & loss) + stronger Neighbor-Weighted 16D Push
    (`neighbor_boost=7.0`, `neighbor_scale=24.0`, `w_emb=2.5..3.0`).
  * SSD-safe rolling checkpoints ONLY: `swin_c2_last.pt` (every <=12 min) + `swin_c2_best_ema.pt` (updated on
    per-epoch `b11_eval80` improvement), plus continuous `>= 15 GB` disk guard on `/mnt/e` and `/mnt/c`.
  * Clean `--stop-at-hhmm 05:45` soft stop -> atomic saves -> `b11_eval80` (base + bridge) & 4-mode `Test 0`
    -> writes `MORNING_REPORT_C2.md`.
  * NEVER sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (avoids WSL2 WDDM CUDACachingAllocator assert).
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_bakeoff import (  # noqa: E402
    DEFAULT_B11_WINDOWS_JSON,
    _cache_key,
    _load_or_compute_v2_4maps,
    _load_v2_model,
    _parse_zone,
    _score_window_details,
    apply_flip_aug_denseflux,
    apply_v2_trap1_dropout,
    check_disk_guard,
    load_b11_eval_windows,
    parse_stop_hhmm_deadline,
)
from scripts.train_a100_convnext_v2 import (  # noqa: E402
    DEFAULT_BATCHES,
    atomic_torch_save,
    find,
    sha256_file,
    split_parts,
    validate_train_batches,
)
from scripts.train_denseflux_v2 import (  # noqa: E402
    _atomic_write_json,
    _load_v2_4_from_dual_cache,
)
from scripts.train_phase5_query_inst import _read_rgb_crop  # noqa: E402
from src.click_to_trace import build_8ch_window_input, pad_to_multiple  # noqa: E402
from src.dense_flux_emb import (  # noqa: E402
    build_dense_flux_emb_net,
    build_dense_flux_emb_targets,
    decode_flux_emb_window,
    dense_flux_emb_loss,
)
from src.window_query_segmenter import CONTEXT_PX, WINDOW_H, ScoringWindow, plan_scoring_windows  # noqa: E402


def verify_backbone_license_hard_gate(backbone: str) -> dict[str, str]:
    """Fail-closed license & pretraining check (OSI MIT/Apache-2.0/BSD + in1k ONLY)."""
    import timm

    cfg = timm.get_pretrained_cfg(backbone)
    if cfg is None:
        raise RuntimeError(f"Backbone {backbone} has no pretrained_cfg in timm!")
    lic = str(getattr(cfg, "license", "")).lower().strip()
    url = str(getattr(cfg, "url", "") or getattr(cfg, "hf_hub_id", ""))
    if lic not in ("mit", "apache-2.0", "bsd-3-clause"):
        raise RuntimeError(f"LICENSE GATE REJECTED {backbone}: license='{lic}' is not MIT/Apache-2.0/BSD-3-Clause!")
    if "in1k" not in backbone.lower() or "in22k" in backbone.lower() or "22k" in url.lower() or "clip" in backbone.lower():
        raise RuntimeError(f"PRETRAIN GATE REJECTED {backbone}: must be strictly ImageNet-1k (url={url})!")
    return {"backbone": backbone, "license": lic, "url": url}


def build_zero_disk_c2_pool(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Reuse all existing wise50-cached windows (0 GB new cache) + add on-the-fly RGB gt>=6 & mode='P' windows."""
    v2_manifest_p = Path(args.v2_pool_manifest)
    m = json.loads(v2_manifest_p.read_text(encoding="utf-8"))
    cached_wins = [dict(w) for w in m["windows"]]
    existing_keys = {(str(w["wid"]), int(w["y_score0"])) for w in cached_wins}

    if args.otf_crowded <= 0 and args.otf_palette <= 0:
        print(f"Using {len(cached_wins)} pre-cached wise50 windows (0 GB new SSD cache).", flush=True)
        return cached_wins

    validate_train_batches(DEFAULT_BATCHES)
    mdata = json.loads(Path(args.mode_manifest).read_text(encoding="utf-8"))["wells"]
    p_cands, rgb_crowd_cands = [], []
    for b in DEFAULT_BATCHES:
        csv_p = find(f"train_curves_{b}.csv", args.data_root)
        img_d = find(f"train_images_{b}", args.data_root)
        df = pd.read_csv(csv_p, dtype={"id": str})
        for r in df.itertuples(index=False):
            wid = str(r.id)
            info = mdata.get(wid)
            if info is None:
                continue
            w, h, mode = int(info["w"]), int(info["h"]), str(info["mode"])
            if w > 3840:
                continue
            img_p = os.path.join(img_d, f"{wid}.tif")
            if not os.path.isfile(img_p):
                continue
            n_curves_well = r.curves.count("[[")
            if mode != "P" and not (mode == "RGB" and n_curves_well >= 6):
                continue
            z_arr = _parse_zone(r.zone, w, h)
            wins = plan_scoring_windows(h, z_arr, window_h=WINDOW_H, context=CONTEXT_PX)
            for win in wins:
                if (wid, int(win.y_score0)) in existing_keys:
                    continue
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
                    "n_curves_est": int(n_curves_well),
                    "cache_root": "otf",  # computed on-the-fly in bf16, 0 bytes written to disk!
                }
                if mode == "P":
                    p_cands.append(entry)
                else:
                    rgb_crowd_cands.append(entry)

    rng = np.random.default_rng(args.seed + 303)

    def _pick(lst: list[dict], k: int) -> list[dict]:
        if k <= 0 or not lst:
            return []
        idx = rng.choice(len(lst), size=min(k, len(lst)), replace=False)
        return [lst[int(i)] for i in idx]

    add_p = _pick(p_cands, args.otf_palette)
    add_c = _pick(rgb_crowd_cands, args.otf_crowded)
    pool = cached_wins + add_p + add_c
    print(
        f"Zero-disk C2 pool: cached={len(cached_wins)} + OTF_P={len(add_p)} (avail {len(p_cands)}) "
        f"+ OTF_RGB_gt6={len(add_c)} (avail {len(rgb_crowd_cands)}) => total={len(pool)} windows",
        flush=True,
    )
    return pool


def _eval_b11(model, items: list[dict[str, Any]], cache_dir: Path, device: str, tag: str, *, hi: float = 0.50, lo: float = 0.30, bridge: bool = True) -> dict[str, Any]:
    import torch

    model.eval()
    rows = []
    t0 = time.time()
    for item in items:
        win = item["win"]
        rgb = _read_rgb_crop(item["path"], win.y_ctx0, win.y_ctx1, item["w"])
        v2_4 = _load_or_compute_v2_4maps(cache_dir, item["wid"], win, rgb, item["w"], None, device)
        x8 = build_8ch_window_input(rgb, v2_4)
        x_pad, oh, ow = pad_to_multiple(x8, multiple=32, pad_val=0.0)
        h2, w2 = int(math.ceil(oh / 2)), int(math.ceil(ow / 2))
        x_t = torch.from_numpy(x_pad[None]).to(device, dtype=torch.float32)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(x_t)
        fg_p = torch.sigmoid(out["fg_logit"][0, 0, :h2, :w2].float()).cpu().numpy()
        flux = out["flux_xy"][0, :, :h2, :w2].float().cpu().numpy()
        emb = out["emb_16"][0, :, :h2, :w2].float().cpu().numpy()
        pred = decode_flux_emb_window(fg_p, flux, emb, v2_4[0], hi_thr=hi, lo_thr=lo, bridge_mode=bridge)
        det = _score_window_details(item["parsed_curves"], pred, item["z_arr"], win, item["w"])
        if det is None:
            continue
        pq, matched, missed, spur = det
        rows.append({"wid": item["wid"], "mode": item["mode"], "pq": pq, "matched": matched, "missed": missed, "spur": spur, "n_gt": matched + missed})

    pqs = [r["pq"] for r in rows]

    def _b(fn):
        s = [r["pq"] for r in rows if fn(r)]
        return {"n": len(s), "pq": round(float(np.mean(s)), 4)} if s else None

    rep = {
        "tag": tag,
        "bridge": bool(bridge),
        "hi_thr": hi,
        "lo_thr": lo,
        "n_windows": len(rows),
        "elapsed_s": round(time.time() - t0, 1),
        "mean_pq": round(float(np.mean(pqs)), 4) if pqs else 0.0,
        "median_pq": round(float(np.median(pqs)), 4) if pqs else 0.0,
        "spur_per_win": round(float(np.mean([r["spur"] for r in rows])), 3) if rows else 0.0,
        "miss_per_win": round(float(np.mean([r["missed"] for r in rows])), 3) if rows else 0.0,
        "buckets": {
            "gt_1_2": _b(lambda r: 1 <= r["n_gt"] <= 2),
            "gt_3_5": _b(lambda r: 3 <= r["n_gt"] <= 5),
            "gt_6p": _b(lambda r: r["n_gt"] >= 6),
        },
        "by_mode": {m: _b(lambda r, _m=m: r["mode"] == _m) for m in ("RGBA", "RGB", "P", "1", "L") if any(r["mode"] == m for r in rows)},
    }
    print(
        f"[{tag} hi={hi}/lo={lo} br={int(bridge)}] PQ={rep['mean_pq']:.4f} med={rep['median_pq']:.4f} "
        f"spur={rep['spur_per_win']:.2f} miss={rep['miss_per_win']:.2f} "
        f"buckets={rep['buckets']} by_mode={rep['by_mode']} ({rep['elapsed_s']}s)",
        flush=True,
    )
    return rep


def _eval_test0(model, v2_model, args: argparse.Namespace, tag: str, *, hi: float = 0.50, lo: float = 0.30, bridge: bool = True) -> dict[str, Any]:
    import torch
    import scripts.kaggle_phase4b_b11_dev280 as p4b

    df12 = pd.read_csv(find("train_curves_b12.csv", args.data_root), dtype={"id": str})
    _, _, dev280, holdout135 = p4b.split_b12_cohorts(df12, seed=2026)
    assert len(holdout135) == 135
    b12_img = find("train_images_b12", args.data_root)

    by_m: dict[str, list[Any]] = {"RGBA": [], "RGB": [], "P": [], "1": []}
    for r in dev280.itertuples(index=False):
        wid = str(r.id)
        img_p = os.path.join(b12_img, f"{wid}.tif")
        with Image.open(img_p) as im:
            m = str(im.mode)
            w, h = im.size
        if m in by_m and len(by_m[m]) < 18:
            by_m[m].append((wid, img_p, m, w, h, r.curves, r.zone))

    model.eval()
    rows = []
    t0 = time.time()
    for _m, wells in by_m.items():
        for wid, img_p, mode, w, h, c_str, z_str in wells:
            z_arr = _parse_zone(z_str, w, h)
            wins = plan_scoring_windows(h, z_arr, window_h=WINDOW_H, context=CONTEXT_PX)
            if not wins:
                continue
            picks = [wins[len(wins) // 3], wins[(2 * len(wins)) // 3]] if len(wins) >= 2 else [wins[0]]
            parsed = [split_parts(c) for c in json.loads(c_str)]
            for win in picks:
                rgb = _read_rgb_crop(img_p, win.y_ctx0, win.y_ctx1, w)
                v2_4 = _load_or_compute_v2_4maps(None, wid, win, rgb, w, v2_model, args.device)
                x8 = build_8ch_window_input(rgb, v2_4)
                x_pad, oh, ow = pad_to_multiple(x8, multiple=32, pad_val=0.0)
                h2, w2 = int(math.ceil(oh / 2)), int(math.ceil(ow / 2))
                x_t = torch.from_numpy(x_pad[None]).to(args.device, dtype=torch.float32)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                    out = model(x_t)
                fg_p = torch.sigmoid(out["fg_logit"][0, 0, :h2, :w2].float()).cpu().numpy()
                flux = out["flux_xy"][0, :, :h2, :w2].float().cpu().numpy()
                emb = out["emb_16"][0, :, :h2, :w2].float().cpu().numpy()
                pred = decode_flux_emb_window(fg_p, flux, emb, v2_4[0], hi_thr=hi, lo_thr=lo, bridge_mode=bridge)
                det = _score_window_details(parsed, pred, z_arr, win, w)
                if det is None:
                    continue
                pq, matched, missed, spur = det
                rows.append({"wid": wid, "mode": mode, "pq": pq, "matched": matched, "missed": missed, "spur": spur, "n_gt": matched + missed})

    pqs = [r["pq"] for r in rows]

    def _b(fn):
        s = [r["pq"] for r in rows if fn(r)]
        return {"n": len(s), "pq": round(float(np.mean(s)), 4)} if s else None

    rep = {
        "tag": tag,
        "bridge": bool(bridge),
        "n_windows": len(rows),
        "elapsed_s": round(time.time() - t0, 1),
        "mean_pq": round(float(np.mean(pqs)), 4) if pqs else 0.0,
        "median_pq": round(float(np.median(pqs)), 4) if pqs else 0.0,
        "spur_per_win": round(float(np.mean([r["spur"] for r in rows])), 3) if rows else 0.0,
        "miss_per_win": round(float(np.mean([r["missed"] for r in rows])), 3) if rows else 0.0,
        "buckets": {
            "gt_1_2": _b(lambda r: 1 <= r["n_gt"] <= 2),
            "gt_3_5": _b(lambda r: 3 <= r["n_gt"] <= 5),
            "gt_6p": _b(lambda r: r["n_gt"] >= 6),
        },
        "by_mode": {m: _b(lambda r, _m=m: r["mode"] == _m) for m in ("RGBA", "RGB", "P", "1") if any(r["mode"] == m for r in rows)},
    }
    print(
        f"[Test0 {tag}] n={rep['n_windows']} PQ={rep['mean_pq']:.4f} med={rep['median_pq']:.4f} "
        f"spur={rep['spur_per_win']:.2f} miss={rep['miss_per_win']:.2f}\n"
        f"  buckets={rep['buckets']} by_mode={rep['by_mode']} ({rep['elapsed_s']}s)",
        flush=True,
    )
    return rep


def main() -> None:
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.65, 0)

    ap = argparse.ArgumentParser(description="C2 Swin-Base Diverse DenseFlux + 16D Trainer")
    ap.add_argument("--backbone", default="swin_base_patch4_window7_224.ms_in1k")
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--mode-manifest", default="/home/adamp/rogii_runs/b01_b10_tiff_modes.json")
    ap.add_argument("--base-cache-dir", default="/mnt/e/rogii_cache/bakeoff_v2_ft")
    ap.add_argument("--extra-cache-dir", default="/mnt/e/rogii_cache/denseflux_v2/extra_pool")
    ap.add_argument("--v2-pool-manifest", default="/mnt/e/rogii_cache/denseflux_v2/v2_pool_manifest.json")
    ap.add_argument("--v2-weights", default="/mnt/e/rogii_cache/v2_bilevel_ft/convnext_tiny_v2_wise_ft_50.pt")
    ap.add_argument("--out-dir", default="/mnt/e/rogii_cache/c2_swin_denseflux")
    ap.add_argument("--otf-crowded", type=int, default=3000, help="Extra on-the-fly RGB gt>=6 windows (0 GB SSD)")
    ap.add_argument("--otf-palette", type=int, default=1500, help="Extra on-the-fly mode=P windows (0 GB SSD)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-enc", type=float, default=6.0e-5)
    ap.add_argument("--lr-dec", type=float, default=3.0e-4)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--p-v2-drop", type=float, default=0.25)
    ap.add_argument("--neighbor-boost", type=float, default=7.0)
    ap.add_argument("--neighbor-scale", type=float, default=24.0)
    ap.add_argument("--w-emb", type=float, default=2.6)
    ap.add_argument("--w-hn", type=float, default=4.0)
    ap.add_argument("--w-mult2", type=float, default=0.85)
    ap.add_argument("--stop-at-hhmm", default="05:45")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--smoke-steps", type=int, default=0, help="If >0, run quick N-step smoke benchmark and exit")
    ap.add_argument("--ckpt-every-min", type=float, default=12.0)
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    # 0) Hard license & disk gate
    lic_info = verify_backbone_license_hard_gate(args.backbone)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = check_disk_guard(args.min_free_gb)
    t_start = time.time()
    d_min = t_start + float(args.max_minutes) * 60.0 if args.max_minutes > 0 else float("inf")
    d_wall = parse_stop_hhmm_deadline(args.stop_at_hhmm) if args.smoke_steps <= 0 else float("inf")
    deadline = min(d_min, d_wall)
    print(
        f"=== C2 Diverse DenseFlux Start | backbone={lic_info['backbone']} ({lic_info['license']}, in1k-only) "
        f"| free={free_gb} | deadline={datetime.fromtimestamp(deadline).strftime('%Y-%m-%d %H:%M:%S') if math.isfinite(deadline) else 'smoke'} ===",
        flush=True,
    )

    pool = build_zero_disk_c2_pool(args)
    base_pool_dir = Path(args.base_cache_dir) / "train_pool"
    extra_pool_dir = Path(args.extra_cache_dir)

    needed_batches = sorted({p["batch"] for p in pool})
    validate_train_batches(needed_batches)
    well_meta: dict[str, tuple[list[list[np.ndarray]], np.ndarray]] = {}
    wh_by_wid = {p["wid"]: (p["w"], p["h"]) for p in pool}
    needed_wids = set(wh_by_wid.keys())
    for b in needed_batches:
        df = pd.read_csv(find(f"train_curves_{b}.csv", args.data_root), dtype={"id": str})
        for r in df.itertuples(index=False):
            wid = str(r.id)
            if wid in needed_wids:
                w_h, h_h = wh_by_wid[wid]
                well_meta[wid] = ([split_parts(c) for c in json.loads(r.curves)], _parse_zone(r.zone, w_h, h_h))
    print(f"Loaded GT for {len(well_meta)} unique b01..b10 wells ({len(pool)} windows).", flush=True)

    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False

    # Heavy sampling upweighting on mode='P' & RGB gt>=6
    weights = np.ones(len(pool), dtype=np.float64)
    for i, e in enumerate(pool):
        if e["mode"] == "P":
            weights[i] *= 2.8
        elif e["mode"] == "RGB" and int(e.get("n_curves_est", 0)) >= 6:
            weights[i] *= 2.6
        elif e["mode"] in ("1", "L"):
            weights[i] *= 1.4
        elif int(e.get("n_curves_est", 0)) >= 6:
            weights[i] *= 1.8
    probs = weights / weights.sum()

    # Keep wise50 model resident in bf16 ONLY if we have on-the-fly windows
    has_otf = any(e.get("cache_root") == "otf" for e in pool)
    v2_otf_model = _load_v2_model(args.v2_weights, args.device) if has_otf else None

    total_opt_steps = max(1, (len(pool) * args.epochs) // max(1, args.grad_accum))
    net = build_dense_flux_emb_net(backbone=args.backbone, pretrained=True, emb_dim=16, grad_checkpointing=True).to(args.device)

    enc_d, enc_nd, dec_d, dec_nd = [], [], [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = n.startswith("encoder.")
        is_d = p.ndim >= 2
        if is_enc and is_d:
            enc_d.append(p)
        elif is_enc and not is_d:
            enc_nd.append(p)
        elif not is_enc and is_d:
            dec_d.append(p)
        else:
            dec_nd.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": enc_d, "lr": args.lr_enc, "weight_decay": 2e-2},
            {"params": enc_nd, "lr": args.lr_enc, "weight_decay": 0.0},
            {"params": dec_d, "lr": args.lr_dec, "weight_decay": 1e-2},
            {"params": dec_nd, "lr": args.lr_dec, "weight_decay": 0.0},
        ]
    )
    warm = max(30, int(round(0.06 * total_opt_steps)))

    def _lr_lam(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(max(1, warm))
        prog = min(1.0, max(0.0, float(step - warm) / float(max(1, total_opt_steps - warm))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lam)
    ema_net = copy.deepcopy(net).eval()
    for pe in ema_net.parameters():
        pe.requires_grad_(False)

    last_ckpt_p = out_dir / "swin_c2_last.pt"
    best_ema_p = out_dir / "swin_c2_best_ema.pt"
    start_ep = 0
    opt_steps = 0
    seen_wins = 0
    oom_skips = 0
    best_b11_pq = -1.0
    rng = np.random.default_rng(args.seed)

    if args.resume and last_ckpt_p.is_file():
        ck = torch.load(last_ckpt_p, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["raw_model"], strict=True)
        ema_net.load_state_dict(ck["model"], strict=True)
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        start_ep = int(ck.get("epoch", 0))
        opt_steps = int(ck.get("opt_steps", 0))
        seen_wins = int(ck.get("seen_wins", 0))
        best_b11_pq = float(ck.get("best_b11_pq", -1.0))
        print(f"Resumed C2 Swin from {last_ckpt_p} (ep={start_ep}, step={opt_steps}, seen={seen_wins}, best_b11={best_b11_pq:.4f})", flush=True)
        del ck

    def _save_state(path: Path, ep_i: int, include_opt: bool = True) -> None:
        check_disk_guard(args.min_free_gb)
        payload: dict[str, Any] = {
            "arch": "c2_swin_denseflux",
            "backbone": args.backbone,
            "license": lic_info["license"],
            "epoch": ep_i,
            "opt_steps": opt_steps,
            "seen_wins": seen_wins,
            "best_b11_pq": best_b11_pq,
            "model": ema_net.state_dict(),
            "raw_model": net.state_dict(),
            "v2_weights": args.v2_weights,
        }
        if include_opt:
            payload["opt"] = opt.state_dict()
            payload["sched"] = sched.state_dict()
        atomic_torch_save(payload, path)

    b11_items = load_b11_eval_windows(args.data_root, DEFAULT_B11_WINDOWS_JSON)
    b11_cache_dir = Path(args.base_cache_dir) / "b11_eval80"
    epoch_evals: list[dict[str, Any]] = []

    t_train = time.time()
    last_ckpt_t = time.time()
    acc_cnt = 0
    loss_hist: list[float] = []
    stop_now = False
    use_amp = args.device.startswith("cuda") and torch.cuda.is_available()
    opt.zero_grad(set_to_none=True)

    for ep in range(start_ep, args.epochs):
        if stop_now:
            break
        order = rng.choice(len(pool), size=len(pool), replace=False, p=probs)
        for idx_i, pi in enumerate(order.tolist(), 1):
            if args.smoke_steps > 0 and opt_steps >= args.smoke_steps:
                stop_now = True
                break
            if time.time() >= deadline and acc_cnt == 0:
                print(f"Soft-stop deadline reached cleanly at ep={ep+1}, step={opt_steps}, seen={seen_wins}.", flush=True)
                stop_now = True
                break

            e = pool[pi]
            wid = e["wid"]
            win = ScoringWindow(0, e["y_score0"], e["y_score1"], e["y_ctx0"], e["y_ctx1"])
            parsed, z_arr = well_meta[wid]
            rgb = _read_rgb_crop(e["path"], win.y_ctx0, win.y_ctx1, e["w"])
            if e.get("cache_root") == "otf":
                v2_4 = _load_or_compute_v2_4maps(None, wid, win, rgb, e["w"], v2_otf_model, args.device)
            else:
                v2_4 = _load_v2_4_from_dual_cache(base_pool_dir, extra_pool_dir, e, (rgb.shape[0], rgb.shape[1]))
            x8 = build_8ch_window_input(rgb, v2_4)

            do_h = rng.random() < 0.5
            do_v = rng.random() < 0.5
            if e["mode"] not in ("1", "L") and rng.random() < 0.40:
                perm = rng.permutation(3)
                x8 = x8.copy()
                x8[:3] = x8[perm]
            x8 = apply_v2_trap1_dropout(x8, rng, p_drop=args.p_v2_drop)

            tg = build_dense_flux_emb_targets(parsed, z_arr, win, e["w"], rgb)
            x8, tg = apply_flip_aug_denseflux(x8, tg, do_h, do_v)
            x_pad, _, _ = pad_to_multiple(x8, multiple=32, pad_val=0.0)
            x_t = torch.from_numpy(x_pad[None]).to(args.device, dtype=torch.float32)
            tg_t = {k: torch.from_numpy(v).to(args.device) for k, v in tg.items() if isinstance(v, np.ndarray)}

            # Extra emphasis on crowded windows (gt >= 6) & palette scans
            is_crowd = int(tg["n_curves"]) >= 6
            w_emb_eff = float(args.w_emb) * (1.20 if is_crowd else 1.0)
            w_m2_eff = float(args.w_mult2) * (1.25 if is_crowd else 1.0)
            win_scale = 1.20 if (is_crowd or e["mode"] == "P") else 1.0

            net.train()
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = net(x_t)
                    loss, met = dense_flux_emb_loss(
                        out,
                        tg_t,
                        neighbor_scale=args.neighbor_scale,
                        neighbor_boost=args.neighbor_boost,
                        w_emb=w_emb_eff,
                        w_hn=args.w_hn,
                        w_mult2=w_m2_eff,
                    )
                    loss = loss * win_scale
                (loss / float(args.grad_accum)).backward()
                acc_cnt += 1
                seen_wins += 1
                loss_hist.append(met["loss"])
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    oom_skips += 1
                    opt.zero_grad(set_to_none=True)
                    acc_cnt = 0
                    torch.cuda.empty_cache()
                    print(f"  [OOM skip #{oom_skips}] wid={wid} w={e['w']}", flush=True)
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
                        pe.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)

                if args.smoke_steps > 0 or opt_steps % 50 == 0:
                    el_m = (time.time() - t_train) / 60.0
                    s_w = (time.time() - t_train) / max(1, seen_wins)
                    vram = torch.cuda.max_memory_allocated(args.device) / (1024.0 ** 3) if use_amp else 0.0
                    print(
                        f"  [c2_swin ep={ep+1} {idx_i}/{len(pool)} step={opt_steps}] "
                        f"loss={np.mean(loss_hist[-80:]):.4f} last={met} "
                        f"lr={sched.get_last_lr()[1]:.2e} {s_w:.2f}s/w vram={vram:.2f}GB oom={oom_skips} ({el_m:.1f}m)",
                        flush=True,
                    )

                if args.smoke_steps <= 0 and (time.time() - last_ckpt_t) >= float(args.ckpt_every_min) * 60.0:
                    _save_state(last_ckpt_p, ep, include_opt=True)
                    last_ckpt_t = time.time()
                    print(f"  [atomic ckpt] saved -> {last_ckpt_p} (step={opt_steps}, seen={seen_wins})", flush=True)

        if args.smoke_steps > 0:
            break

        # End-of-epoch quick b11_eval80 -> update rolling best_ema.pt ONLY (saves SSD!)
        if not stop_now:
            r_raw = _eval_b11(net, b11_items, b11_cache_dir, args.device, f"ep{ep+1}_raw", hi=0.50, lo=0.30, bridge=True)
            r_ema = _eval_b11(ema_net, b11_items, b11_cache_dir, args.device, f"ep{ep+1}_ema", hi=0.50, lo=0.30, bridge=True)
            ep_best = max(r_raw["mean_pq"], r_ema["mean_pq"])
            epoch_evals.append({"epoch": ep + 1, "raw": r_raw, "ema": r_ema})
            if ep_best > best_b11_pq:
                best_b11_pq = ep_best
                _save_state(best_ema_p, ep + 1, include_opt=False)
                print(f"  [NEW BEST b11_eval80={best_b11_pq:.4f}] updated -> {best_ema_p}", flush=True)
            _save_state(last_ckpt_p, ep + 1, include_opt=True)

    if args.smoke_steps > 0:
        vram = torch.cuda.max_memory_allocated(args.device) / (1024.0 ** 3) if use_amp else 0.0
        s_w = (time.time() - t_train) / max(1, seen_wins)
        print(
            f"=== C2 SMOKE PASSED | steps={opt_steps} seen={seen_wins} s/win={s_w:.2f} "
            f"peak_vram={vram:.2f}GB oom={oom_skips} free={check_disk_guard(args.min_free_gb)} ===",
            flush=True,
        )
        return

    # Flush partial grad accumulation cleanly
    if acc_cnt > 0:
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        opt_steps += 1
        with torch.no_grad():
            for pe, p in zip(ema_net.parameters(), net.parameters()):
                pe.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)

    # Atomic rolling final save (`swin_c2_last.pt` only + update `swin_c2_best_ema.pt` if improved!)
    _save_state(last_ckpt_p, args.epochs, include_opt=True)
    print(f"=== C2 Swin TRAINING DONE: steps={opt_steps} seen={seen_wins} oom={oom_skips} ({(time.time()-t_train)/60:.1f}m) ===", flush=True)

    # Post-stop full b11_eval80 (base + bridge) + 4-mode Test 0 on b12-dev280
    print("\n=== Running post-stop b11_eval80 & 4-mode Test 0 evaluations ===", flush=True)
    b11_eval = {
        "raw_50_30_bridge": _eval_b11(net, b11_items, b11_cache_dir, args.device, "c2_raw", hi=0.50, lo=0.30, bridge=True),
        "raw_55_32_base": _eval_b11(net, b11_items, b11_cache_dir, args.device, "c2_raw", hi=0.55, lo=0.32, bridge=False),
        "ema_50_30_bridge": _eval_b11(ema_net, b11_items, b11_cache_dir, args.device, "c2_ema", hi=0.50, lo=0.30, bridge=True),
        "ema_55_32_base": _eval_b11(ema_net, b11_items, b11_cache_dir, args.device, "c2_ema", hi=0.55, lo=0.32, bridge=False),
    }
    _atomic_write_json(out_dir / "c2_b11_eval.json", b11_eval)

    fin_best = max(b11_eval["raw_50_30_bridge"]["mean_pq"], b11_eval["ema_50_30_bridge"]["mean_pq"])
    if fin_best >= best_b11_pq or not best_ema_p.is_file():
        best_b11_pq = max(best_b11_pq, fin_best)
        _save_state(best_ema_p, args.epochs, include_opt=False)

    if v2_otf_model is None:
        v2_otf_model = _load_v2_model(args.v2_weights, args.device)
    t0_raw = _eval_test0(net, v2_otf_model, args, "c2_raw_bridge", hi=0.50, lo=0.30, bridge=True)
    t0_ema = _eval_test0(ema_net, v2_otf_model, args, "c2_ema_bridge", hi=0.50, lo=0.30, bridge=True)
    _atomic_write_json(out_dir / "c2_test0_raw.json", t0_raw)
    _atomic_write_json(out_dir / "c2_test0_ema.json", t0_ema)

    summary = {
        "backbone": args.backbone,
        "license": lic_info["license"],
        "opt_steps": opt_steps,
        "seen_wins": seen_wins,
        "oom_skips": oom_skips,
        "train_min": round((time.time() - t_train) / 60.0, 2),
        "total_min": round((time.time() - t_start) / 60.0, 2),
        "pool_size": len(pool),
        "best_b11_pq": round(best_b11_pq, 4),
        "last_sha256": sha256_file(last_ckpt_p),
        "best_ema_sha256": sha256_file(best_ema_p),
        "epoch_evals": epoch_evals,
        "b11_eval": {k: v["mean_pq"] for k, v in b11_eval.items()},
        "test0_raw": t0_raw,
        "test0_ema": t0_ema,
        "free_gb_end": check_disk_guard(args.min_free_gb),
    }
    _atomic_write_json(out_dir / "c2_train_summary.json", summary)

    md = [
        f"# C2 Diverse Swin-Base DenseFlux Morning Report ({datetime.now().strftime('%Y-%m-%d %H:%M')})",
        "",
        f"- Backbone: `{args.backbone}` (`{lic_info['license']}`, `in1k`-only)",
        f"- Steps: `{opt_steps}` (`seen_wins={seen_wins}`, `oom_skips={oom_skips}`, `train_min={summary['train_min']}m`)",
        f"- Checkpoints on `E:`: `swin_c2_last.pt` (`{summary['last_sha256'][:12]}`), `swin_c2_best_ema.pt` (`{summary['best_ema_sha256'][:12]}`)",
        f"- Disk free at end: `{summary['free_gb_end']}`",
        "",
        "## b11_eval80 (80 held-out b11 windows)",
        f"- `raw_50_30_bridge`: **{b11_eval['raw_50_30_bridge']['mean_pq']:.4f}** (gt6p={b11_eval['raw_50_30_bridge']['buckets']['gt_6p']})",
        f"- `ema_50_30_bridge`: **{b11_eval['ema_50_30_bridge']['mean_pq']:.4f}** (gt6p={b11_eval['ema_50_30_bridge']['buckets']['gt_6p']})",
        f"- `raw_55_32_base`:   `{b11_eval['raw_55_32_base']['mean_pq']:.4f}` | `ema_55_32_base`: `{b11_eval['ema_55_32_base']['mean_pq']:.4f}`",
        "",
        "## 4-Mode Test 0 on b12-dev280 (142 windows, holdout135 100% locked)",
        f"- `c2_raw_bridge`: **{t0_raw['mean_pq']:.4f}** | modes={t0_raw['by_mode']} | buckets={t0_raw['buckets']}",
        f"- `c2_ema_bridge`: **{t0_ema['mean_pq']:.4f}** | modes={t0_ema['by_mode']} | buckets={t0_ema['buckets']}",
    ]
    (out_dir / "MORNING_REPORT_C2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"=== C2 COMPLETE | report -> {out_dir / 'MORNING_REPORT_C2.md'} ===", flush=True)


if __name__ == "__main__":
    main()
