"""DenseFlux v2 Targeted Scaling Trainer (Reuses existing 9,000 `wise50` cache + adds targeted `P`/`gt>=6` windows).

Guarantees:
  * NEVER overwrites original `overnight_winner/denseflux_final.pt`, `wise50`, or `df_fusion_v1/`.
  * Strictly `b01..b10` training windows ONLY (`validate_train_batches`, `holdout135` 100% untouched).
  * Reuses all 9,000 existing `.npz` files in `/mnt/e/rogii_cache/bakeoff_v2_ft/train_pool/` (read-only),
    and caches ONLY new targeted windows (`mode='P'` + `gt>=6` + `mode='1'`/`RGB`) into `out_dir/extra_pool/`.
  * Full `--resume` support with atomic `<= 12 min` checkpoints (`denseflux_v2_last.pt`).
  * Soft-stop at `--stop-at-hhmm 05:45`: finishes current optimizer step, saves `last.pt` + `ema.pt` + `final.pt`,
    then runs `b11_eval80` (`50/30` + `55/32`, raw & ema) and 4-mode `Test 0` on `b12-dev280` (`n=142`, raw & ema).
  * Continuous `>= 15 GB` disk guard on BOTH `/mnt/e` and `/mnt/c`.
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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
from scripts.train_phase5_query_inst import _read_rgb_crop  # noqa: E402
from src.click_to_trace import build_8ch_window_input, pad_to_multiple  # noqa: E402
from src.dense_flux_emb import (  # noqa: E402
    build_dense_flux_emb_net,
    build_dense_flux_emb_targets,
    decode_flux_emb_window,
    dense_flux_emb_loss,
)
from src.window_query_segmenter import CONTEXT_PX, WINDOW_H, ScoringWindow, plan_scoring_windows  # noqa: E402


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def build_targeted_v2_pool(
    args: argparse.Namespace,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Reuse all 9,000 existing `wise50` windows + add targeted `mode='P'` & `gt>=6` windows from `b01..b10`."""
    manifest_p = out_dir / "v2_pool_manifest.json"
    extra_pool_dir = out_dir / "extra_pool"
    base_pool_dir = Path(args.base_cache_dir) / "train_pool"
    base_manifest_p = Path(args.base_cache_dir) / "train_pool_manifest.json"

    if manifest_p.is_file():
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        if m.get("complete") and len(m.get("windows", [])) >= 12000:
            print(f"Reusing complete v2_pool_manifest ({len(m['windows'])} windows, modes={m.get('mode_counts')})", flush=True)
            return m["windows"]

    base_manifest = json.loads(base_manifest_p.read_text(encoding="utf-8"))
    base_wins = list(base_manifest["windows"])
    existing_keys = {(str(w["wid"]), int(w["y_score0"])) for w in base_wins}
    print(f"Base wise50 cache loaded: {len(base_wins)} windows (modes={base_manifest.get('mode_counts')})", flush=True)

    # Scan b01..b10 strictly for NEW targeted windows
    validate_train_batches(DEFAULT_BATCHES)
    mdata = json.loads(Path(args.mode_manifest).read_text(encoding="utf-8"))["wells"]
    p_cands, crowd_cands, one_cands, rgb_cands = [], [], [], []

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
            z_arr = _parse_zone(r.zone, w, h)
            wins = plan_scoring_windows(h, z_arr, window_h=WINDOW_H, context=CONTEXT_PX)
            if not wins:
                continue
            n_curves_well = r.curves.count("[[")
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
                    "cache_root": "extra",
                }
                if mode == "P":
                    p_cands.append(entry)
                elif n_curves_well >= 6:
                    crowd_cands.append(entry)
                elif mode in ("1", "L"):
                    one_cands.append(entry)
                else:
                    rgb_cands.append(entry)

    rng = np.random.default_rng(args.seed + 101)

    def _pick(lst: list[dict], k: int) -> list[dict]:
        if k <= 0 or not lst:
            return []
        idx = rng.choice(len(lst), size=min(k, len(lst)), replace=False)
        return [lst[int(i)] for i in idx]

    add_p = _pick(p_cands, args.add_palette)
    add_crowd = _pick(crowd_cands, args.add_crowded)
    add_one = _pick(one_cands, args.add_bilevel)
    add_rgb = _pick(rgb_cands, args.add_rgb)
    new_wins = add_p + add_crowd + add_one + add_rgb
    print(
        f"Selected {len(new_wins)} NEW b01..b10 windows: "
        f"P={len(add_p)} (avail {len(p_cands)}), gt>=6={len(add_crowd)} (avail {len(crowd_cands)}), "
        f"1/L={len(add_one)}, RGB={len(add_rgb)}",
        flush=True,
    )

    # Precompute wise50 4-maps ONLY for new_wins into extra_pool_dir (atomic + resumable + disk guard)
    extra_pool_dir.mkdir(parents=True, exist_ok=True)
    need_compute = [e for e in new_wins if not (extra_pool_dir / _cache_key(e["wid"], e["y_score0"])).is_file()]
    print(f"New windows needing wise50 v2_4maps: {len(need_compute)}/{len(new_wins)}", flush=True)
    if need_compute:
        import torch

        check_disk_guard(args.min_free_gb)
        v2_model = _load_v2_model(args.v2_weights, args.device)
        t0 = time.time()
        # Sort by well ID so TIFF strip cache stays warm per well!
        need_compute.sort(key=lambda e: (e["wid"], e["y_score0"]))
        for i, e in enumerate(need_compute, 1):
            win = ScoringWindow(0, e["y_score0"], e["y_score1"], e["y_ctx0"], e["y_ctx1"])
            rgb = _read_rgb_crop(e["path"], win.y_ctx0, win.y_ctx1, e["w"])
            _load_or_compute_v2_4maps(extra_pool_dir, e["wid"], win, rgb, e["w"], v2_model, args.device)
            if i == 1 or i % 250 == 0 or i == len(need_compute):
                free_info = check_disk_guard(args.min_free_gb)
                rate = i / max(1e-3, time.time() - t0)
                eta_m = (len(need_compute) - i) / max(1e-3, rate) / 60.0
                print(f"  [extra_pool {i}/{len(need_compute)}] {rate:.1f} win/s eta={eta_m:.1f}m free={free_info}", flush=True)
        del v2_model
        torch.cuda.empty_cache()
        gc.collect()

    all_wins = []
    for w in base_wins:
        wc = dict(w)
        wc["cache_root"] = "base"
        all_wins.append(wc)
    all_wins.extend(new_wins)

    mode_counts: dict[str, int] = {}
    crowd_cnt = 0
    for w in all_wins:
        m = str(w["mode"])
        mode_counts[m] = mode_counts.get(m, 0) + 1
        if int(w.get("n_curves_est", 0)) >= 6:
            crowd_cnt += 1

    _atomic_write_json(
        manifest_p,
        {
            "complete": True,
            "v2_weights": args.v2_weights,
            "v2_sha256": sha256_file(Path(args.v2_weights)),
            "n_base": len(base_wins),
            "n_extra": len(new_wins),
            "n_total": len(all_wins),
            "n_crowded_ge6": crowd_cnt,
            "mode_counts": mode_counts,
            "windows": all_wins,
        },
    )
    print(f"=== V2 POOL READY: total={len(all_wins)} modes={mode_counts} gt>=6={crowd_cnt} ===", flush=True)
    return all_wins


def _load_v2_4_from_dual_cache(base_dir: Path, extra_dir: Path, entry: dict[str, Any], rgb_shape: tuple[int, int]) -> np.ndarray:
    key = _cache_key(entry["wid"], entry["y_score0"])
    p = (extra_dir / key) if entry.get("cache_root") == "extra" else (base_dir / key)
    if not p.is_file():
        p_alt = (base_dir / key) if entry.get("cache_root") == "extra" else (extra_dir / key)
        p = p_alt
    with np.load(p) as z:
        arr = z["v2_u8"]
    if arr.shape != (4, rgb_shape[0], rgb_shape[1]):
        raise RuntimeError(f"v2 cache shape mismatch for {key}: {arr.shape} vs {rgb_shape}")
    return arr.astype(np.float32) * (1.0 / 255.0)


def _eval_denseflux_b11(model, items: list[dict[str, Any]], cache_dir: Path, device: str, tag: str, hi: float, lo: float) -> dict[str, Any]:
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
        pred = decode_flux_emb_window(fg_p, flux, emb, v2_4[0], hi_thr=hi, lo_thr=lo)
        det = _score_window_details(item["parsed_curves"], pred, item["z_arr"], win, item["w"])
        if det is None:
            continue
        pq, matched, missed, spur = det
        rows.append(
            {
                "wid": item["wid"],
                "mode": item["mode"],
                "pq": pq,
                "matched": matched,
                "missed": missed,
                "spur": spur,
                "n_gt": matched + missed,
            }
        )
    pqs = [r["pq"] for r in rows]

    def _b(fn):
        s = [r["pq"] for r in rows if fn(r)]
        return {"n": len(s), "pq": round(float(np.mean(s)), 4)} if s else None

    rep = {
        "tag": tag,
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
        f"[{tag} hi={hi}/lo={lo}] PQ={rep['mean_pq']:.4f} med={rep['median_pq']:.4f} "
        f"spur={rep['spur_per_win']:.2f} miss={rep['miss_per_win']:.2f} "
        f"buckets={rep['buckets']} by_mode={rep['by_mode']} ({rep['elapsed_s']}s)",
        flush=True,
    )
    return rep


def _eval_denseflux_test0_dev280(model, v2_model, args: argparse.Namespace, tag: str, hi: float = 0.55, lo: float = 0.32) -> dict[str, Any]:
    """Exact 4-mode Test 0 on b12-dev280 (`n=142`, holdout135 100% untouched) matching overnight_winner."""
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
    for m, wells in by_m.items():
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
                pred = decode_flux_emb_window(fg_p, flux, emb, v2_4[0], hi_thr=hi, lo_thr=lo)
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
    import torch

    ap = argparse.ArgumentParser(description="DenseFlux v2 Targeted Warm-Start Trainer + Eval")
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--mode-manifest", default="/mnt/e/rogii_cache/v2_bilevel_ft/tiff_modes_b01_b10.json")
    ap.add_argument("--base-cache-dir", default="/mnt/e/rogii_cache/bakeoff_v2_ft")
    ap.add_argument("--v2-weights", default="/mnt/e/rogii_cache/v2_bilevel_ft/convnext_tiny_v2_wise_ft_50.pt")
    ap.add_argument("--init-weights", default="/mnt/e/rogii_cache/overnight_winner/denseflux_final.pt")
    ap.add_argument("--out-dir", default="/mnt/e/rogii_cache/denseflux_v2")
    ap.add_argument("--add-palette", type=int, default=2500)
    ap.add_argument("--add-crowded", type=int, default=2500)
    ap.add_argument("--add-bilevel", type=int, default=500)
    ap.add_argument("--add-rgb", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-enc", type=float, default=2.0e-5)
    ap.add_argument("--lr-dec", type=float, default=1.2e-4)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--p-v2-drop", type=float, default=0.25)
    ap.add_argument("--w-hn", type=float, default=4.0)
    ap.add_argument("--w-mult2", type=float, default=0.75)
    ap.add_argument("--stop-at-hhmm", default="05:45")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--ckpt-every-min", type=float, default=12.0)
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Hard safety guard: NEVER overwrite overnight_winner!
    assert out_dir.resolve() != Path("/mnt/e/rogii_cache/overnight_winner").resolve(), "Refusing to overwrite v1!"
    check_disk_guard(args.min_free_gb)

    t_start = time.time()
    d_min = t_start + float(args.max_minutes) * 60.0 if args.max_minutes > 0 else float("inf")
    d_wall = parse_stop_hhmm_deadline(args.stop_at_hhmm)
    deadline = min(d_min, d_wall)
    print(
        f"=== DenseFlux v2 Start | out={out_dir} | deadline="
        f"{datetime.fromtimestamp(deadline).strftime('%Y-%m-%d %H:%M:%S') if math.isfinite(deadline) else 'none'} ===",
        flush=True,
    )

    # 1) Build/reuse targeted 15,000-window pool on E:
    pool = build_targeted_v2_pool(args, out_dir)
    base_pool_dir = Path(args.base_cache_dir) / "train_pool"
    extra_pool_dir = out_dir / "extra_pool"

    # Load GT curves & zones for all wells in pool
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
    print(f"Loaded GT metadata for {len(well_meta)} unique b01..b10 wells ({len(pool)} windows).", flush=True)

    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False

    # Build targeted sampling weights (upweight mode='P' and gt>=6)
    weights = np.ones(len(pool), dtype=np.float64)
    for i, e in enumerate(pool):
        if e["mode"] == "P":
            weights[i] *= 1.5
        if int(e.get("n_curves_est", 0)) >= 6:
            weights[i] *= 1.35
    probs = weights / weights.sum()

    total_opt_steps = max(1, (len(pool) * args.epochs) // max(1, args.grad_accum))
    net = build_dense_flux_emb_net(backbone="convnext_base.fb_in1k", pretrained=False, emb_dim=16, grad_checkpointing=True).to(args.device)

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
            {"params": enc_d, "lr": args.lr_enc, "weight_decay": 1e-2},
            {"params": enc_nd, "lr": args.lr_enc, "weight_decay": 0.0},
            {"params": dec_d, "lr": args.lr_dec, "weight_decay": 1e-2},
            {"params": dec_nd, "lr": args.lr_dec, "weight_decay": 0.0},
        ]
    )
    warm = max(20, int(round(0.05 * total_opt_steps)))

    def _lr_lam(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(max(1, warm))
        prog = min(1.0, max(0.0, float(step - warm) / float(max(1, total_opt_steps - warm))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lam)
    ema_net = copy.deepcopy(net).eval()
    for pe in ema_net.parameters():
        pe.requires_grad_(False)

    last_ckpt_p = out_dir / "denseflux_v2_last.pt"
    start_ep = 0
    opt_steps = 0
    seen_wins = 0
    oom_skips = 0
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
        print(f"Resumed DenseFlux v2 from {last_ckpt_p} (ep={start_ep}, step={opt_steps}, seen={seen_wins})", flush=True)
        del ck
    else:
        ck_i = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        net.load_state_dict(ck_i["raw_model"], strict=True)
        ema_net.load_state_dict(ck_i.get("model", ck_i["raw_model"]), strict=True)
        print(f"Warm-started DenseFlux v2 from read-only {args.init_weights} (sha={sha256_file(Path(args.init_weights))[:12]})", flush=True)
        del ck_i

    def _save_state(path: Path, ep_i: int, include_opt: bool = True) -> None:
        check_disk_guard(args.min_free_gb)
        payload: dict[str, Any] = {
            "arch": "denseflux_v2",
            "backbone": "convnext_base.fb_in1k",
            "epoch": ep_i,
            "opt_steps": opt_steps,
            "seen_wins": seen_wins,
            "model": ema_net.state_dict(),
            "raw_model": net.state_dict(),
            "v2_weights": args.v2_weights,
            "init_weights": args.init_weights,
        }
        if include_opt:
            payload["opt"] = opt.state_dict()
            payload["sched"] = sched.state_dict()
        atomic_torch_save(payload, path)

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
        # Weighted sampling without replacement per epoch (covers full pool with P/gt>=6 priority early)
        order = rng.choice(len(pool), size=len(pool), replace=False, p=probs)
        for idx_i, pi in enumerate(order.tolist(), 1):
            if time.time() >= deadline and acc_cnt == 0:
                print(f"Soft-stop deadline reached cleanly at ep={ep+1}, step={opt_steps}, seen={seen_wins}.", flush=True)
                stop_now = True
                break
            e = pool[pi]
            wid = e["wid"]
            win = ScoringWindow(0, e["y_score0"], e["y_score1"], e["y_ctx0"], e["y_ctx1"])
            parsed, z_arr = well_meta[wid]
            rgb = _read_rgb_crop(e["path"], win.y_ctx0, win.y_ctx1, e["w"])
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

            net.train()
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = net(x_t)
                    loss, met = dense_flux_emb_loss(out, tg_t, w_hn=args.w_hn, w_mult2=args.w_mult2)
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

                if opt_steps % 50 == 0:
                    el_m = (time.time() - t_train) / 60.0
                    s_w = (time.time() - t_train) / max(1, seen_wins)
                    vram = torch.cuda.max_memory_allocated(args.device) / (1024.0 ** 3) if use_amp else 0.0
                    print(
                        f"  [v2 ep={ep+1} {idx_i}/{len(pool)} step={opt_steps}] "
                        f"loss={np.mean(loss_hist[-80:]):.4f} last={met} "
                        f"lr={sched.get_last_lr()[1]:.2e} {s_w:.2f}s/w vram={vram:.2f}GB oom={oom_skips} ({el_m:.1f}m)",
                        flush=True,
                    )

                if (time.time() - last_ckpt_t) >= float(args.ckpt_every_min) * 60.0:
                    _save_state(last_ckpt_p, ep + 1, include_opt=True)
                    last_ckpt_t = time.time()
                    print(f"  [atomic ckpt] saved -> {last_ckpt_p} (step={opt_steps}, seen={seen_wins})", flush=True)

        if not stop_now:
            _save_state(out_dir / f"denseflux_v2_ep{ep+1}.pt", ep + 1, include_opt=False)

    # Flush any partial grad accumulation cleanly before final save
    if acc_cnt > 0:
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        opt_steps += 1
        with torch.no_grad():
            for pe, p in zip(ema_net.parameters(), net.parameters()):
                pe.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)

    # Atomic final saves: last.pt (resumable), ema.pt (weights only), final.pt (both raw + ema)
    _save_state(last_ckpt_p, args.epochs, include_opt=True)
    atomic_torch_save({"arch": "denseflux_v2", "model": ema_net.state_dict(), "opt_steps": opt_steps, "seen_wins": seen_wins}, out_dir / "denseflux_v2_ema.pt")
    _save_state(out_dir / "denseflux_v2_final.pt", args.epochs, include_opt=False)
    print(f"=== DenseFlux v2 TRAINING DONE: steps={opt_steps} seen={seen_wins} oom={oom_skips} ({(time.time()-t_train)/60:.1f}m) ===", flush=True)

    # 2) Post-stop evaluation (~4 min): b11_eval80 + 4-mode Test 0 on b12-dev280
    print("\n=== Running post-stop b11_eval80 & 4-mode Test 0 evaluations ===", flush=True)
    b11_items = load_b11_eval_windows(args.data_root, DEFAULT_B11_WINDOWS_JSON)
    b11_cache_dir = Path(args.base_cache_dir) / "b11_eval80"

    b11_eval = {
        "raw_50_30": _eval_denseflux_b11(net, b11_items, b11_cache_dir, args.device, "v2_raw", 0.50, 0.30),
        "raw_55_32": _eval_denseflux_b11(net, b11_items, b11_cache_dir, args.device, "v2_raw", 0.55, 0.32),
        "ema_50_30": _eval_denseflux_b11(ema_net, b11_items, b11_cache_dir, args.device, "v2_ema", 0.50, 0.30),
        "ema_55_32": _eval_denseflux_b11(ema_net, b11_items, b11_cache_dir, args.device, "v2_ema", 0.55, 0.32),
    }
    _atomic_write_json(out_dir / "v2_b11_eval.json", b11_eval)

    v2_model = _load_v2_model(args.v2_weights, args.device)
    t0_raw = _eval_denseflux_test0_dev280(net, v2_model, args, "v2_raw", hi=0.55, lo=0.32)
    t0_ema = _eval_denseflux_test0_dev280(ema_net, v2_model, args, "v2_ema", hi=0.55, lo=0.32)
    _atomic_write_json(out_dir / "v2_test0_raw.json", t0_raw)
    _atomic_write_json(out_dir / "v2_test0_ema.json", t0_ema)

    summary = {
        "opt_steps": opt_steps,
        "seen_wins": seen_wins,
        "oom_skips": oom_skips,
        "train_min": round((time.time() - t_train) / 60.0, 2),
        "total_min": round((time.time() - t_start) / 60.0, 2),
        "pool_size": len(pool),
        "v2_final_sha256": sha256_file(out_dir / "denseflux_v2_final.pt"),
        "v2_ema_sha256": sha256_file(out_dir / "denseflux_v2_ema.pt"),
        "b11_eval_summary": {k: v["mean_pq"] for k, v in b11_eval.items()},
        "test0_raw_pq": t0_raw["mean_pq"],
        "test0_ema_pq": t0_ema["mean_pq"],
        "free_gb_end": check_disk_guard(args.min_free_gb),
    }
    _atomic_write_json(out_dir / "v2_train_summary.json", summary)
    print(f"=== DenseFlux v2 COMPLETE | summary -> {out_dir / 'v2_train_summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
