"""Re-cache Seed2Curve compact 1D predictions WITH Pass-1 seeds from the C1 pool (fixes c1_map bug of
run_s2c_gate0_and_cache.py, which always got {} for C1 candidates).

Reads  : <dagger>/c1_pool/<split>/<wid>.pkl   (top-N C1 candidates per window, global coords, from build_c1_pool.py)
Writes : /mnt/e/rogii_cache/s2c_full_cache/v2_pass1/<split>/<wid>.pkl  (atomic, per-well resume)
         {"clusters": {wi: [cluster,...]}, "seeds": {wi: [(sx,sy,ann,f1,pass_id)]}, "meta": {...}}
wi = index in plan_scoring_windows(h, zone, 1600, 64); seeds local to ctx-window crop (strip x0 = 0 in full_width mode).
Never touches holdout135 (only dev280 + b11 160 wells that have a C1 pool).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

import numpy as np
import pandas as pd
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.run_bakeoff import _parse_zone, check_disk_guard  # noqa: E402
from scripts.run_s2c_gate0_and_cache import infer_strip_batched  # noqa: E402
from scripts.train_denseflux_fusion_ranker import SEED  # noqa: E402
from scripts.train_seed2curve_full import Seed2CurveFullNet  # noqa: E402
from src.s2c_hybrid_pipeline import greedy_medoid_cluster, select_pass1_isolated_seeds, select_pass2_residual_seeds  # noqa: E402
from src.window_query_segmenter import plan_scoring_windows  # noqa: E402

NSEED_CANDS = 16


def _atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--dagger", default="/mnt/e/rogii_cache/s2c_full_cache/dagger_v1")
    ap.add_argument("--out", default="/mnt/e/rogii_cache/s2c_full_cache/v2_pass1")
    ap.add_argument("--ckpt-dir", default="/mnt/e/rogii_cache/seed2curve_full")
    ap.add_argument("--gate0", default="/mnt/e/rogii_cache/s2c_full_cache/gate0_report.json")
    ap.add_argument("--splits", default="dev280,b11")
    ap.add_argument("--backbone", default="convnext_small.fb_in1k")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--wids", default="")
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    a = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.65, 0)
    sel = json.loads(Path(a.gate0).read_text())["selected"]
    ckpt_key, wide_mode = str(sel.get("ckpt_key", "ema")), str(sel.get("wide_mode", "W1024_free_overlap"))
    print(f"gate0 cfg ckpt_key={ckpt_key} wide_mode={wide_mode}", flush=True)
    ckp = Path(a.ckpt_dir) / ("best_ema.pt" if (ckpt_key == "ema" and (Path(a.ckpt_dir) / "best_ema.pt").is_file()) else "last.pt")
    ck = torch.load(ckp, map_location="cpu", weights_only=False)
    model = Seed2CurveFullNet(backbone=a.backbone, pretrained=False).to(a.device).eval()
    sd_key = "model" if (ckpt_key == "raw" and "model" in ck) else "ema"
    model.load_state_dict(ck.get(sd_key, ck), strict=False)
    del ck
    gc.collect()

    b12 = pd.read_csv(Path(a.data_root) / "train_curves_b12.csv", dtype={"id": str})
    b11 = pd.read_csv(Path(a.data_root) / "train_curves_b11.csv", dtype={"id": str})
    _s80, _f200, dev280, holdout = p4b.split_b12_cohorts(b12, seed=SEED)
    assert set(dev280["id"].astype(str)).isdisjoint(set(holdout["id"].astype(str))), "holdout135 leak!"
    only = set(x for x in a.wids.split(",") if x)
    tasks = {"dev280": (dev280, Path(a.data_root) / "train_images_b12"), "b11": (b11, Path(a.data_root) / "train_images_b11")}

    t0 = time.time()
    n_done = 0
    for split in [s for s in a.splits.split(",") if s]:
        df, img_dir = tasks[split]
        pool_dir = Path(a.dagger) / "c1_pool" / split
        wid_set = {p.stem for p in pool_dir.glob("*.pkl")} if split == "b11" else None
        rows = [r for r in df.itertuples(index=False)]
        pending = [r for r in rows if (not only or str(r.id) in only)]
        if split == "b11":
            # only the 160 b11 wells that have a C1 pool; wait for pool if still being built
            while not wid_set:
                print("waiting for b11 c1 pool ...", flush=True)
                time.sleep(60)
                wid_set = {p.stem for p in pool_dir.glob("*.pkl")}
            pending = [r for r in pending if str(r.id) in wid_set]
        for r in pending:
            wid = str(r.id)
            dst = Path(a.out) / split / f"{wid}.pkl"
            if dst.is_file():
                continue
            if a.max_wells and n_done >= a.max_wells:
                return
            pool_p = pool_dir / f"{wid}.pkl"
            while not pool_p.is_file():
                print(f"waiting c1 pool {split}/{wid}", flush=True)
                time.sleep(30)
            pool = pickle.loads(pool_p.read_bytes())
            img_p = img_dir / f"{wid}.tif"
            with Image.open(img_p) as im:
                w, h = im.size
                mode = str(im.mode)
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            z_arr = _parse_zone(r.zone, w, h)
            wins = plan_scoring_windows(h, z_arr, window_h=1600, context=64)
            out_c: dict[int, list] = {}
            out_s: dict[int, list] = {}
            for wi, win in enumerate(wins):
                k = int(win.y_score0 // 1600)
                crop = rgb[win.y_ctx0 : win.y_ctx1]
                strips = [(0, crop)] if (w <= 1280 or wide_mode == "full_width") else [(0, crop[:, :1024]), (w - 1024, crop[:, w - 1024 :])]
                pw = pool["wins"].get(k)
                c1c = []
                if pw:
                    cs = pw["cands"]
                    keep = [c for c in cs if c["rank_r2"] < NSEED_CANDS or c["a1_sel"]]
                    c1c = [{"parts": c["parts"], "score": c["r2"]} for c in keep]
                all_recs: list[dict[str, Any]] = []
                seeds_out: list[tuple] = []
                for x0, st_rgb in strips:
                    sh, sw = st_rgb.shape[:2]
                    local_c1 = [{**c, "parts": [p - np.array([float(x0), 0.0], dtype=np.float32) for p in c["parts"]]} for c in c1c]
                    p1_seeds = select_pass1_isolated_seeds(local_c1, win_h=sh, win_w=sw, y_ctx0=win.y_ctx0, seeds_per_curve=2, max_seeds=48)
                    p1_recs = infer_strip_batched(model, st_rgb, p1_seeds, pass_id=1, device=a.device)
                    ink_proxy = 1.0 - st_rgb.mean(axis=2).astype(np.float32) / 255.0
                    p2_seeds = select_pass2_residual_seeds(ink_proxy, p1_recs, mode=mode)
                    p2_recs = infer_strip_batched(model, st_rgb, p2_seeds, pass_id=2, device=a.device)
                    for rec in p1_recs + p2_recs:
                        seeds_out.append((float(rec["seed_xy"][0]) + x0, float(rec["seed_xy"][1]), float(rec["ann"]), float(rec["f1"]), int(rec["pass_id"])))
                        rec["x_u16"] = np.clip(rec["x_u16"].astype(np.int32) + int(x0 * 8), 0, 65535).astype(np.uint16)
                        all_recs.append(rec)
                cl = greedy_medoid_cluster(all_recs)
                for c in cl:
                    c.pop("parts", None)
                    c["x_px"] = np.asarray(c["x_px"], dtype=np.float32)
                    c["pres_prob"] = np.asarray(c["pres_prob"], dtype=np.float16)
                out_c[wi] = cl
                out_s[wi] = seeds_out
            _atomic(dst, {"clusters": out_c, "seeds": out_s, "meta": {"w": w, "h": h, "mode": mode, "wide_mode": wide_mode, "ckpt": str(ckp)}})
            del rgb, out_c, out_s
            gc.collect()
            n_done += 1
            print(f"[{split}] {wid} done ({n_done} wells, {time.time()-t0:.0f}s)", flush=True)
            if n_done % 25 == 0:
                check_disk_guard(min_free_gb=float(a.min_free_gb))


if __name__ == "__main__":
    main()
