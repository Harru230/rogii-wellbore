"""Extract DenseFlux v2 (`POOL_P4`: bridge_mode + extra_bridge_view + crowded_twins) tracks for b11 + dev280.

Read-only toward `df_fusion_v1/` (NEVER modifies or overwrites existing v1 cache!).
Writes compact atomic `.pkl` files strictly into `/mnt/e/rogii_cache/df_fusion_v2/`:
  - `b11_dfv2_cache/<wid>.pkl` (`160` b11 training wells, `df2_main`/`df2_alt`/`df2_twin`)
  - `b11_rgb_frozen_c4b/<wid>.pkl` (optional: `c10_tracks` + `ens_tracks` from `frozen_v2` on `b11` RGB wells ONLY
    for the strict `b11 OOF >= +0.003` mode-routed C4b decision gate)
  - `dev280_dfv2_cache/<wid>.pkl` (`280` b12-dev280 wells; `holdout135` 100% locked/asserted disjoint)
  - `dev280_rgb_frozen_c4b/<wid>.pkl` (ONLY if `--mode dev280-rgb-frozen` is explicitly invoked AFTER b11 OOF gate passes)
"""
from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import threading
import time
from pathlib import Path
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

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.kaggle_sub_denseflux_fusion import _extract_c4b_tracks_only  # noqa: E402
from scripts.train_denseflux_fusion_ranker import (  # noqa: E402
    DEFAULT_B11_EXCLUDE,
    SEED,
    _atomic_zpkl_dump,
    _load_zpkl,
    check_disk_guard,
)
from scripts.train_phase5_fusion_ranker import (  # noqa: E402
    _git_commit_short,
    _load_excluded_b11_wells,
    _sha256_file,
)
from src.dense_flux_emb import build_dense_flux_emb_net  # noqa: E402
from src.denseflux_fusion import (  # noqa: E402
    decode_denseflux_packs_to_tracks,
    predict_well_5maps_dual_v2_in_memory,
    predict_well_5maps_in_memory,
    run_denseflux_gpu_only,
)


def _load_valid(path: Path, wid: str, expected_schema: str, key_sha_name: str, key_sha: str) -> bool:
    if not path.is_file():
        return False
    try:
        obj = _load_zpkl(path)
        if not isinstance(obj, dict) or obj.get("wid") != wid:
            return False
        m = obj.get("meta") or {}
        return m.get("schema") == expected_schema and m.get(key_sha_name) == key_sha
    except Exception:
        return False


def _cpu_worker_dfv2(job: tuple) -> dict[str, Any]:
    wid, img_p, maps_path, df_path, out_pkl_str, meta, frz_maps_path, out_frz_str, meta_frz = job
    t0 = time.time()
    maps: dict[str, np.ndarray] = {}
    frz_maps: dict[str, np.ndarray] = {}
    packs = None
    try:
        if maps_path:
            arr_5 = np.load(maps_path)
            maps = {nm: arr_5[idx] for idx, nm in enumerate(p4b.MAP_NAMES)}
            del arr_5
        if df_path:
            with open(df_path, "rb") as f:
                packs = pickle.load(f)
        if frz_maps_path:
            arr_f = np.load(frz_maps_path)
            frz_maps = {nm: arr_f[idx] for idx, nm in enumerate(p4b.MAP_NAMES)}
            del arr_f
    finally:
        for fp in (maps_path, df_path, frz_maps_path):
            if fp and os.path.exists(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass

    with Image.open(img_p) as im:
        src_mode = str(im.mode)
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]

    n_df2 = 0
    if out_pkl_str and packs is not None:
        df2_tracks = decode_denseflux_packs_to_tracks(
            img,
            maps,
            packs,
            enable_multi_thr=True,
            enable_twins=True,
            bridge_mode=True,
            extra_bridge_view=True,
            crowded_twins=True,
            tag_prefix="df2",
        )
        n_df2 = len(df2_tracks)
        _atomic_zpkl_dump(
            Path(out_pkl_str),
            {
                "wid": wid,
                "img_h": int(H),
                "img_w": int(W),
                "mode": src_mode,
                "df_v2_tracks": df2_tracks,
                "meta": dict(meta),
            },
        )
        del df2_tracks

    n_frz = 0
    if out_frz_str and frz_maps:
        c10_f, ens_f = _extract_c4b_tracks_only(img, frz_maps)
        n_frz = len(c10_f)
        _atomic_zpkl_dump(
            Path(out_frz_str),
            {
                "wid": wid,
                "img_h": int(H),
                "img_w": int(W),
                "mode": src_mode,
                "c10_tracks": c10_f,
                "ens_tracks": ens_f,
                "meta": dict(meta_frz),
            },
        )
        del c10_f, ens_f

    maps.clear()
    frz_maps.clear()
    del img, packs
    gc.collect()
    return {
        "wid": wid,
        "H": int(H),
        "W": int(W),
        "mode": src_mode,
        "n_df2": n_df2,
        "n_frz": n_frz,
        "dt_cpu": round(time.time() - t0, 1),
    }


def _run_jobs(
    jobs: list[tuple[str, str, Path | None, Path | None]],
    net1: Any,
    net2_wise: Any | None,
    net2_frz: Any | None,
    df2_net: Any | None,
    device: str,
    meta_df2: dict[str, Any],
    meta_frz: dict[str, Any],
    *,
    label: str,
    tile_batch: int = 16,
    n_cpu: int = 4,
    max_inflight: int = 3,
    min_free_gb: float = 15.0,
) -> None:
    if not jobs:
        print(f"[{label}] Nothing to extract (all cached).", flush=True)
        return

    jobs_lpt = sorted(jobs, key=lambda t: os.path.getsize(t[1]) if os.path.exists(t[1]) else 0, reverse=True)
    ipc_dir = Path("/dev/shm/_c1_dfv2_ipc")
    shutil.rmtree(ipc_dir, ignore_errors=True)
    ipc_dir.mkdir(parents=True, exist_ok=True)

    sem = threading.Semaphore(max(1, int(max_inflight)))
    lock = threading.Lock()
    errors: list[BaseException] = []
    done_cnt = [0]
    active_cnt = [0]
    t0 = time.time()

    pool = mp.get_context("spawn").Pool(processes=max(1, int(n_cpu)), maxtasksperchild=6)
    try:
        for wid, img_p, out_df2, out_frz in jobs_lpt:
            if errors:
                break
            with Image.open(img_p) as _im:
                _pw, _ph = _im.size
                _mode = str(_im.mode)
            want_df2 = out_df2 is not None
            want_frz = (out_frz is not None) and (_mode == "RGB")
            if not want_df2 and not want_frz:
                with lock:
                    done_cnt[0] += 1
                continue

            is_giant = (_pw * _ph) >= 160_000_000
            if is_giant:
                while not errors:
                    with lock:
                        if active_cnt[0] == 0:
                            break
                    time.sleep(0.2)
                gc.collect()

            sem.acquire()
            while not errors:
                if shutil.disk_usage("/dev/shm").free / (1024.0 ** 3) >= 3.0:
                    break
                time.sleep(0.2)
            if errors:
                sem.release()
                break

            try:
                tg0 = time.time()
                with Image.open(img_p) as im:
                    img = np.asarray(im.convert("RGB"), dtype=np.uint8)

                maps_path = ""
                df_path = ""
                frz_maps_path = ""

                if want_df2:
                    assert net2_wise is not None and df2_net is not None
                    maps = predict_well_5maps_in_memory(img, net1, net2_wise, device, batch_sz=tile_batch)
                    packs = run_denseflux_gpu_only(img, maps, df2_net, device)
                    df_path = str(ipc_dir / f"{wid}_df2.pkl")
                    with open(df_path, "wb") as f:
                        pickle.dump(packs, f, protocol=pickle.HIGHEST_PROTOCOL)
                    del packs
                    arr_5 = np.stack([maps.pop(nm) for nm in p4b.MAP_NAMES], axis=0)
                    maps.clear()
                    maps_path = str(ipc_dir / f"{wid}_maps.npy")
                    np.save(maps_path, arr_5)
                    del arr_5
                elif want_frz:
                    assert net2_frz is not None
                    fmaps = predict_well_5maps_in_memory(img, net1, net2_frz, device, batch_sz=tile_batch)
                    arr_f = np.stack([fmaps.pop(nm) for nm in p4b.MAP_NAMES], axis=0)
                    fmaps.clear()
                    frz_maps_path = str(ipc_dir / f"{wid}_fmaps.npy")
                    np.save(frz_maps_path, arr_f)
                    del arr_f

                del img
                gc.collect()
                dt_gpu = time.time() - tg0
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break

            with lock:
                active_cnt[0] += 1

            def _on_done(res, _dt_gpu=dt_gpu):
                with lock:
                    active_cnt[0] -= 1
                    done_cnt[0] += 1
                    c_done = done_cnt[0]
                sem.release()
                if c_done <= 3 or c_done % 15 == 0 or c_done == len(jobs_lpt):
                    avg_s = (time.time() - t0) / max(1, c_done)
                    eta_m = avg_s * (len(jobs_lpt) - c_done) / 60.0
                    print(
                        f"  [{label} {c_done}/{len(jobs_lpt)}] {res['wid']} ({res['H']}x{res['W']} {res['mode']}) "
                        f"df2={res['n_df2']} frz={res['n_frz']} gpu={_dt_gpu:.1f}s cpu={res['dt_cpu']:.1f}s "
                        f"| wall_avg={avg_s:.1f}s/w eta={eta_m:.1f}m",
                        flush=True,
                    )
                    if c_done % 25 == 0:
                        try:
                            check_disk_guard(min_free_gb)
                        except BaseException as exc:
                            with lock:
                                errors.append(exc)

            def _on_err(exc):
                with lock:
                    active_cnt[0] -= 1
                    errors.append(exc)
                sem.release()

            pool.apply_async(
                _cpu_worker_dfv2,
                (
                    (
                        wid,
                        img_p,
                        maps_path,
                        df_path,
                        str(out_df2) if want_df2 else "",
                        meta_df2,
                        frz_maps_path,
                        str(out_frz) if want_frz else "",
                        meta_frz,
                    ),
                ),
                callback=_on_done,
                error_callback=_on_err,
            )
            if is_giant:
                while not errors:
                    with lock:
                        if active_cnt[0] == 0:
                            break
                    time.sleep(0.2)

        pool.close()
        pool.join()
        if errors:
            raise errors[0]
    finally:
        pool.terminate()
        shutil.rmtree(ipc_dir, ignore_errors=True)


def main() -> None:
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.55, 0)

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--v1-cache-dir", default="/mnt/e/rogii_cache/df_fusion_v1")
    ap.add_argument("--out-dir", default="/mnt/e/rogii_cache/df_fusion_v2")
    ap.add_argument("--v1-weights", default="/home/adamp/rogii_weights/resnet34d_b01_b10_ema.pt")
    ap.add_argument("--v2-wise-weights", default="/mnt/e/rogii_cache/v2_bilevel_ft/convnext_tiny_v2_wise_ft_50.pt")
    ap.add_argument("--v2-frozen-weights", default="/home/adamp/rogii_weights/convnext_tiny_v2_b01_b10_ema.pt")
    ap.add_argument("--df2-weights", default="/mnt/e/rogii_cache/denseflux_v2/denseflux_v2_final.pt")
    ap.add_argument("--mode", default="all", choices=["all", "b11", "dev280", "dev280-rgb-frozen"])
    ap.add_argument("--also-b11-rgb-frozen", action="store_true", help="Also extract frozen_v2 C4b on b11 RGB wells for strict b11 OOF gate")
    ap.add_argument("--tile-batch", type=int, default=8)
    ap.add_argument("--decode-workers", type=int, default=4)
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = False
    free_gb = check_disk_guard(args.min_free_gb)
    print(f"=== C1 DenseFlux v2 Cache Extractor | mode={args.mode} free={free_gb} ===", flush=True)

    # Exact same b11 160 wells & dev280 280 wells as df_fusion_v1
    v1_b11_dir = Path(args.v1_cache_dir) / "b11_cache"
    v1_dev_dir = Path(args.v1_cache_dir) / "dev280_cache"
    b11_wids = sorted(p.stem for p in v1_b11_dir.glob("*.pkl"))
    dev_wids_v1 = sorted(p.stem for p in v1_dev_dir.glob("*.pkl"))

    # Strict holdout135 & b11_eval80 disjoint assertions
    excluded_b11 = _load_excluded_b11_wells(DEFAULT_B11_EXCLUDE)
    assert set(b11_wids).isdisjoint(excluded_b11), "b11_eval80 leak!"
    b12_csv = p4b.find("train_curves_b12.csv", args.data_root)
    df12_all = pd.read_csv(b12_csv, dtype={"id": str})
    _, _, dev280, holdout135 = p4b.split_b12_cohorts(df12_all, seed=SEED)
    assert len(holdout135) == 135
    assert set(dev_wids_v1) == set(dev280["id"].astype(str))
    assert set(dev_wids_v1).isdisjoint(set(holdout135["id"].astype(str))), "holdout135 leak!"

    b11_img = p4b.find("train_images_b11", args.data_root)
    b12_img = p4b.find("train_images_b12", args.data_root)

    out_p = Path(args.out_dir)
    b11_df2_dir = out_p / "b11_dfv2_cache"
    dev_df2_dir = out_p / "dev280_dfv2_cache"
    b11_frz_dir = out_p / "b11_rgb_frozen_c4b"
    dev_frz_dir = out_p / "dev280_rgb_frozen_c4b"
    for d in (b11_df2_dir, dev_df2_dir, b11_frz_dir, dev_frz_dir):
        d.mkdir(parents=True, exist_ok=True)

    meta_df2 = {
        "schema": "c1_dfv2_pool_p4",
        "git_commit": _git_commit_short(),
        "v1_sha": _sha256_file(args.v1_weights),
        "v2_wise_sha": _sha256_file(args.v2_wise_weights),
        "df2_sha": _sha256_file(args.df2_weights),
        "decoder": "bridge_mode=True,extra_bridge_view=True,crowded_twins=True",
    }
    meta_frz = {
        "schema": "c1_rgb_frozen_c4b",
        "git_commit": _git_commit_short(),
        "v1_sha": _sha256_file(args.v1_weights),
        "v2_frozen_sha": _sha256_file(args.v2_frozen_weights),
    }

    b11_df2_jobs: list[tuple[str, str, Path | None, Path | None]] = []
    b11_frz_jobs: list[tuple[str, str, Path | None, Path | None]] = []
    if args.mode in ("all", "b11"):
        for wid in b11_wids:
            img_p = os.path.join(b11_img, f"{wid}.tif")
            p_df2 = b11_df2_dir / f"{wid}.pkl"
            if not _load_valid(p_df2, wid, meta_df2["schema"], "df2_sha", meta_df2["df2_sha"]):
                b11_df2_jobs.append((wid, img_p, p_df2, None))
            if args.also_b11_rgb_frozen:
                with Image.open(img_p) as im:
                    if str(im.mode) == "RGB":
                        p_frz = b11_frz_dir / f"{wid}.pkl"
                        if not _load_valid(p_frz, wid, meta_frz["schema"], "v2_frozen_sha", meta_frz["v2_frozen_sha"]):
                            b11_frz_jobs.append((wid, img_p, None, p_frz))

    dev_df2_jobs: list[tuple[str, str, Path | None, Path | None]] = []
    dev_frz_jobs: list[tuple[str, str, Path | None, Path | None]] = []
    if args.mode in ("all", "dev280", "dev280-rgb-frozen"):
        for wid in dev_wids_v1:
            img_p = os.path.join(b12_img, f"{wid}.tif")
            if args.mode in ("all", "dev280"):
                p_df2 = dev_df2_dir / f"{wid}.pkl"
                if not _load_valid(p_df2, wid, meta_df2["schema"], "df2_sha", meta_df2["df2_sha"]):
                    dev_df2_jobs.append((wid, img_p, p_df2, None))
            if args.mode == "dev280-rgb-frozen":
                with Image.open(img_p) as im:
                    if str(im.mode) == "RGB":
                        p_frz = dev_frz_dir / f"{wid}.pkl"
                        if not _load_valid(p_frz, wid, meta_frz["schema"], "v2_frozen_sha", meta_frz["v2_frozen_sha"]):
                            dev_frz_jobs.append((wid, img_p, None, p_frz))

    print(
        f"Pending extraction: b11_df2={len(b11_df2_jobs)}/{len(b11_wids)} | b11_frz={len(b11_frz_jobs)} "
        f"| dev280_df2={len(dev_df2_jobs)}/{len(dev_wids_v1)} | dev280_frz={len(dev_frz_jobs)}",
        flush=True,
    )
    if not (b11_df2_jobs or b11_frz_jobs or dev_df2_jobs or dev_frz_jobs):
        print("All requested C1 caches are complete.", flush=True)
        return

    dev = args.device
    ck1 = torch.load(args.v1_weights, map_location="cpu", weights_only=False)
    net1 = p4b.build_resnet34d_unet(pretrained=False)
    net1.load_state_dict(ck1["model"] if isinstance(ck1, dict) and "model" in ck1 else ck1)
    net1 = net1.to(dev).eval()
    del ck1

    t_all = time.time()
    # Phase A: DenseFlux v2 extraction (ONLY net1 + net2_wise + df2_net resident -> <9 GB VRAM!)
    if b11_df2_jobs or dev_df2_jobs:
        ck2 = torch.load(args.v2_wise_weights, map_location="cpu", weights_only=False)
        net2_wise = p4b.build_convnext_v2_unet(pretrained=False)
        net2_wise.load_state_dict(ck2["model"] if isinstance(ck2, dict) and "model" in ck2 else ck2)
        net2_wise = net2_wise.to(dev).eval()
        del ck2

        ckd = torch.load(args.df2_weights, map_location="cpu", weights_only=False)
        df2_net = build_dense_flux_emb_net(pretrained=False, emb_dim=16)
        df2_net.load_state_dict(ckd.get("raw_model", ckd.get("model", ckd)), strict=True)
        df2_net = df2_net.to(dev).eval()
        del ckd
        gc.collect()

        if b11_df2_jobs:
            _run_jobs(
                b11_df2_jobs, net1, net2_wise, None, df2_net, dev, meta_df2, meta_frz,
                label="b11_df2", tile_batch=args.tile_batch, n_cpu=args.decode_workers, max_inflight=2,
                min_free_gb=args.min_free_gb,
            )
        if dev_df2_jobs:
            _run_jobs(
                dev_df2_jobs, net1, net2_wise, None, df2_net, dev, meta_df2, meta_frz,
                label="dev280_df2", tile_batch=args.tile_batch, n_cpu=args.decode_workers, max_inflight=2,
                min_free_gb=args.min_free_gb,
            )
        del net2_wise, df2_net
        torch.cuda.empty_cache()
        gc.collect()

    # Phase B: RGB frozen_v2 C4b extraction (ONLY net1 + net2_frz resident -> <5 GB VRAM!)
    if b11_frz_jobs or dev_frz_jobs:
        ckf = torch.load(args.v2_frozen_weights, map_location="cpu", weights_only=False)
        net2_frz = p4b.build_convnext_v2_unet(pretrained=False)
        net2_frz.load_state_dict(ckf["model"] if isinstance(ckf, dict) and "model" in ckf else ckf)
        net2_frz = net2_frz.to(dev).eval()
        del ckf
        gc.collect()

        if b11_frz_jobs:
            _run_jobs(
                b11_frz_jobs, net1, None, net2_frz, None, dev, meta_df2, meta_frz,
                label="b11_frz", tile_batch=args.tile_batch, n_cpu=args.decode_workers, max_inflight=2,
                min_free_gb=args.min_free_gb,
            )
        if dev_frz_jobs:
            _run_jobs(
                dev_frz_jobs, net1, None, net2_frz, None, dev, meta_df2, meta_frz,
                label="dev280_frz", tile_batch=args.tile_batch, n_cpu=args.decode_workers, max_inflight=2,
                min_free_gb=args.min_free_gb,
            )
        del net2_frz
        torch.cuda.empty_cache()
        gc.collect()

    print(f"=== C1 Extraction Complete in {(time.time() - t_all)/60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
