"""Resumable Phase 4b-2 Test Inference (`1,000` test wells) & Validated Public LB Submission Zip."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import sys
import tempfile
import threading
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import kaggle_phase4b_b11_dev280 as p4b  # noqa: E402

EdgeLinkerGBDT = p4b.EdgeLinkerGBDT
WindowRanker2Round = p4b.WindowRanker2Round
MultiMapStripAccumulator = p4b.MultiMapStripAccumulator
ParticipantVisibleError = p4b.ParticipantVisibleError
_Curve = p4b._Curve
_Sampled = p4b._Sampled
_Parts = p4b._Parts

STAGE_ORDER = p4b.STAGE_ORDER
MAX_CURVES = p4b.MAX_CURVES
MAX_TOTAL_S = p4b.MAX_TOTAL_S
EXPECTED_V1_SHA_PREFIX = p4b.EXPECTED_V1_SHA_PREFIX
EXPECTED_V2_SHA_PREFIX = p4b.EXPECTED_V2_SHA_PREFIX

_SUB_CTX: dict[str, Any] = {}


def compute_sub_config_signature(stage: str, v1_sha: str, v2_sha: str, models_sha: str) -> str:
    raw = f"{stage}|{v1_sha[:12]}|{v2_sha[:12]}|{models_sha[:12]}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_sub_checkpoint(ckpt_path: Path, cfg_sig: str) -> tuple[dict[str, str], dict[str, int]]:
    pred_map: dict[str, str] = {}
    curve_counts: dict[str, int] = {}
    if not ckpt_path.is_file():
        return pred_map, curve_counts
    with open(ckpt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("cfg_sig") != cfg_sig:
                continue
            wid = str(rec.get("id", ""))
            curves_json = rec.get("curves")
            if wid and isinstance(curves_json, str):
                pred_map[wid] = curves_json
                curve_counts[wid] = int(rec.get("n_curves", 0))
    return pred_map, curve_counts


def append_sub_checkpoint_rows(ckpt_path: Path, rows: list[tuple[str, str, int]], cfg_sig: str) -> None:
    if not rows:
        return
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ckpt_path, "a", encoding="utf-8") as f:
        for wid, curves_json, n_c in rows:
            rec = {"cfg_sig": cfg_sig, "id": wid, "curves": curves_json, "n_curves": int(n_c)}
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def sort_paths_lpt(paths: list[str]) -> list[str]:
    sized: list[tuple[int, str]] = []
    for p in paths:
        with Image.open(p) as im:
            w, h = im.size
        sized.append((int(h) * int(w), p))
    sized.sort(key=lambda t: (-t[0], t[1]))
    return [p for _, p in sized]


class _Phase4bUnpickler(pickle.Unpickler):
    """Resolve classes pickled when `kaggle_phase4b_b11_dev280.py` ran as `__main__`."""

    def find_class(self, module: str, name: str) -> Any:
        if module in ("__main__", "__mp_main__", "kaggle_phase4b_b11_dev280", "scripts.kaggle_phase4b_b11_dev280") and hasattr(p4b, name):
            return getattr(p4b, name)
        return super().find_class(module, name)


def load_phase4b_models_pkl(models_pkl_path: str | Path) -> dict[str, Any]:
    with open(models_pkl_path, "rb") as f:
        return _Phase4bUnpickler(f).load()


def _init_sub_p4b_worker(models_pkl_path: str, stage: str) -> None:
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    _SUB_CTX.clear()
    _SUB_CTX.update(load_phase4b_models_pkl(models_pkl_path))
    _SUB_CTX["stage"] = str(stage)


def _sub_p4b_worker(item: tuple) -> tuple[str, str, int]:
    wid, img_p, p_paths = item
    img = None
    maps: dict[str, np.ndarray] = {}
    try:
        maps = p4b._load_and_unlink_5maps(p_paths)
        with Image.open(img_p) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        H, W = img.shape[:2]
        ctx = _SUB_CTX
        stage = str(ctx["stage"])

        if stage == "P4B_0_d2_c10_ref":
            sc_c10, _ = p4b.extract_c4b_scored(
                maps["v2_c10"], image=img, valley_u8=None, in_zone_u8=maps["in_zone_u8"], mult2_u8=maps["mult2_u8"],
                hi_thr=0.60, lo_thr=0.36, valley_alpha=0.0, min_in_zone=0.0,
            )
            c_d2 = p4b.format_curves_at_conf(sc_c10, 0.68, linear_rank=True)
            curves, _ = p4b.slice_and_pack_window_slots(c_d2, eps_y=0.6, round_decimals=0) if c_d2 else ([], 0)
        elif stage == "P4B_1_d4_ens_ref":
            sc_ens, _ = p4b.extract_c4b_scored(
                maps["ens_mix"], image=img, valley_u8=None, in_zone_u8=maps["in_zone_u8"], mult2_u8=maps["mult2_u8"],
                hi_thr=0.63, lo_thr=0.40, valley_alpha=0.0, min_in_zone=0.0,
            )
            c_d4 = p4b.format_curves_at_conf(sc_ens, 0.74, linear_rank=True)
            curves, _ = p4b.slice_and_pack_window_slots(c_d4, eps_y=0.6, round_decimals=0) if c_d4 else ([], 0)
        elif stage == "P4B_3_c10_rank2r":
            _, meta_c10 = p4b.extract_c4b_scored(
                maps["v2_c10"], image=img, valley_u8=None, in_zone_u8=maps["in_zone_u8"], mult2_u8=maps["mult2_u8"],
                hi_thr=0.60, lo_thr=0.36, valley_alpha=0.0, min_in_zone=0.0,
            )
            c10_tracks = p4b.s5_chains_to_candidate_tracks(
                meta_c10["chains"], image=img, prob_u8=maps["v2_c10"], ens_prob_u8=maps["ens_mix"],
                in_zone_u8=maps["in_zone_u8"], mult2_u8=maps["mult2_u8"], has_inzone=True, min_track_len=80.0, source_tag="c4b_c10",
            )
            tf, tw, apq = ctx["c10_cfg"]
            curves = ctx["ranker_c10"].predict_and_pack_curves(c10_tracks, img_w=W, tau_win=tw, tau_first=tf, alpha_pq=apq, round_decimals=0)
        elif stage == "P4B_4_c4b_dual_rank2r":
            _, meta_c10 = p4b.extract_c4b_scored(
                maps["v2_c10"], image=img, valley_u8=None, in_zone_u8=maps["in_zone_u8"], mult2_u8=maps["mult2_u8"],
                hi_thr=0.60, lo_thr=0.36, valley_alpha=0.0, min_in_zone=0.0,
            )
            c10_tracks = p4b.s5_chains_to_candidate_tracks(
                meta_c10["chains"], image=img, prob_u8=maps["v2_c10"], ens_prob_u8=maps["ens_mix"],
                in_zone_u8=maps["in_zone_u8"], mult2_u8=maps["mult2_u8"], has_inzone=True, min_track_len=80.0, source_tag="c4b_c10",
            )
            _, meta_ens = p4b.extract_c4b_scored(
                maps["ens_mix"], image=img, valley_u8=None, in_zone_u8=maps["in_zone_u8"], mult2_u8=maps["mult2_u8"],
                hi_thr=0.63, lo_thr=0.40, valley_alpha=0.0, min_in_zone=0.0,
            )
            ens_tracks = p4b.s5_chains_to_candidate_tracks(
                meta_ens["chains"], image=img, prob_u8=maps["v2_c10"], ens_prob_u8=maps["ens_mix"],
                in_zone_u8=maps["in_zone_u8"], mult2_u8=maps["mult2_u8"], has_inzone=True, min_track_len=80.0, source_tag="c4b_ens",
            )
            tf, tw, apq = ctx["dual_cfg"]
            curves = ctx["ranker_dual"].predict_and_pack_curves(c10_tracks + ens_tracks, img_w=W, tau_win=tw, tau_first=tf, alpha_pq=apq, round_decimals=0)
        elif stage in ("P4B_2_mcf_k2", "P4B_5_full_union_rank2r"):
            ext = p4b._extract_graph_and_c4b_tracks(img, maps)
            ep = ctx["linker"].predict_proba(ext["X_edge"])
            tr_k2 = p4b.solve_dag_mcf_tracks(
                ext["graph"], ext["cand_edges"], ep,
                tau_edge=float(ctx["tau_edge"]), enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0,
            )
            if stage == "P4B_2_mcf_k2":
                curves, _ = p4b.slice_and_pack_window_slots([t["poly"] for t in tr_k2], eps_y=0.6, round_decimals=0) if tr_k2 else ([], 0)
            else:
                tf, tw, apq = ctx["union_cfg"]
                curves = ctx["ranker_union"].predict_and_pack_curves(
                    tr_k2 + ext["c10_tracks"] + ext["ens_tracks"],
                    img_w=W, tau_win=tw, tau_first=tf, alpha_pq=apq, round_decimals=0,
                )
        else:
            raise ValueError(f"Unknown stage: {stage}")

        out_json = p4b._format_curves_json(curves)
        return wid, out_json, len(curves)
    finally:
        maps.clear()
        if img is not None:
            del img
        gc.collect()


def build_validated_submission_zip(
    sample: pd.DataFrame,
    pred_map: dict[str, str],
    metric_mod,
    out_zip_path: str | Path = "/kaggle/working/submission.csv.zip",
) -> tuple[str, float, str]:
    sub = pd.DataFrame({"id": sample["id"], "curves": [pred_map.get(str(i), "[]") for i in sample["id"]]})
    assert len(sub) == len(sample) and list(sub["id"].astype(str)) == list(sample["id"].astype(str)), "ID mismatch!"
    for r in sub.itertuples(index=False):
        metric_mod._parse_curves(r.curves, metric_mod.ParticipantVisibleError, f"well {r.id}")

    out_zip_p = Path(out_zip_path)
    out_zip_p.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip_p, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("submission.csv", sub.to_csv(index=False))
    with zipfile.ZipFile(out_zip_p, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip entry: {bad}"

    return str(out_zip_p), out_zip_p.stat().st_size / (1024.0 * 1024.0), p4b.sha256_file(out_zip_p)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 4b-2 test inference & validated submission zip")
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--v1-weights", default=None)
    ap.add_argument("--v2-weights", default=None)
    ap.add_argument("--models-pkl", default=None)
    ap.add_argument("--stage", default="P4B_5_full_union_rank2r", choices=STAGE_ORDER)
    ap.add_argument("--out-zip", default="/kaggle/working/submission.csv.zip")
    ap.add_argument("--checkpoint-jsonl", default="")
    ap.add_argument("--tmp-dir", default="/tmp/_sub_p4b_prob")
    ap.add_argument("--cpu-workers", type=int, default=2)
    ap.add_argument("--max-inflight", type=int, default=3)
    ap.add_argument("--tile-batch", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--smoke-synthetic", action="store_true")
    return ap.parse_args(argv)


def run_submission(args: argparse.Namespace) -> tuple[str, float, str]:
    import torch

    data_root = str(args.data_root)
    tmp_dir = str(args.tmp_dir)
    n_cpu = max(1, int(args.cpu_workers))
    inflight_lim = max(int(args.max_inflight), n_cpu)
    batch_sz = max(1, int(args.tile_batch))
    stage = str(args.stage)

    t_global = time.time()
    metric_dir = os.path.dirname(p4b.find("metric.py", data_root))
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric

    models_path = Path(args.models_pkl) if args.models_pkl else Path(p4b.find("phase4b_trained_models.pkl", "/kaggle"))
    models_sha = p4b.sha256_file(models_path)

    dev0 = "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev0 != "cpu":
        torch.backends.cudnn.benchmark = True
    n_gpus = torch.cuda.device_count()
    devices = [f"cuda:{i}" for i in range(max(1, n_gpus))] if dev0 != "cpu" else ["cpu"]

    v1_path = Path(args.v1_weights) if args.v1_weights else Path(p4b.find("resnet34d_b01_b10_ema.pt", data_root))
    v1_sha = p4b.sha256_file(v1_path)
    if not args.skip_sha_check:
        assert v1_sha.startswith(EXPECTED_V1_SHA_PREFIX), f"v1 SHA mismatch: {v1_sha}"
    ck1 = torch.load(v1_path, map_location="cpu", weights_only=False)
    base_v1 = p4b.build_resnet34d_unet(pretrained=False)
    base_v1.load_state_dict(ck1["model"] if (isinstance(ck1, dict) and "model" in ck1) else ck1)
    base_v1.eval()
    v1_nets = [copy.deepcopy(base_v1).to(d).eval() for d in devices]
    del base_v1, ck1

    v2_path = Path(args.v2_weights) if args.v2_weights else Path(p4b.find("convnext_tiny_v2_b01_b10_ema.pt", data_root))
    v2_sha = p4b.sha256_file(v2_path)
    if not args.skip_sha_check:
        assert v2_sha.startswith(EXPECTED_V2_SHA_PREFIX), f"v2 SHA mismatch: {v2_sha}"
    ck2 = torch.load(v2_path, map_location="cpu", weights_only=False)
    base_v2 = p4b.build_convnext_v2_unet(pretrained=False)
    base_v2.load_state_dict(ck2["model"] if (isinstance(ck2, dict) and "model" in ck2) else ck2)
    base_v2.eval()
    v2_nets = [copy.deepcopy(base_v2).to(d).eval() for d in devices]
    del base_v2, ck2
    gc.collect()

    sample_full = pd.read_csv(p4b.find("sample_submission.csv", data_root), dtype={"id": str})
    sample = sample_full.head(int(args.limit)).reset_index(drop=True) if args.limit and int(args.limit) > 0 else sample_full
    target_ids = set(sample["id"].astype(str))
    t_dirs = [p4b.find("test_images_01", data_root), p4b.find("test_images_02", data_root)]
    raw_paths = [os.path.join(d, f) for d in t_dirs for f in os.listdir(d) if f.endswith(".tif") and Path(f).stem in target_ids]
    t_paths = sort_paths_lpt(raw_paths)

    cfg_sig = compute_sub_config_signature(stage, v1_sha, v2_sha, models_sha)
    ckpt_path = Path(args.checkpoint_jsonl) if args.checkpoint_jsonl else None
    pred_map, curve_counts = (load_sub_checkpoint(ckpt_path, cfg_sig) if ckpt_path is not None else ({}, {}))
    pending_paths = [p for p in t_paths if Path(p).stem not in pred_map]

    print(
        f"Phase 4b-2 Sub | stage={stage} | v1={v1_sha[:12]} v2={v2_sha[:12]} pkl={models_sha[:12]} | "
        f"devices={devices} | wells={len(t_paths)} (resumed={len(t_paths) - len(pending_paths)}, pending={len(pending_paths)}) | "
        f"cpu={n_cpu}, inflight={inflight_lim}, batch={batch_sz}",
        flush=True,
    )

    os.makedirs(tmp_dir, exist_ok=True)
    work_q: queue.Queue = queue.Queue()
    for p in pending_paths:
        work_q.put(p)

    cpu_pool = mp.get_context("spawn").Pool(
        processes=n_cpu,
        maxtasksperchild=8,
        initializer=_init_sub_p4b_worker,
        initargs=(str(models_path), stage),
    )
    sem = threading.Semaphore(inflight_lim)
    lock = threading.Lock()
    pending_ckpt_rows: list[tuple[str, str, int]] = []
    errors: list[BaseException] = []
    done_cnt = [len(t_paths) - len(pending_paths)]

    def _gpu_driver(gi: int) -> None:
        while not errors:
            if (time.time() - t_global) > MAX_TOTAL_S:
                print(f"Runtime guard triggered on {devices[gi]} at {done_cnt[0]}/{len(t_paths)}; stopping.", flush=True)
                break
            try:
                img_p = work_q.get_nowait()
            except queue.Empty:
                break
            sem.acquire()
            try:
                wid_p = Path(img_p).stem
                p_paths_p = p4b.predict_well_5maps(img_p, v1_nets[gi], v2_nets[gi], devices[gi], batch_sz, tmp_dir)
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break

            def _on_done(res):
                wid_r, out_json, n_c = res
                flush_rows: list[tuple[str, str, int]] = []
                with lock:
                    pred_map[wid_r] = out_json
                    curve_counts[wid_r] = n_c
                    done_cnt[0] += 1
                    c_done = done_cnt[0]
                    if ckpt_path is not None:
                        pending_ckpt_rows.append((wid_r, out_json, n_c))
                        if len(pending_ckpt_rows) >= 20:
                            flush_rows = list(pending_ckpt_rows)
                            pending_ckpt_rows.clear()
                if flush_rows and ckpt_path is not None:
                    append_sub_checkpoint_rows(ckpt_path, flush_rows, cfg_sig)
                sem.release()
                if c_done <= 5 or c_done % 50 == 0 or c_done == len(t_paths):
                    print(f"  test inferred {c_done}/{len(t_paths)} ({(time.time() - t_global) / 60:.1f} min)", flush=True)

            def _on_err(exc):
                with lock:
                    errors.append(exc)
                sem.release()

            cpu_pool.apply_async(
                _sub_p4b_worker,
                ((wid_p, img_p, p_paths_p),),
                callback=_on_done,
                error_callback=_on_err,
            )

    try:
        if pending_paths:
            threads = [threading.Thread(target=_gpu_driver, args=(gi,), daemon=True) for gi in range(len(devices))]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
        cpu_pool.close()
        cpu_pool.join()
        if pending_ckpt_rows and ckpt_path is not None:
            append_sub_checkpoint_rows(ckpt_path, pending_ckpt_rows, cfg_sig)
            pending_ckpt_rows.clear()
        if errors:
            raise errors[0]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    sub_zip, size_mb, sub_sha = build_validated_submission_zip(sample, pred_map, metric, args.out_zip)
    cnts = np.array([curve_counts.get(str(i), 0) for i in sample["id"]], dtype=np.int64)
    print(
        f"VALIDATED {sub_zip} ({size_mb:.1f} MB, sha256={sub_sha}) | "
        f"non_empty={int((cnts > 0).sum())}/{len(sample)}, min/med/max_curves={int(cnts.min())}/{float(np.median(cnts)):.1f}/{int(cnts.max())}",
        flush=True,
    )
    print(f"DONE in {(time.time() - t_global) / 60:.1f} min -> {sub_zip}", flush=True)
    return sub_zip, size_mb, sub_sha


def _install_mock_torch_if_needed() -> None:
    try:
        import torch  # noqa: F401
        import timm  # noqa: F401
        return
    except ImportError:
        import contextlib
        import types

        class _T:
            def __init__(self, arr: np.ndarray):
                self.arr = np.asarray(arr)

            @property
            def shape(self):
                return self.arr.shape

            @property
            def dtype(self):
                return self.arr.dtype

            def numpy(self):
                return self.arr

            def to(self, *args, **kwargs):
                return self

            def permute(self, *dims):
                return _T(np.transpose(self.arr, dims))

            def float(self):
                return _T(self.arr.astype(np.float32))

            def flip(self, dims):
                return _T(np.flip(self.arr, axis=dims))

            def cpu(self):
                return self

            def clone(self):
                return _T(self.arr.copy())

            def __truediv__(self, val):
                return _T(self.arr / (val.arr if isinstance(val, _T) else val))

            def __add__(self, other):
                return _T(self.arr + (other.arr if isinstance(other, _T) else other))

            def __mul__(self, other):
                return _T(self.arr * (other.arr if isinstance(other, _T) else other))

            def __rmul__(self, other):
                return _T((other.arr if isinstance(other, _T) else other) * self.arr)

            def __getitem__(self, item):
                return _T(self.arr[item])

            def __setitem__(self, key, val):
                self.arr[key] = val.arr if isinstance(val, _T) else val

        class _FakeNet:
            def __init__(self, out_ch: int):
                self.out_ch = out_ch

            def load_state_dict(self, sd):
                return None

            def eval(self):
                return self

            def to(self, dev):
                return self

            def state_dict(self):
                return {"out_ch": self.out_ch}

            def __call__(self, t: _T) -> _T:
                x = t.arr
                ink = 1.0 - x[:, :3].mean(axis=1)
                c_logit = np.where(ink > 0.25, 3.5, -4.0).astype(np.float32)
                B, _, H, W = x.shape
                out = np.full((B, self.out_ch, H, W), -4.0, dtype=np.float32)
                out[:, 0] = c_logit
                if self.out_ch > 1:
                    out[:, 1] = c_logit
                if self.out_ch >= 5:
                    out[:, 4] = 3.0
                return _T(out)

        fake_torch = types.ModuleType("torch")
        fake_torch.uint8 = np.uint8
        fake_torch.float16 = np.float16
        fake_torch.float32 = np.float32
        fake_torch.bfloat16 = np.float32
        fake_torch.from_numpy = lambda arr: _T(arr)
        fake_torch.empty = lambda shape, dtype=np.uint8, pin_memory=False: _T(np.empty(shape, dtype=dtype))
        fake_torch.stack = lambda seq, dim=0: _T(np.stack([s.arr for s in seq], axis=dim))
        fake_torch.autocast = lambda *a, **kw: contextlib.nullcontext()
        fake_torch.inference_mode = lambda: contextlib.nullcontext()
        fake_torch.save = lambda obj, p: open(p, "wb").write(pickle.dumps(obj))
        fake_torch.load = lambda p, **kw: pickle.load(open(p, "rb"))
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0, empty_cache=lambda: None)
        fake_torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(benchmark=False))

        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = object
        fake_F = types.ModuleType("torch.nn.functional")
        fake_timm = types.ModuleType("timm")
        fake_timm.create_model = lambda backbone, **kw: types.SimpleNamespace(feature_info=types.SimpleNamespace(channels=lambda: [32, 64, 128, 256]))

        sys.modules["torch"] = fake_torch
        sys.modules["torch.nn"] = fake_nn
        sys.modules["torch.nn.functional"] = fake_F
        sys.modules["timm"] = fake_timm

        p4b.build_resnet34d_unet = lambda pretrained=False: _FakeNet(4)
        p4b.build_convnext_v2_unet = lambda pretrained=False: _FakeNet(p4b.V2_OUT_CHANNELS)


def run_smoke_synthetic() -> None:
    _install_mock_torch_if_needed()
    import torch

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        data_p = td_p / "data"
        out_p = td_p / "out"
        for sub in ("train_images_b11", "train_images_b12", "test_images_01", "test_images_02"):
            (data_p / sub).mkdir(parents=True, exist_ok=True)

        curve_pq_src = Path(__file__).resolve().parents[1] / "src" / "curve_pq.py"
        shutil.copy2(curve_pq_src, data_p / "metric.py")

        w1_p = td_p / "v1_smoke.pt"
        w2_p = td_p / "v2_smoke.pt"
        torch.save({"model": p4b.build_resnet34d_unet(pretrained=False).state_dict(), "is_ema": True}, w1_p)
        torch.save({"model": p4b.build_convnext_v2_unet(pretrained=False).state_dict(), "is_ema": True}, w2_p)

        def _make_well(split_dir: Path, wid: str):
            H, W = 384, 320
            img = np.full((H, W, 3), 250, dtype=np.uint8)
            ys = np.linspace(30.0, 340.0, 220)
            c1 = np.column_stack([110.0 + 40.0 * np.sin((ys - 30.0) / 80.0), ys])
            c2 = np.column_stack([210.0 - 40.0 * np.sin((ys - 30.0) / 80.0), ys])
            for arr, col in ((c1, (20, 20, 220)), (c2, (220, 20, 20))):
                pts_i = np.rint(arr).astype(np.int32)
                for p0, p1 in zip(pts_i[:-1], pts_i[1:]):
                    cv2.line(img, tuple(p0), tuple(p1), col, 2)
            Image.fromarray(img).save(split_dir / f"{wid}.tif")
            return wid, json.dumps([np.rint(c1).astype(int).tolist(), np.rint(c2).astype(int).tolist()]), json.dumps([[0, 0, W, H]])

        b11_rows = [_make_well(data_p / "train_images_b11", f"sb11_{i}") for i in range(3)]
        b12_rows = [_make_well(data_p / "train_images_b12", f"sb12_{i}") for i in range(2)]
        pd.DataFrame(b11_rows, columns=["id", "curves", "zone"]).to_csv(data_p / "train_curves_b11.csv", index=False)
        pd.DataFrame(b12_rows, columns=["id", "curves", "zone"]).to_csv(data_p / "train_curves_b12.csv", index=False)

        p4b.run_phase4b(
            out_dir=out_p,
            data_root=data_p,
            v1_weights=w1_p,
            v2_weights=w2_p,
            tmp_prob_dir=td_p / "tmp_prob",
            cpu_workers=1,
            max_inflight=1,
            tile_batch=2,
            n_b11_limit=3,
            b12_limit=2,
            skip_sha_check=True,
        )

        _make_well(data_p / "test_images_01", "st_01")
        _make_well(data_p / "test_images_02", "st_02")
        pd.DataFrame({"id": ["st_01", "st_02"], "curves": ["[]", "[]"]}).to_csv(data_p / "sample_submission.csv", index=False)

        sub_zip = out_p / "submission.csv.zip"
        ckpt_p = out_p / "ckpt.jsonl"
        ns = parse_args([
            "--data-root", str(data_p),
            "--v1-weights", str(w1_p),
            "--v2-weights", str(w2_p),
            "--models-pkl", str(out_p / "phase4b_trained_models.pkl"),
            "--stage", "P4B_5_full_union_rank2r",
            "--out-zip", str(sub_zip),
            "--checkpoint-jsonl", str(ckpt_p),
            "--tmp-dir", str(td_p / "sub_tmp"),
            "--cpu-workers", "1",
            "--max-inflight", "1",
            "--tile-batch", "2",
            "--skip-sha-check",
        ])
        run_submission(ns)
        assert sub_zip.is_file() and ckpt_p.is_file()
        with zipfile.ZipFile(sub_zip, "r") as zf:
            df_sub = pd.read_csv(zf.open("submission.csv"), dtype={"id": str})
        assert list(df_sub["id"]) == ["st_01", "st_02"]
        assert all(len(json.loads(c)) == 2 for c in df_sub["curves"])
        print("PHASE4B_SUB_SMOKE_OK!", flush=True)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.smoke_synthetic:
        run_smoke_synthetic()
        return
    run_submission(args)


if __name__ == "__main__":
    main()
