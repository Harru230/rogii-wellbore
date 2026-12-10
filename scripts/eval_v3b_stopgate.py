"""Evaluate Claude's `2026-12-09` Stop-Gate for `v3-B` on `b11` OOF (`n=180`, `b12 holdout135` untouched).

Gate (a): Crossing-edge separation (`raw_emb_cos_auc >= 0.70` and `v3b_linker_cross_auc > base_linker_cross_auc`).
Gate (b): End-to-end `b11` OOF PQ gain vs `P4B_5` baseline (`delta >= +0.010` and `P > 0.95`, 10,000x paired bootstrap).
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import gc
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
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

from src.phase4_linker_ranker import (
    EDGE_FEATURE_NAMES,
    EdgeLinkerGBDT,
    WindowRanker2Round,
    _greedy_best_match_score,
    build_window_training_data_for_well,
    enumerate_candidate_edges,
    extract_atomic_reeb_graph,
    label_candidate_edges_gt,
    solve_dag_mcf_tracks,
)
from src.reeb_v9_fast import carve_valley_prob_u8, hysteresis_mask, slice_and_pack_window_slots
from src.v2_extra_infer import CORE_H, CORE_W, CROP_H, CROP_W, OVERLAP, RAMP_PX, make_tile_blend_weights
from src.v3b_embedding import (
    EMB_DIM,
    EMB_EDGE_FEATURE_NAMES,
    build_convnext_v3b_unet,
    compute_arc_embeddings,
    compute_edge_embedding_features,
    evaluate_v3b_stopgate_decision,
)
from scripts.kaggle_phase4b_b11_dev280 import (
    EXPECTED_V1_SHA_PREFIX,
    N_B11_TRAIN,
    SEED,
    TILE_BATCH,
    _format_curves_json,
    _pack_oof_rank2_predictions,
    _pick_fast_scratch_dir,
    _select_two_thresh_indices,
    build_resnet34d_unet,
    extract_c4b_scored,
    find,
    s5_chains_to_candidate_tracks,
    sha256_file,
    sort_rows_lpt,
)
from scripts.kaggle_phase4b_plus_ablation import _paired_bootstrap, _prepare_metric_dir_plus

Image.MAX_IMAGE_PIXELS = None

V3B_PROB_NAMES: tuple[str, ...] = ("v2_c10", "ens_mix", "valley_u8", "mult2_u8", "in_zone_u8")


class EmbStripAccumulator:
    """Bounded-RAM strip accumulator for 5 probability maps (`uint8`) + `emb_dim` unit embeddings (`int8`)."""

    def __init__(
        self,
        H: int,
        W: int,
        emb_dim: int = EMB_DIM,
        n_prob_maps: int = 5,
        ov: int = OVERLAP,
        th: int = CORE_H,
        ramp_px: int = RAMP_PX,
        max_batch_tiles: int = 2,
    ):
        self.H = int(H)
        self.W = int(W)
        self.emb_dim = int(emb_dim)
        self.n_prob_maps = int(n_prob_maps)
        if int(max_batch_tiles) > 1:
            self.band_h = min(self.H, (int(max_batch_tiles) + 1) * int(th) + 4 * int(ov))
        else:
            self.band_h = min(self.H, int(th) + 4 * int(ov))
        self.ramp_px = int(ramp_px)
        self.strip_y0 = 0
        self.prob_acc = np.zeros((self.n_prob_maps, self.band_h, self.W), dtype=np.float32)
        self.emb_acc = np.zeros((self.emb_dim, self.band_h, self.W), dtype=np.float32)
        self.w_acc = np.zeros((self.band_h, self.W), dtype=np.float32)
        self.probs = np.zeros((self.n_prob_maps, self.H, self.W), dtype=np.uint8)
        self.emb_i8 = np.zeros((self.emb_dim, self.H, self.W), dtype=np.int8)
        self._weight_cache: dict[tuple[int, int, bool, bool, bool, bool], np.ndarray] = {}

    def add_tile(
        self,
        y0: int,
        x0: int,
        prob_logits_mhw: np.ndarray,
        emb_dhw: np.ndarray,
        top_ramp: bool,
        bot_ramp: bool,
        left_ramp: bool,
        right_ramp: bool,
    ) -> None:
        _, hh, ww = prob_logits_mhw.shape
        ry0 = y0 - self.strip_y0
        ry1 = ry0 + hh
        if ry0 < 0 or ry1 > self.band_h:
            raise ValueError(f"Tile [{y0}:{y0 + hh}] exceeds strip [{self.strip_y0}:{self.strip_y0 + self.band_h}]")
        key = (int(hh), int(ww), bool(top_ramp), bool(bot_ramp), bool(left_ramp), bool(right_ramp))
        w = self._weight_cache.get(key)
        if w is None:
            w = make_tile_blend_weights(hh, ww, top_ramp, bot_ramp, left_ramp, right_ramp, ramp_px=self.ramp_px).astype(np.float32)
            self._weight_cache[key] = w
        self.prob_acc[:, ry0:ry1, x0:x0 + ww] += w[None, :, :] * prob_logits_mhw.astype(np.float32, copy=False)
        self.emb_acc[:, ry0:ry1, x0:x0 + ww] += w[None, :, :] * emb_dhw.astype(np.float32, copy=False)
        self.w_acc[ry0:ry1, x0:x0 + ww] += w

    def flush_up_to(self, y_ready: int, row_chunk: int = 128) -> None:
        y_ready = min(self.H, max(self.strip_y0, int(y_ready)))
        n_rows = y_ready - self.strip_y0
        if n_rows <= 0:
            return
        eps_w = np.float32(1e-6)
        eps_n = np.float32(1e-4)
        c_lo, c_hi = np.float32(-20.0), np.float32(20.0)
        one_f, scale_u8, scale_i8 = np.float32(1.0), np.float32(255.0), np.float32(127.0)
        for r0 in range(0, n_rows, row_chunk):
            r1 = min(n_rows, r0 + row_chunk)
            w_sub = np.maximum(self.w_acc[r0:r1], eps_w)
            inv_w = (one_f / w_sub)[None, :, :]
            l_sub = np.clip(self.prob_acc[:, r0:r1] * inv_w, c_lo, c_hi)
            p_sub = one_f / (one_f + np.exp(-l_sub))
            self.probs[:, self.strip_y0 + r0:self.strip_y0 + r1] = np.clip(
                np.rint(p_sub * scale_u8), np.float32(0.0), scale_u8
            ).astype(np.uint8)

            e_sub = self.emb_acc[:, r0:r1] * inv_w
            nrm = np.sqrt(np.sum(e_sub * e_sub, axis=0, keepdims=True))
            inv_e = np.where(nrm > eps_n, one_f / np.maximum(nrm, eps_w), np.float32(0.0))
            e_norm = e_sub * inv_e
            self.emb_i8[:, self.strip_y0 + r0:self.strip_y0 + r1] = np.clip(
                np.rint(e_norm * scale_i8), np.float32(-127.0), scale_i8
            ).astype(np.int8)

        tail = self.band_h - n_rows
        if tail > 0:
            self.prob_acc[:, :tail] = self.prob_acc[:, n_rows:]
            self.emb_acc[:, :tail] = self.emb_acc[:, n_rows:]
            self.w_acc[:tail] = self.w_acc[n_rows:]
        self.prob_acc[:, tail:] = np.float32(0.0)
        self.emb_acc[:, tail:] = np.float32(0.0)
        self.w_acc[tail:] = np.float32(0.0)
        self.strip_y0 = y_ready

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        self.flush_up_to(self.H)
        self.prob_acc = np.zeros(0, dtype=np.float32)
        self.emb_acc = np.zeros(0, dtype=np.float32)
        self.w_acc = np.zeros(0, dtype=np.float32)
        return self.probs, self.emb_i8


def predict_well_v3b_maps(
    img_p: str,
    m1: Any,
    m3b: Any,
    device: Any,
    batch_sz: int,
    tmp_dir: str,
    emb_dim: int = EMB_DIM,
) -> dict[str, str]:
    import torch

    wid = Path(img_p).stem
    with Image.open(img_p) as im:
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)
    ys, xs = list(range(0, H, CORE_H)), list(range(0, W, CORE_W))
    all_tiles = [(yi, y, xi, x) for yi, y in enumerate(ys) for xi, x in enumerate(xs)]
    dev_s = str(device)

    def _run_pass(cur_bs: int) -> tuple[np.ndarray, np.ndarray]:
        acc = EmbStripAccumulator(H, W, emb_dim=emb_dim, n_prob_maps=5, ov=OVERLAP, th=CORE_H, ramp_px=RAMP_PX, max_batch_tiles=cur_bs)
        batch_np = np.empty((2 * cur_bs, CROP_H, CROP_W, 4), dtype=np.uint8)
        with torch.inference_mode():
            for b0 in range(0, len(all_tiles), cur_bs):
                sel = all_tiles[b0:b0 + cur_bs]
                n_sel = len(sel)
                batch_np.fill(255)
                meta = []
                for j, (yi, y, xi, x) in enumerate(sel):
                    y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
                    y1, x1 = min(H, y + CORE_H + OVERLAP), min(W, x + CORE_W + OVERLAP)
                    crop = img[y0:y1, x0:x1]
                    hh, ww = crop.shape[:2]
                    gx_slice = gx_lut[x0:x0 + ww][None, :]
                    batch_np[j, :hh, :ww, :3] = crop
                    batch_np[j, :, :ww, 3] = gx_slice
                    batch_np[cur_bs + j, :hh, :ww, :3] = crop[::-1]
                    batch_np[cur_bs + j, :, :ww, 3] = gx_slice
                    meta.append((yi, xi, y0, x0, hh, ww))

                t_both = torch.from_numpy(batch_np).to(device).permute(0, 3, 1, 2).float() * (1.0 / 255.0)
                ctx_cm = torch.autocast("cuda", dtype=torch.float16) if dev_s.startswith("cuda") else contextlib.nullcontext()
                with ctx_cm:
                    o1_all = m1(t_both)[:, 0]
                    o2_all, emb_all = m3b(t_both, return_emb=True)

                if dev_s.startswith("cuda") and hasattr(o2_all, "flip"):
                    import torch.nn.functional as F

                    fwd1 = o1_all[:n_sel].float()
                    vf1 = torch.flip(o1_all[cur_bs:cur_bs + n_sel].float(), dims=[-2])
                    fwd2 = o2_all[:n_sel].float()
                    vf2 = torch.flip(o2_all[cur_bs:cur_bs + n_sel].float(), dims=[-2])
                    l1 = 0.5 * (fwd1 + vf1)
                    l2_c10 = 0.5 * (fwd2[:, 0] + vf2[:, 0])
                    l2_c15 = 0.5 * (fwd2[:, 1] + vf2[:, 1])
                    ens_mix = 0.45 * l1 + 0.30 * l2_c15 + 0.25 * l2_c10
                    val = 0.5 * (fwd2[:, 2] + vf2[:, 2])
                    m2_p = 0.5 * (fwd2[:, 3] + vf2[:, 3])
                    iz = 0.5 * (fwd2[:, 4] + vf2[:, 4])
                    probs_b = torch.stack([l2_c10, ens_mix, val, m2_p, iz], dim=1).cpu().numpy()
                    # Forward-only embedding inference: never average instance descriptors across V-flip TTA
                    emb_b = F.normalize(emb_all[:n_sel].float(), p=2.0, dim=1, eps=1e-6).cpu().numpy()
                    for j, (yi, xi, y0, x0, hh, ww) in enumerate(meta):
                        if y0 + hh > acc.strip_y0 + acc.band_h:
                            acc.flush_up_to(y0)
                        acc.add_tile(
                            y0, x0, probs_b[j, :, :hh, :ww], emb_b[j, :, :hh, :ww],
                            top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)), left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                        )
                else:
                    o1_np = o1_all.float().cpu().numpy()
                    o2_np = o2_all.float().cpu().numpy()
                    emb_np = emb_all.float().cpu().numpy()
                    for j, (yi, xi, y0, x0, hh, ww) in enumerate(meta):
                        if y0 + hh > acc.strip_y0 + acc.band_h:
                            acc.flush_up_to(y0)
                        l1 = np.float32(0.5) * (o1_np[j, :hh, :ww] + o1_np[cur_bs + j, :hh, :ww][::-1, :])
                        l2_c10 = np.float32(0.5) * (o2_np[j, 0, :hh, :ww] + o2_np[cur_bs + j, 0, :hh, :ww][::-1, :])
                        l2_c15 = np.float32(0.5) * (o2_np[j, 1, :hh, :ww] + o2_np[cur_bs + j, 1, :hh, :ww][::-1, :])
                        ens_mix = np.float32(0.45) * l1 + np.float32(0.30) * l2_c15 + np.float32(0.25) * l2_c10
                        val = np.float32(0.5) * (o2_np[j, 2, :hh, :ww] + o2_np[cur_bs + j, 2, :hh, :ww][::-1, :])
                        m2_p = np.float32(0.5) * (o2_np[j, 3, :hh, :ww] + o2_np[cur_bs + j, 3, :hh, :ww][::-1, :])
                        iz = np.float32(0.5) * (o2_np[j, 4, :hh, :ww] + o2_np[cur_bs + j, 4, :hh, :ww][::-1, :])
                        prob_j = np.stack([l2_c10, ens_mix, val, m2_p, iz], axis=0)
                        # Forward-only embedding inference: never average instance descriptors across V-flip TTA
                        e_j = emb_np[j, :, :hh, :ww].astype(np.float32, copy=False)
                        e_nrm = np.sqrt(np.sum(e_j * e_j, axis=0, keepdims=True))
                        e_j = np.where(e_nrm > np.float32(1e-6), e_j / np.maximum(e_nrm, np.float32(1e-6)), np.float32(0.0))
                        acc.add_tile(
                            y0, x0, prob_j, e_j,
                            top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)), left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                        )
                if b0 + n_sel >= len(all_tiles):
                    acc.flush_up_to(H)
        return acc.finish()

    res = None
    bs_cands = [1] if dev_s == "cpu" else sorted({max(1, int(batch_sz)), max(1, int(batch_sz) // 2), 1}, reverse=True)
    for cur_bs in bs_cands:
        try:
            res = _run_pass(cur_bs)
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 1 and dev_s.startswith("cuda"):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                continue
            raise
    assert res is not None
    probs, emb_i8 = res
    del img
    os.makedirs(tmp_dir, exist_ok=True)
    p_paths: dict[str, str] = {}
    for idx, nm in enumerate(V3B_PROB_NAMES):
        p_m = f"{tmp_dir}/{wid}_{nm}.npy"
        np.save(p_m, probs[idx])
        p_paths[nm] = p_m
    p_emb = f"{tmp_dir}/{wid}_emb_i8.npy"
    np.save(p_emb, emb_i8)
    p_paths["emb_i8"] = p_emb
    del probs, emb_i8
    gc.collect()
    return p_paths


def _b11_v3b_extract_worker(item: tuple) -> dict[str, Any]:
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    wid, img_p, gt_c, gt_z, p_paths, cache_dir = item
    img = None
    maps: dict[str, np.ndarray] = {}
    try:
        for nm in V3B_PROB_NAMES + ("emb_i8",):
            p_m = p_paths.get(nm, "")
            if p_m and os.path.exists(p_m):
                maps[nm] = np.load(p_m)
    finally:
        for p_m in p_paths.values():
            if p_m and os.path.exists(p_m):
                try:
                    os.remove(p_m)
                except OSError:
                    pass

    try:
        with Image.open(img_p) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        W = int(img.shape[1])
        v2_c10 = maps["v2_c10"]
        ens_mix = maps["ens_mix"]
        valley_u8 = maps["valley_u8"]
        mult2_u8 = maps["mult2_u8"]
        in_zone_u8 = maps["in_zone_u8"]
        emb_i8 = maps["emb_i8"]

        prob_eff = carve_valley_prob_u8(v2_c10, valley_u8, alpha=0.35)
        fg = hysteresis_mask(prob_eff, hi_thr=0.60, lo_thr=0.36)

        graph_base = extract_atomic_reeb_graph(
            fg, image=img, prob_u8=v2_c10, split_prob_u8=prob_eff, ens_prob_u8=ens_mix,
            valley_u8=valley_u8, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, min_arc_len=12.0, emb_i8=None,
        )
        ce_base, X_base = enumerate_candidate_edges(graph_base, image=img, prob_u8=ens_mix, valley_u8=valley_u8)
        arc_embs_base = compute_arc_embeddings(graph_base, emb_i8)
        X_emb_base = compute_edge_embedding_features(graph_base, ce_base, arc_embs_base)
        y_base = label_candidate_edges_gt(graph_base, ce_base, gt_c)

        graph_v3b = extract_atomic_reeb_graph(
            fg, image=img, prob_u8=v2_c10, split_prob_u8=prob_eff, ens_prob_u8=ens_mix,
            valley_u8=valley_u8, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, min_arc_len=12.0, emb_i8=emb_i8,
        )
        ce_v3b, X_v3b_raw = enumerate_candidate_edges(graph_v3b, image=img, prob_u8=ens_mix, valley_u8=valley_u8)
        arc_embs = compute_arc_embeddings(graph_v3b, emb_i8)
        X_emb = compute_edge_embedding_features(graph_v3b, ce_v3b, arc_embs)
        X_v3b = np.hstack([X_v3b_raw, X_emb]).astype(np.float32) if len(X_v3b_raw) > 0 else np.zeros((0, len(EDGE_FEATURE_NAMES) + len(EMB_EDGE_FEATURE_NAMES)), dtype=np.float32)
        y_v3b = label_candidate_edges_gt(graph_v3b, ce_v3b, gt_c)

        _, meta_c10 = extract_c4b_scored(v2_c10, image=img, valley_u8=None, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, hi_thr=0.60, lo_thr=0.36, valley_alpha=0.0, min_in_zone=0.0)
        c10_tracks = s5_chains_to_candidate_tracks(meta_c10["chains"], image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, has_inzone=True, min_track_len=80.0, source_tag="c4b_c10")
        _, meta_ens = extract_c4b_scored(ens_mix, image=img, valley_u8=None, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, hi_thr=0.63, lo_thr=0.40, valley_alpha=0.0, min_in_zone=0.0)
        ens_tracks = s5_chains_to_candidate_tracks(meta_ens["chains"], image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, has_inzone=True, min_track_len=80.0, source_tag="c4b_ens")

        os.makedirs(cache_dir, exist_ok=True)
        with open(os.path.join(cache_dir, f"{wid}.pkl"), "wb") as f:
            pickle.dump(
                {
                    "wid": wid, "img_w": W, "gt_json": gt_c, "zone_json": gt_z,
                    "graph_base": graph_base, "ce_base": ce_base,
                    "graph_v3b": graph_v3b, "ce_v3b": ce_v3b,
                    "c10_tracks": c10_tracks, "ens_tracks": ens_tracks,
                },
                f, protocol=pickle.HIGHEST_PROTOCOL,
            )
        return {"wid": wid, "X_base": X_base, "X_emb_base": X_emb_base, "y_base": y_base, "X_v3b": X_v3b, "y_v3b": y_v3b}
    finally:
        maps.clear()
        if img is not None:
            del img
        gc.collect()


def run_v3b_stopgate(
    data_root: str | Path,
    out_dir: str | Path,
    v3b_weights: str | Path,
    v1_weights: str | Path | None = None,
    cpu_workers: int = 2,
    max_inflight: int = 2,
    tile_batch: int = 2,
    n_b11_limit: int = N_B11_TRAIN,
    skip_sha_check: bool = False,
) -> dict[str, Any]:
    import torch

    t_start = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    data_root_str = str(data_root)
    tmp_prob_str = os.path.join(tempfile.gettempdir(), f"_v3b_sg_prob_{os.getpid()}")
    cache_dir = os.path.join(tempfile.gettempdir(), f"_v3b_sg_cache_{os.getpid()}")
    shutil.rmtree(cache_dir, ignore_errors=True)
    shutil.rmtree(tmp_prob_str, ignore_errors=True)
    atexit.register(shutil.rmtree, cache_dir, True)
    atexit.register(shutil.rmtree, tmp_prob_str, True)

    metric_dir = _prepare_metric_dir_plus(data_root_str)
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    v1_path = Path(v1_weights) if v1_weights else Path(find("resnet34d_b01_b10_ema.pt", data_root_str))
    v1_sha = sha256_file(v1_path)
    if not skip_sha_check:
        assert v1_sha.startswith(EXPECTED_V1_SHA_PREFIX), f"v1 SHA mismatch: {v1_sha}"

    ck1 = torch.load(v1_path, map_location="cpu", weights_only=False)
    m1 = build_resnet34d_unet(pretrained=False)
    m1.load_state_dict(ck1["model"] if (isinstance(ck1, dict) and "model" in ck1) else ck1)
    m1 = m1.to(device).eval()

    ck3 = torch.load(str(v3b_weights), map_location="cpu", weights_only=False)
    emb_dim = int(ck3.get("emb_dim", EMB_DIM)) if isinstance(ck3, dict) else EMB_DIM
    m3b = build_convnext_v3b_unet(pretrained=False, emb_dim=emb_dim)
    m3b.load_state_dict(ck3["model"] if (isinstance(ck3, dict) and "model" in ck3) else ck3)
    m3b = m3b.to(device).eval()

    b11_csv = find("train_curves_b11.csv", data_root_str)
    b11_imgs = find("train_images_b11", data_root_str)
    b11_full = pd.read_csv(b11_csv, dtype={"id": str})
    b11_full["Usage"] = "Public"
    b11_sub = b11_full.sample(min(int(n_b11_limit), len(b11_full)), random_state=SEED).reset_index(drop=True)
    b11_rows = sort_rows_lpt([(str(r.id), os.path.join(b11_imgs, f"{r.id}.tif"), r.curves, r.zone) for r in b11_sub.itertuples(index=False)])

    os.makedirs(tmp_prob_str, exist_ok=True)
    work_q: queue.Queue = queue.Queue()
    for row in b11_rows:
        work_q.put(row)
    cpu_pool = mp.get_context("spawn").Pool(processes=max(1, int(cpu_workers)), maxtasksperchild=6)
    sem = threading.Semaphore(max(1, int(max_inflight)))
    lock = threading.Lock()
    b11_items: list[dict[str, Any]] = []
    errors: list[BaseException] = []

    def _on_sg_done(res):
        with lock:
            b11_items.append(res)
            c_done = len(b11_items)
        sem.release()
        if c_done <= 3 or c_done % 25 == 0 or c_done == len(b11_rows):
            print(f"  [v3b_sg] {c_done}/{len(b11_rows)} wells ({(time.time() - t_start) / 60:.1f} min)", flush=True)

    def _on_sg_err(exc):
        with lock:
            errors.append(exc)
        sem.release()

    def _driver() -> None:
        while not errors:
            try:
                wid, img_p, gt_c, gt_z = work_q.get_nowait()
            except queue.Empty:
                break
            sem.acquire()
            try:
                p_paths = predict_well_v3b_maps(img_p, m1, m3b, device, tile_batch, tmp_prob_str, emb_dim=emb_dim)
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break
            cpu_pool.apply_async(
                _b11_v3b_extract_worker,
                ((wid, img_p, gt_c, gt_z, p_paths, cache_dir),),
                callback=_on_sg_done,
                error_callback=_on_sg_err,
            )

    th = threading.Thread(target=_driver, daemon=True)
    th.start()
    th.join()
    cpu_pool.close()
    cpu_pool.join()
    shutil.rmtree(tmp_prob_str, ignore_errors=True)
    if errors:
        raise errors[0]

    used_wids = {it["wid"] for it in b11_items}
    b11_used_df = b11_sub[b11_sub["id"].astype(str).isin(used_wids)].reset_index(drop=True)
    b11_wids = [str(w) for w in b11_used_df["id"]]

    Xb = np.vstack([it["X_base"] for it in b11_items if len(it["X_base"]) > 0]).astype(np.float32)
    X_emb_base_all = np.vstack([it["X_emb_base"] for it in b11_items if len(it["X_emb_base"]) > 0]).astype(np.float32)
    Xb_plus_emb = np.hstack([Xb, X_emb_base_all]).astype(np.float32) if len(Xb) > 0 else np.zeros((0, len(EDGE_FEATURE_NAMES) + len(EMB_EDGE_FEATURE_NAMES)), dtype=np.float32)
    yb = np.concatenate([it["y_base"] for it in b11_items if len(it["y_base"]) > 0])
    gb = np.concatenate([np.full(len(it["y_base"]), it["wid"]) for it in b11_items if len(it["y_base"]) > 0])

    Xv = np.vstack([it["X_v3b"] for it in b11_items if len(it["X_v3b"]) > 0]).astype(np.float32)
    yv = np.concatenate([it["y_v3b"] for it in b11_items if len(it["y_v3b"]) > 0])
    gv = np.concatenate([np.full(len(it["y_v3b"]), it["wid"]) for it in b11_items if len(it["y_v3b"]) > 0])

    n_splits = min(5, max(2, len(used_wids)))
    linker_base = EdgeLinkerGBDT(seed=SEED)
    ep_base = linker_base.fit_oof(Xb, yb, gb, n_splits=n_splits)
    linker_base_plus_emb = EdgeLinkerGBDT(seed=SEED)
    ep_base_plus_emb = linker_base_plus_emb.fit_oof(Xb_plus_emb, yb, gb, n_splits=n_splits)

    linker_v3b = EdgeLinkerGBDT(seed=SEED)
    ep_v3b = linker_v3b.fit_oof(Xv, yv, gv, n_splits=n_splits)

    # Gate (a): exact apples-to-apples comparison on identical `graph_base` crossing edges
    cross_b = (Xb[:, 0] > 0.5) | (Xb[:, 10] > 1.5) | (Xb[:, 11] > 1.5)
    if np.any(cross_b) and len(np.unique(yb[cross_b])) > 1:
        base_cross_auc = float(roc_auc_score(yb[cross_b], ep_base[cross_b]))
        v3b_cross_auc = float(roc_auc_score(yb[cross_b], ep_base_plus_emb[cross_b]))
        raw_emb_cos_auc = float(roc_auc_score(yb[cross_b], X_emb_base_all[cross_b, 0]))
    else:
        base_cross_auc = float(roc_auc_score(yb, ep_base))
        v3b_cross_auc = float(roc_auc_score(yb, ep_base_plus_emb))
        raw_emb_cos_auc = float(roc_auc_score(yb, X_emb_base_all[:, 0])) if len(np.unique(yb)) > 1 else 0.5

    ep_b_map, ep_v_map = {}, {}
    ob, ov = 0, 0
    for it in b11_items:
        mb, mv = len(it["y_base"]), len(it["y_v3b"])
        ep_b_map[it["wid"]] = ep_base[ob:ob + mb]
        ep_v_map[it["wid"]] = ep_v3b[ov:ov + mv]
        ob += mb
        ov += mv

    del b11_items, Xb, X_emb_base_all, Xb_plus_emb, yb, gb, Xv, yv, gv, ep_base, ep_base_plus_emb, ep_v3b
    gc.collect()

    def _fit_eval_union(win_recs):
        rk = WindowRanker2Round(seed=SEED, accept_train_delta=0.38)
        oof = rk.fit_oof(win_recs, n_splits=n_splits)
        off = 0
        for wr in win_recs:
            for c in wr.get("_ord_cands", []):
                c["oof_r2"] = float(oof[off])
                off += 1
        pred_map = _pack_oof_rank2_predictions(win_recs, tau_first=0.16, tau_win=0.28, alpha_pq=0.0, target_wids=b11_wids)
        sub_w = pd.DataFrame({"id": b11_wids, "curves": [pred_map[w] for w in b11_wids]})
        det = metric.score_per_well(b11_used_df, sub_w, "id", details=True, n_jobs=min(4, os.cpu_count() or 1))
        return {w: (float(det[w][0]) if det.get(w) is not None else None) for w in b11_wids}

    wr_base: list[dict[str, Any]] = []
    for wid in b11_wids:
        with open(os.path.join(cache_dir, f"{wid}.pkl"), "rb") as f:
            rec = pickle.load(f)
        tr_b = solve_dag_mcf_tracks(rec["graph_base"], rec["ce_base"], ep_b_map[wid], tau_edge=0.45, enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0)
        _, _, wb = build_window_training_data_for_well(tr_b + rec["c10_tracks"] + rec["ens_tracks"], rec["img_w"], rec["gt_json"], rec["zone_json"], wid)
        for wr_rec in wb:
            for cand in wr_rec.get("cands", []):
                cand.pop("tree", None)
        wr_base.extend(wb)
    pw_base = _fit_eval_union(wr_base)
    del wr_base, ep_b_map
    gc.collect()

    wr_v3b: list[dict[str, Any]] = []
    for wid in b11_wids:
        with open(os.path.join(cache_dir, f"{wid}.pkl"), "rb") as f:
            rec = pickle.load(f)
        tr_v = solve_dag_mcf_tracks(rec["graph_v3b"], rec["ce_v3b"], ep_v_map[wid], tau_edge=0.45, enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0)
        _, _, wv = build_window_training_data_for_well(tr_v + rec["c10_tracks"] + rec["ens_tracks"], rec["img_w"], rec["gt_json"], rec["zone_json"], wid)
        for wr_rec in wv:
            for cand in wr_rec.get("cands", []):
                cand.pop("tree", None)
        wr_v3b.extend(wv)
    shutil.rmtree(cache_dir, ignore_errors=True)
    pw_v3b = _fit_eval_union(wr_v3b)
    del wr_v3b, ep_v_map
    gc.collect()
    boot = _paired_bootstrap(pw_base, pw_v3b, b11_wids, seed=SEED)

    dec = evaluate_v3b_stopgate_decision(
        raw_emb_cos_auc=raw_emb_cos_auc,
        base_linker_cross_auc=base_cross_auc,
        v3b_linker_cross_auc=v3b_cross_auc,
        delta_b11_oof=boot["delta"],
        p_improve=boot["p"],
    )
    dec.update({
        "n_b11": len(b11_wids),
        "b11_oof_base_pq": boot["ref"],
        "b11_oof_v3b_pq": boot["cand"],
        "boot_se": boot["se"],
        "boot_ci": boot["ci"],
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
    })

    (out_p / "V3B_STOPGATE_DECISION.json").write_text(json.dumps(dec, indent=2) + "\n", encoding="utf-8")
    rep = [
        f"=== v3-B 2026-12-09 STOP-GATE EVALUATION (b11 n={len(b11_wids)}) ===",
        f"Gate (a): raw_emb_cos_auc={raw_emb_cos_auc:.4f} | base_cross_auc={base_cross_auc:.4f} | v3b_cross_auc={v3b_cross_auc:.4f} -> {'PASS' if dec['gate_a_pass'] else 'FAIL'}",
        f"Gate (b): b11 OOF union {boot['ref']:.4f} -> {boot['cand']:.4f} | delta={boot['delta']:+.4f} (SE={boot['se']:.4f}, P={boot['p']:.4f}) -> {'PASS' if dec['gate_b_pass'] else 'FAIL'}",
        f"FINAL DECISION: {dec['decision']}",
    ]
    (out_p / "v3b_stopgate_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep), flush=True)
    return dec


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate v3-B 2026-12-09 Stop-Gate on b11 OOF")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--v3b-weights", required=True)
    ap.add_argument("--v1-weights", default="")
    ap.add_argument("--cpu-workers", type=int, default=2)
    ap.add_argument("--max-inflight", type=int, default=2)
    ap.add_argument("--tile-batch", type=int, default=2)
    ap.add_argument("--n-b11-limit", type=int, default=N_B11_TRAIN)
    ap.add_argument("--skip-sha-check", action="store_true")
    args = ap.parse_args()
    run_v3b_stopgate(
        data_root=args.data_root,
        out_dir=args.out_dir,
        v3b_weights=args.v3b_weights,
        v1_weights=args.v1_weights or None,
        cpu_workers=args.cpu_workers,
        max_inflight=args.max_inflight,
        tile_batch=args.tile_batch,
        n_b11_limit=args.n_b11_limit,
        skip_sha_check=bool(args.skip_sha_check),
    )


if __name__ == "__main__":
    main()
