"""TEST B (2h A6000): Visual CNN Candidate Verifier (`resnet34d.ra2_in1k` [Apache-2.0]) -> Ranker Boost.

Strict protocol & gate:
  1. Loads exact `160 b11` training wells (disjoint from `b11_eval80` & `b12`) and `280 dev280` wells
     (`holdout135` 100% locked/asserted disjoint) from `df_fusion_v1` + `df_fusion_v2` caches.
  2. Trains 5-fold well-grouped `GroupKFold` `CandidateCNNVerifier` (`resnet34d.ra2_in1k` [Apache-2.0, in1k-only])
     strictly OOF on `b11` candidates (input: 5-ch `(RGB, cand_mask, other_cands_mask)` at `384 x 384`, `bf16`,
     `num_workers=2`, authentic 25% synthetic 1-bit/P + H/V flip augmentation).
  3. Infers 5-fold ensemble `(cnn_f1, cnn_p_match)` on `b12-dev280` streaming 1 well at a time (<1 GB RAM).
  4. Appends 4 visual verifier features (`cnn_f1`, `cnn_p_match`, `cnn_f1_rel_to_win_top`, `cnn_f1_gap_to_win_top`)
     into `C1WindowRanker2Round`, retrains strictly on `b11 OOF`, and evaluates `[b12-dev280-nested]` (overall,
     `gt 1-2`, `gt 3-5`, `gt >= 6`, 4-mode breakdown, 37.6% non-RGB test shift, 10,000-draw paired bootstrap vs C1).
  5. GO GATE B: `[b12-dev280-nested]` improves by `>= +0.008` over C1 anchor (especially in `gt 3-5`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.run_bakeoff import check_disk_guard  # noqa: E402
from scripts.train_a100_convnext_v2 import atomic_torch_save, find  # noqa: E402
from scripts.train_c1_fusion import (  # noqa: E402
    C1_SEL_GRID,
    _build_b11_worker,
    _load_sliced_b11_records,
    _pack_c1_oof_predictions,
    _predict_pack_c1_well,
    _slice_stage_records,
    _test_shift_weighted_pq,
)
from scripts.train_denseflux_fusion_ranker import (  # noqa: E402
    DEFAULT_B11_EXCLUDE,
    SEED,
    _load_fast_metric,
    _load_zpkl,
    _window_crowding_breakdown,
)
from scripts.train_phase5_fusion_ranker import (  # noqa: E402
    _atomic_pickle_dump,
    _atomic_write_text,
    _git_commit_short,
    _load_excluded_b11_wells,
    paired_bootstrap,
)
from scripts.train_phase5_query_inst import _read_rgb_crop  # noqa: E402
from src.c1_fusion_ranker import (  # noqa: E402
    C1_FUSION_FEATURE_NAMES,
    C1WindowRanker2Round,
    add_c1_fusion_features,
    select_expected_pq_indices,
)
from src.cnn_verifier import (  # noqa: E402
    VERIFIER_BACKBONE_DEFAULT,
    VERIFIER_SIZE,
    CandidateCNNVerifier,
    rasterize_curve_mask_in_window,
    verifier_loss,
)
from src.curve_pq import WINDOW  # noqa: E402
from src.denseflux_fusion import (  # noqa: E402
    DF2_ALT_TAG,
    DF2_MAIN_TAG,
    DF2_TWIN_TAG,
    DF_ALT_TAG,
    DF_MAIN_TAG,
    DF_TWIN_TAG,
)
from src.phase4_linker_ranker import _greedy_best_match_score, extract_window_candidates  # noqa: E402
from src.phase5_streams import union_tracks  # noqa: E402
from src.seed2curve import apply_synthetic_1bit_palette_aug  # noqa: E402

CNN_EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "cnn_f1",
    "cnn_p_match",
    "cnn_f1_rel_to_win_top",
    "cnn_f1_gap_to_win_top",
)
C1_PLUS_CNN_FEATURE_NAMES: tuple[str, ...] = C1_FUSION_FEATURE_NAMES + CNN_EXTRA_FEATURE_NAMES


def _preload_window_rgb_thumbs(
    img_dir: str,
    records: Sequence[dict[str, Any]],
    out_hw: tuple[int, int] = VERIFIER_SIZE,
) -> tuple[dict[tuple[str, int], np.ndarray], dict[str, tuple[int, int]]]:
    """Load 1x resized `(H_v, W_v, 3) uint8` RGB thumbnail per `(wid, k)` window (compact ~2.5 GB RAM for b11)."""
    by_wid: dict[str, set[int]] = {}
    for wr in records:
        by_wid.setdefault(str(wr["well_id"]), set()).add(int(wr["k"]))

    thumbs: dict[tuple[str, int], np.ndarray] = {}
    wh_map: dict[str, tuple[int, int]] = {}
    oh, ow = int(out_hw[0]), int(out_hw[1])

    for idx, (wid, ks) in enumerate(sorted(by_wid.items()), 1):
        img_p = os.path.join(img_dir, f"{wid}.tif")
        with Image.open(img_p) as im:
            w, h = im.size
        wh_map[wid] = (int(w), int(h))
        for k in sorted(ks):
            y0 = max(0, int(k) * int(WINDOW))
            y1 = min(int(h), (int(k) + 1) * int(WINDOW))
            if y1 <= y0:
                thumbs[(wid, k)] = np.full((oh, ow, 3), 255, dtype=np.uint8)
                continue
            crop = _read_rgb_crop(img_p, y0, y1, int(w))
            if crop.shape[0] < int(WINDOW):
                pad = np.full((int(WINDOW), int(w), 3), 255, dtype=np.uint8)
                pad[: crop.shape[0]] = crop
                crop = pad
            thumbs[(wid, k)] = cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_AREA)
        if idx % 40 == 0 or idx == len(by_wid):
            print(f"  preloaded RGB thumbs: {idx}/{len(by_wid)} wells ({len(thumbs)} windows)", flush=True)
    return thumbs, wh_map


def _precompute_window_union_masks(
    records: Sequence[dict[str, Any]],
    wh_map: dict[str, tuple[int, int]],
    out_hw: tuple[int, int] = VERIFIER_SIZE,
) -> dict[tuple[str, int], np.ndarray]:
    """Build per-window uint8 sum-of-candidate-masks so `other_mask = clip(union - cand, 0, 2) * 0.5` is O(1)."""
    oh, ow = int(out_hw[0]), int(out_hw[1])
    unions: dict[tuple[str, int], np.ndarray] = {}
    for wr in records:
        wid = str(wr["well_id"])
        k = int(wr["k"])
        w, _h = wh_map[wid]
        y0 = float(k * int(WINDOW))
        acc = np.zeros((oh, ow), dtype=np.uint8)
        for c in wr["cands"]:
            m = rasterize_curve_mask_in_window(c["parts"], y0=y0, win_h=float(WINDOW), img_w=float(w), out_hw=out_hw)
            np.add(acc, m, out=acc, casting="unsafe")
            np.minimum(acc, 250, out=acc)
        unions[(wid, k)] = acc
    return unions


class _CandidateDataset:
    def __init__(
        self,
        samples: list[tuple[str, int, int, float]],
        rec_map: dict[tuple[str, int], dict[str, Any]],
        thumbs: dict[tuple[str, int], np.ndarray],
        unions: dict[tuple[str, int], np.ndarray],
        wh_map: dict[str, tuple[int, int]],
        *,
        augment: bool = False,
        seed: int = SEED,
    ):
        self.samples = samples
        self.rec_map = rec_map
        self.thumbs = thumbs
        self.unions = unions
        self.wh_map = wh_map
        self.augment = bool(augment)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        wid, k, c_idx, y_f1 = self.samples[idx]
        wr = self.rec_map[(wid, k)]
        cand = wr["cands"][c_idx]
        w, _h = self.wh_map[wid]
        rgb = self.thumbs[(wid, k)]
        y0 = float(k * int(WINDOW))

        m_cand = rasterize_curve_mask_in_window(cand["parts"], y0=y0, win_h=float(WINDOW), img_w=float(w), out_hw=VERIFIER_SIZE)
        u_all = self.unions[(wid, k)]
        other_cnt = np.clip(u_all.astype(np.int16) - m_cand.astype(np.int16), 0, 2)
        m_other = (other_cnt.astype(np.float32) * 0.5)

        if self.augment:
            rng = np.random.default_rng((self.seed * 1000003 + idx * 9176 + os.getpid()) & 0x7FFFFFFF)
            rgb = apply_synthetic_1bit_palette_aug(rgb, rng, p_aug=0.25)
            if rng.random() < 0.35:
                perm = rng.permutation(3)
                rgb = rgb[:, :, perm].copy()
            do_h = rng.random() < 0.5
            do_v = rng.random() < 0.5
            if do_h:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                m_cand = np.ascontiguousarray(m_cand[:, ::-1])
                m_other = np.ascontiguousarray(m_other[:, ::-1])
            if do_v:
                rgb = np.ascontiguousarray(rgb[::-1, :, :])
                m_cand = np.ascontiguousarray(m_cand[::-1, :])
                m_other = np.ascontiguousarray(m_other[::-1, :])

        x5 = np.empty((5, VERIFIER_SIZE[0], VERIFIER_SIZE[1]), dtype=np.float32)
        x5[:3] = rgb.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        x5[3] = m_cand.astype(np.float32)
        x5[4] = m_other
        return x5, np.float32(y_f1)


def _attach_cnn_features_to_records(records: Sequence[dict[str, Any]]) -> None:
    """Append the 4 CNN verifier features onto each candidate's `fusion_features` vector."""
    for wr in records:
        cands = wr.get("cands", [])
        if not cands:
            continue
        f1s = np.asarray([float(c.get("cnn_f1", 0.0)) for c in cands], dtype=np.float32)
        pms = np.asarray([float(c.get("cnn_p_match", 0.0)) for c in cands], dtype=np.float32)
        top_f1 = max(0.05, float(f1s.max()))
        raw_top = float(f1s.max())
        for i, c in enumerate(cands):
            base_ff = np.asarray(c["fusion_features"], dtype=np.float32).reshape(-1)[: len(C1_FUSION_FEATURE_NAMES)]
            ext = np.asarray(
                [
                    float(f1s[i]),
                    float(pms[i]),
                    float(f1s[i] / top_f1),
                    float(raw_top - f1s[i]),
                ],
                dtype=np.float32,
            )
            c["fusion_features"] = np.concatenate([base_ff, ext]).astype(np.float32)


def main() -> None:
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    import torch
    from torch.utils.data import DataLoader

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.65, 0)
        torch.backends.cudnn.benchmark = True

    ap = argparse.ArgumentParser(description="TEST B: Visual CNN Verifier OOF -> [b12-dev280-nested]")
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--v1-cache-dir", default="/mnt/e/rogii_cache/df_fusion_v1")
    ap.add_argument("--v2-dir", default="/mnt/e/rogii_cache/df_fusion_v2")
    ap.add_argument("--out-dir", default="/mnt/e/rogii_cache/test_b_cnn_verifier")
    ap.add_argument("--backbone", default=VERIFIER_BACKBONE_DEFAULT)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-train-min", type=float, default=85.0)
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v1_dir = Path(args.v1_cache_dir)
    v2_dir = Path(args.v2_dir)
    free_gb = check_disk_guard(args.min_free_gb)
    print(f"=== TEST B (Visual CNN Verifier) | backbone={args.backbone} | free={free_gb} ===", flush=True)

    metric_mod = _load_fast_metric(args.data_root)
    b11_csv = find("train_curves_b11.csv", args.data_root)
    b11_img = find("train_images_b11", args.data_root)
    b12_csv = find("train_curves_b12.csv", args.data_root)
    b12_img = find("train_images_b12", args.data_root)

    df11_all = pd.read_csv(b11_csv, dtype={"id": str})
    df11_all["Usage"] = "Public"
    excluded_b11 = _load_excluded_b11_wells(DEFAULT_B11_EXCLUDE)
    b11_wids = sorted(p.stem for p in (v1_dir / "b11_cache").glob("*.pkl"))
    assert len(b11_wids) == 160 and set(b11_wids).isdisjoint(excluded_b11)
    b11_df = df11_all[df11_all["id"].isin(set(b11_wids))].copy().reset_index(drop=True)

    df12_all = pd.read_csv(b12_csv, dtype={"id": str})
    df12_all["Usage"] = "Public"
    seen80, fresh200, dev280, holdout135 = p4b.split_b12_cohorts(df12_all, seed=SEED)
    assert len(holdout135) == 135
    dev_wids = [str(w) for w in dev280["id"]]
    assert set(dev_wids).isdisjoint(set(holdout135["id"].astype(str))), "holdout135 leak!"

    # Load C1 anchor report for exact comparison (compare against both tags_full A3 and best C1 dev280 stage!)
    c1_rep = json.loads((v2_dir / "c1_fusion_report.json").read_text(encoding="utf-8"))
    mr_accepted = bool(c1_rep.get("mode_routed_gate", {}).get("accepted", False))
    anchor_stage = "C1_A4_DF1_DF2_C4b_ModeRouted" if (mr_accepted and "C1_A4_DF1_DF2_C4b_ModeRouted" in c1_rep["stages"]) else "C1_A3_DF1_DF2_C4b_wise50"
    best_c1_stage = max(c1_rep["stages"].items(), key=lambda kv: float(kv[1]["dev280_pq"]))[0]
    c1_anchor_pq = float(c1_rep["stages"][anchor_stage]["dev280_pq"])
    c1_best_pq = float(c1_rep["stages"][best_c1_stage]["dev280_pq"])
    c1_anchor_per_well = {str(k): float(v) for k, v in c1_rep["stages"][anchor_stage]["per_well_pq"].items()}
    c1_best_per_well = {str(k): float(v) for k, v in c1_rep["stages"][best_c1_stage]["per_well_pq"].items()}
    print(
        f"C1 anchor (same pool): {anchor_stage} dev280_PQ={c1_anchor_pq:.4f} | "
        f"Best C1 overall: {best_c1_stage} dev280_PQ={c1_best_pq:.4f} (mode_routed={mr_accepted})",
        flush=True,
    )

    # Step 1: Load cached per-well b11 union records from C1 (OOM-proof, zero rebuild!)
    print("\n=== Step 1: Loading cached b11 C1 candidate records ===", flush=True)
    tags_full = frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG, DF2_MAIN_TAG, DF2_ALT_TAG, DF2_TWIN_TAG, "c4b_c10", "c4b_ens"})
    b11_rec_dir = v2_dir / "b11_union_recs"
    b11_recs = _load_sliced_b11_records(b11_rec_dir, b11_wids, tags_full, mode_routed_c4b=mr_accepted)
    gc.collect()

    rec_map = {(str(wr["well_id"]), int(wr["k"])): wr for wr in b11_recs}
    samples: list[tuple[str, int, int, float]] = []
    groups: list[str] = []
    for wr in b11_recs:
        wid = str(wr["well_id"])
        k = int(wr["k"])
        for ci, c in enumerate(wr["cands"]):
            samples.append((wid, k, ci, float(c["y_r1"])))
            groups.append(wid)
    print(f"Total b11 candidates for 5-fold CNN Verifier: {len(samples)} across {len(b11_recs)} windows.", flush=True)

    # Preload compact RGB thumbnails & window union masks for b11
    thumbs, wh_map = _preload_window_rgb_thumbs(b11_img, b11_recs, out_hw=VERIFIER_SIZE)
    unions = _precompute_window_union_masks(b11_recs, wh_map, out_hw=VERIFIER_SIZE)

    # Step 2: 5-fold well-grouped OOF training of CandidateCNNVerifier on b11
    print(f"\n=== Step 2: 5-fold GroupKFold OOF Training ({args.backbone}, bs={args.batch_size}, ep={args.epochs}) ===", flush=True)
    device = args.device
    oof_f1 = np.zeros(len(samples), dtype=np.float32)
    oof_pm = np.zeros(len(samples), dtype=np.float32)
    y_all = np.asarray([s[3] for s in samples], dtype=np.float32)
    g_arr = np.asarray(groups)
    gkf = GroupKFold(n_splits=args.n_folds)

    t_tr = time.time()
    deadline = t_tr + float(args.max_train_min) * 60.0
    fold_ckpts: list[Path] = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(np.zeros(len(samples)), y_all, g_arr)):
        tf0 = time.time()
        ckpt_f = out_dir / f"cnn_verifier_fold{fold}.pt"
        fold_ckpts.append(ckpt_f)

        tr_samples = [samples[int(i)] for i in tr_idx]
        va_samples = [samples[int(i)] for i in va_idx]
        ds_tr = _CandidateDataset(tr_samples, rec_map, thumbs, unions, wh_map, augment=True, seed=SEED + fold * 31)
        ds_va = _CandidateDataset(va_samples, rec_map, thumbs, unions, wh_map, augment=False, seed=SEED + fold * 31)
        dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=False)
        dl_va = DataLoader(ds_va, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        torch.manual_seed(SEED + fold)
        torch.cuda.manual_seed_all(SEED + fold)
        net = CandidateCNNVerifier(backbone=args.backbone, pretrained=True).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2)
        tot_steps = max(1, len(dl_tr) * args.epochs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_steps, eta_min=args.lr * 0.05)

        # Distribute remaining wall-clock budget evenly across remaining folds
        rem_folds = max(1, args.n_folds - fold)
        fold_deadline = time.time() + max(180.0, (deadline - time.time()) / float(rem_folds))

        for ep in range(args.epochs):
            net.train()
            maes, accs = [], []
            for xb, yb in dl_tr:
                if time.time() >= fold_deadline:
                    break
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    f1_l, m_l = net(xb)
                    loss, met = verifier_loss(f1_l, m_l, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
                maes.append(met["mae_f1"])
                accs.append(met["acc_m"])
            print(
                f"  [fold {fold+1}/{args.n_folds} ep={ep+1}/{args.epochs}] "
                f"tr_mae={np.mean(maes):.4f} tr_acc={np.mean(accs):.4f} ({time.time()-tf0:.1f}s)",
                flush=True,
            )

        # Predict strictly OOF on validation fold
        net.eval()
        p_f1_list, p_m_list = [], []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for xb, _yb in dl_va:
                xb = xb.to(device, non_blocking=True)
                f1_l, m_l = net(xb)
                p_f1_list.append(torch.sigmoid(f1_l.float()).cpu().numpy())
                p_m_list.append(torch.sigmoid(m_l.float()).cpu().numpy())
        pf1 = np.concatenate(p_f1_list)
        ppm = np.concatenate(p_m_list)
        oof_f1[va_idx] = pf1
        oof_pm[va_idx] = ppm
        va_mae = float(np.mean(np.abs(pf1 - y_all[va_idx])))
        va_auc = float(roc_auc_score((y_all[va_idx] >= 0.50).astype(np.int32), ppm))
        print(f"  ==> [fold {fold+1} OOF] MAE(f1)={va_mae:.4f} | ROC-AUC(match)={va_auc:.4f} ({time.time()-tf0:.1f}s)", flush=True)

        atomic_torch_save({"backbone": args.backbone, "fold": fold, "model": net.state_dict()}, ckpt_f)
        del net, opt, sched, dl_tr, dl_va, ds_tr, ds_va
        torch.cuda.empty_cache()
        gc.collect()

    tot_oof_mae = float(np.mean(np.abs(oof_f1 - y_all)))
    tot_oof_auc = float(roc_auc_score((y_all >= 0.50).astype(np.int32), oof_pm))
    print(f"\n=== 5-Fold b11 OOF Visual CNN Verifier: MAE(f1)={tot_oof_mae:.4f} | ROC-AUC={tot_oof_auc:.4f} ({(time.time()-t_tr)/60:.1f}m) ===", flush=True)

    # Free b11 thumbnails/unions before ranker & dev280
    del thumbs, unions
    gc.collect()

    # Attach OOF CNN predictions to b11_recs & retrain C1WindowRanker2Round cleanly on b11 OOF
    for (wid, k, ci, _y), f1v, pmv in zip(samples, oof_f1.tolist(), oof_pm.tolist()):
        c = rec_map[(wid, k)]["cands"][ci]
        c["cnn_f1"] = float(f1v)
        c["cnn_p_match"] = float(pmv)
    _attach_cnn_features_to_records(b11_recs)

    print("\n=== Step 3: Training C1 + Visual CNN Verifier Ranker strictly on b11 OOF ===", flush=True)
    ranker = C1WindowRanker2Round(
        seed=SEED,
        use_fusion_in_r1=True,
        use_dup_clusters=True,
        use_hgb_ensemble=True,
        w_lgb=0.60,
        extra_feature_names=C1_PLUS_CNN_FEATURE_NAMES,
    )
    ranker.fit_oof(b11_recs, n_splits=5)
    ranker.set_single_thread_inference()

    scored = []
    for ci, cfg in enumerate(C1_SEL_GRID):
        by_well: dict[str, list[float]] = {w: [] for w in b11_wids}
        for wr in b11_recs:
            cands = wr.get("_ord_cands", [])
            if not cands:
                continue
            r1 = [float(c.get("oof_r1", 1.0)) for c in cands]
            r2 = [float(c.get("oof_r2", 0.0)) for c in cands]
            est_ngt = float(wr.get("_oof_ngt", 1.0)) if cfg["use_ngt"] else None
            idxs = select_expected_pq_indices(
                cands, r1, r2, est_ngt=est_ngt,
                tau_first=float(cfg["tau_first"]), tau_win=float(cfg["tau_win"]),
                alpha_pq=float(cfg["alpha_pq"]), sort_by_r2=bool(cfg["sort_by_r2"]),
                dup_nms_thr=float(cfg["dup_nms_thr"]),
            )
            if idxs:
                F = np.vstack([cands[i]["f_vec"] for i in idxs])
                wpq = _greedy_best_match_score(F) / (0.5 * (float(wr["n_gt"]) + float(len(idxs))))
            else:
                wpq = 0.0
            by_well.setdefault(str(wr["well_id"]), []).append(wpq)
        scored.append((float(np.mean([float(np.mean(v)) if v else 0.0 for v in by_well.values()])), ci, cfg))
    scored.sort(key=lambda t: (-t[0], t[1]))

    cand_cfgs: list[dict[str, Any]] = []
    for _prox, _ci, cfg in scored[:3]:
        cand_cfgs.append(dict(cfg))
        c_nms = dict(cfg)
        c_nms["dup_nms_thr"] = 0.85
        cand_cfgs.append(c_nms)

    best_cfg = cand_cfgs[0]
    best_b11_pq = -1.0
    for cfg in cand_cfgs:
        pred_map = _pack_c1_oof_predictions(b11_recs, cfg, b11_wids)
        sub_w = pd.DataFrame({"id": b11_wids, "curves": [pred_map[w] for w in b11_wids]})
        det_w = metric_mod.score_per_well(b11_df, sub_w, "id", details=True, n_jobs=min(8, os.cpu_count() or 1))
        pq_w = float(np.mean([v[0] for v in det_w.values() if v is not None]))
        print(f"    [C1+CNN] cfg={cfg} | b11_OOF={pq_w:.4f}", flush=True)
        if pq_w > best_b11_pq:
            best_b11_pq = pq_w
            best_cfg = dict(cfg)
    print(f"  ==> SELECTED C1+CNN b11_OOF_PQ={best_b11_pq:.4f} (vs {anchor_stage} b11_OOF={c1_rep['stages'][anchor_stage]['b11_oof_pq']:.4f})", flush=True)

    del b11_recs, rec_map, samples
    gc.collect()

    _atomic_pickle_dump(
        out_dir / "c1_plus_cnn_ranker.pkl",
        {"ranker": ranker, "cfg": best_cfg, "b11_oof_pq": best_b11_pq, "anchor_stage": anchor_stage, "mode_routed_c4b": mr_accepted},
    )

    # Step 4: Streaming 5-fold CNN Verifier inference + C1+CNN prediction on dev280 (280 wells, <1 GB RAM!)
    print("\n=== Step 4: Streaming 5-Fold CNN Verifier + Ranker Eval on [b12-dev280-nested] (280 wells) ===", flush=True)
    fold_models = []
    for ck_p in fold_ckpts:
        m = CandidateCNNVerifier(backbone=args.backbone, pretrained=False).to(device).eval()
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model"], strict=True)
        fold_models.append(m)

    pred_dev: dict[str, str] = {}
    mode_by_wid: dict[str, str] = {}
    oh, ow = VERIFIER_SIZE
    t_inf = time.time()

    for idx_w, wid in enumerate(dev_wids, 1):
        rec1 = _load_zpkl(v1_dir / "dev280_cache" / f"{wid}.pkl")
        rec2 = _load_zpkl(v2_dir / "dev280_dfv2_cache" / f"{wid}.pkl")
        mode = str(rec1.get("mode", "RGB"))
        mode_by_wid[wid] = mode

        extra_frz: list[dict[str, Any]] = []
        frz_p = v2_dir / "dev280_rgb_frozen_c4b" / f"{wid}.pkl"
        if mr_accepted and mode == "RGB" and frz_p.is_file():
            recf = _load_zpkl(frz_p)
            for tr in recf.get("c10_tracks", []):
                tc = dict(tr); tc["source_tag"] = "c4b_c10_frz"; extra_frz.append(tc)
            for tr in recf.get("ens_tracks", []):
                tc = dict(tr); tc["source_tag"] = "c4b_ens_frz"; extra_frz.append(tc)
            del recf

        all_trs = union_tracks(rec1["df_tracks"], rec2["df_v2_tracks"], rec1["c10_tracks"], rec1["ens_tracks"], extra_frz)
        img_w = int(rec1["img_w"])
        img_h = int(rec1["img_h"])
        win_cands = extract_window_candidates(list(all_trs), img_w=img_w, min_win_arc=50.0)
        wr_full = []
        for k, cands in sorted(win_cands.items()):
            if not cands:
                continue
            for c in cands:
                c.pop("tree", None)
                t_idx = c.get("track_idx")
                if t_idx is not None and 0 <= int(t_idx) < len(all_trs):
                    dm = all_trs[int(t_idx)].get("df_meta")
                    if dm is not None:
                        c["df_meta"] = dm
            wr_full.append({"well_id": wid, "k": int(k), "n_gt": 0, "mode": mode, "cands": cands})

        recs_w = _slice_stage_records(wr_full, tags_full, mode_routed_c4b=mr_accepted)

        # Build 5-ch tensors for all candidates in this well & run 5-fold CNN Verifier ensemble
        img_p = os.path.join(b12_img, f"{wid}.tif")
        x5_list = []
        cand_refs = []
        for wr in recs_w:
            k = int(wr["k"])
            y0 = max(0, k * int(WINDOW))
            y1 = min(img_h, (k + 1) * int(WINDOW))
            if y1 > y0:
                crop = _read_rgb_crop(img_p, y0, y1, img_w)
                if crop.shape[0] < int(WINDOW):
                    pad = np.full((int(WINDOW), img_w, 3), 255, dtype=np.uint8)
                    pad[: crop.shape[0]] = crop
                    crop = pad
                thumb = cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_AREA)
            else:
                thumb = np.full((oh, ow, 3), 255, dtype=np.uint8)
            rgb_f = thumb.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
            y0_f = float(k * int(WINDOW))
            cmasks = [
                rasterize_curve_mask_in_window(c["parts"], y0=y0_f, win_h=float(WINDOW), img_w=float(img_w), out_hw=VERIFIER_SIZE)
                for c in wr["cands"]
            ]
            u_acc = np.sum(cmasks, axis=0, dtype=np.int16) if cmasks else np.zeros((oh, ow), dtype=np.int16)
            for c, mc in zip(wr["cands"], cmasks):
                x5 = np.empty((5, oh, ow), dtype=np.float32)
                x5[:3] = rgb_f
                x5[3] = mc.astype(np.float32)
                x5[4] = np.clip(u_acc - mc.astype(np.int16), 0, 2).astype(np.float32) * 0.5
                x5_list.append(x5)
                cand_refs.append(c)

        if x5_list:
            bs = 128
            f1_preds = np.zeros(len(x5_list), dtype=np.float32)
            pm_preds = np.zeros(len(x5_list), dtype=np.float32)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for s0 in range(0, len(x5_list), bs):
                    xb = torch.from_numpy(np.stack(x5_list[s0 : s0 + bs], axis=0)).to(device, non_blocking=True)
                    pf1_acc = torch.zeros(len(xb), device=device, dtype=torch.float32)
                    ppm_acc = torch.zeros(len(xb), device=device, dtype=torch.float32)
                    for fm in fold_models:
                        fl, ml = fm(xb)
                        pf1_acc += torch.sigmoid(fl.float())
                        ppm_acc += torch.sigmoid(ml.float())
                    f1_preds[s0 : s0 + len(xb)] = (pf1_acc / float(len(fold_models))).cpu().numpy()
                    pm_preds[s0 : s0 + len(xb)] = (ppm_acc / float(len(fold_models))).cpu().numpy()
            for c, fv, pv in zip(cand_refs, f1_preds.tolist(), pm_preds.tolist()):
                c["cnn_f1"] = float(fv)
                c["cnn_p_match"] = float(pv)
            _attach_cnn_features_to_records(recs_w)

        pred_dev[wid] = _predict_pack_c1_well(ranker, recs_w, best_cfg)
        del rec1, rec2, all_trs, extra_frz, win_cands, wr_full, recs_w, x5_list, cand_refs
        if idx_w % 40 == 0 or idx_w == len(dev_wids):
            print(f"  dev280 CNN+ranker: {idx_w}/{len(dev_wids)} ({time.time()-t_inf:.1f}s)", flush=True)

    # Step 5: Official Rust metric evaluation & GO GATE B vs C1 anchor!
    sub = pd.DataFrame({"id": dev_wids, "curves": [pred_dev[w] for w in dev_wids]})
    det = metric_mod.score_per_well(dev280, sub, "id", details=True, n_jobs=min(8, os.cpu_count() or 1))
    pw = {str(k): float(v[0]) for k, v in det.items() if v is not None}
    vals = np.asarray([pw[w] for w in dev_wids if w in pw], dtype=np.float64)
    mean_pq = float(vals.mean())
    se = float(vals.std(ddof=1) / math.sqrt(len(vals)))
    seen80_set = set(seen80["id"].astype(str))
    fresh200_set = set(fresh200["id"].astype(str))

    crowd = _window_crowding_breakdown(dev280, pred_dev)
    by_mode = {}
    for m in sorted(set(mode_by_wid.values())):
        mw = [pw[w] for w in dev_wids if mode_by_wid.get(w) == m and w in pw]
        by_mode[m] = {"n": len(mw), "pq": round(float(np.mean(mw)), 4) if mw else None}

    boot_vs_c1 = paired_bootstrap(c1_anchor_per_well, pw, dev_wids, seed=SEED)
    boot_vs_best_c1 = paired_bootstrap(c1_best_per_well, pw, dev_wids, seed=SEED)
    tshift = _test_shift_weighted_pq(pw, mode_by_wid, c1_best_per_well, seed=SEED)
    delta_dev = mean_pq - c1_anchor_pq
    delta_vs_best = mean_pq - c1_best_pq

    rep = {
        "backbone": args.backbone,
        "license": "apache-2.0 (in1k-only)",
        "anchor_stage": anchor_stage,
        "c1_anchor_dev280_pq": round(c1_anchor_pq, 4),
        "best_c1_stage": best_c1_stage,
        "best_c1_dev280_pq": round(c1_best_pq, 4),
        "b11_oof_cnn_mae_f1": round(tot_oof_mae, 4),
        "b11_oof_cnn_roc_auc": round(tot_oof_auc, 4),
        "b11_oof_ranker_pq": round(best_b11_pq, 4),
        "dev280_pq": round(mean_pq, 4),
        "dev280_se": round(se, 4),
        "seen80_pq": round(float(np.mean([pw[w] for w in dev_wids if w in seen80_set and w in pw])), 4),
        "fresh200_pq": round(float(np.mean([pw[w] for w in dev_wids if w in fresh200_set and w in pw])), 4),
        "delta_vs_c1": round(delta_dev, 4),
        "delta_vs_best_c1": round(delta_vs_best, 4),
        "vs_c1_bootstrap": boot_vs_c1,
        "vs_best_c1_bootstrap": boot_vs_best_c1,
        "by_mode": by_mode,
        "by_crowding": crowd,
        "c1_anchor_by_crowding": c1_rep["stages"][anchor_stage]["by_crowding"],
        "best_c1_by_crowding": c1_rep["stages"][best_c1_stage]["by_crowding"],
        "test_shift_376_nonrgb": tshift,
        "go_gate_b_target": 0.008,
        "go_gate_b_passed": bool(delta_vs_best >= 0.008),
        "cfg": best_cfg,
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "per_well_pq": {k: round(v, 5) for k, v in pw.items()},
    }
    rep_p = out_dir / "test_b_report.json"
    _atomic_write_text(rep_p, json.dumps(rep, indent=2) + "\n")
    print(f"\n================ TEST B COMPLETE -> {rep_p} ================", flush=True)
    print(
        f"  C1 Anchor={c1_anchor_pq:.4f} -> C1+CNN={mean_pq:.4f} (delta={delta_dev:+.4f}, "
        f"CI95=[{boot_vs_c1['ci'][0]:+.4f},{boot_vs_c1['ci'][1]:+.4f}], P={boot_vs_c1['p']:.4f}) "
        f"| gt3_5={crowd['gt_3_5']['pq']:.4f} (C1={c1_rep['stages'][anchor_stage]['by_crowding']['gt_3_5']['pq']:.4f}) "
        f"| gt6p={crowd['gt_6p']['pq']:.4f} | testShift50={tshift['test_shift_50_50_P_1']['pq']:.4f} "
        f"| GO_GATE_B={'PASS' if rep['go_gate_b_passed'] else 'FAIL'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
