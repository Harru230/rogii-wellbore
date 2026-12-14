"""Phase 5 4-stream fusion ranker (`QueryInstanceTracks + MCF_k2 + C4b_c10 + C4b_ens`).

Training protocol (`HANDOFF.md`):
* fit on `b11` with 5-fold GroupKFold OOF (wells never split across folds),
* nested threshold selection: for every b11 fold the acceptance thresholds are
  chosen on the other four folds and applied to the held-out fold,
* evaluate on `b12-dev280` only (seen80 + fresh200; `holdout135` is never read),
* paired bootstrap of `fusion - baseline` over the 280 wells, gate `P > 0.95`.

`--mock` runs the identical training / nested / bootstrap path on synthetic
candidate records, so the code path is testable without a GPU or the dataset.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase4_linker_ranker import (  # noqa: E402
    R2_FEATURE_NAMES,
    WindowRanker2Round,
    _greedy_best_match_score,
    build_window_training_data_for_well,
)
from src.phase5_streams import (  # noqa: E402
    FUSION_FEATURE_NAMES,
    QUERY_SOURCE_TAG,
    add_fusion_features,
    build_infer_window_records,
    build_query_tracks,
    union_tracks,
)

SEED = 2026
GRID = [(tf, tw, apq) for tf in (0.16, 0.24) for tw in (0.28, 0.35, 0.42) for apq in (0.0, 0.35)]


# --- Threshold selection & packing ------------------------------------------


def select_indices(r1: Sequence[float], r2: Sequence[float], cfg: tuple[float, float, float]) -> list[int]:
    from scripts.kaggle_phase4b_b11_dev280 import _select_two_thresh_indices

    return _select_two_thresh_indices(list(r1), list(r2), tau_first=cfg[0], tau_win=cfg[1], alpha_pq=cfg[2])


def proxy_pq(records: Sequence[dict[str, Any]], cfg: tuple[float, float, float]) -> float:
    """GT-free proxy: per-well greedy match divided by the mean of GT/pred counts."""
    by_well: dict[str, list[float]] = {}
    for wr in records:
        cands = wr.get("_ord_cands", [])
        if not cands:
            continue
        r1 = [float(c.get("oof_r1", 1.0)) for c in cands]
        r2 = [float(c.get("oof_r2", 0.0)) for c in cands]
        idxs = select_indices(r1, r2, cfg)
        if idxs:
            F = np.vstack([cands[i]["f_vec"] for i in idxs])
            wpq = _greedy_best_match_score(F) / (0.5 * (float(wr["n_gt"]) + float(len(idxs))))
        else:
            wpq = 0.0
        by_well.setdefault(str(wr["well_id"]), []).append(wpq)
    return float(np.mean([float(np.mean(v)) for v in by_well.values()])) if by_well else 0.0


def pick_thresholds(records: Sequence[dict[str, Any]]) -> tuple[float, float, float]:
    scored = [(proxy_pq(records, cfg), cfg) for cfg in GRID]
    scored.sort(key=lambda t: (-t[0], t[1]))
    return tuple(float(v) for v in scored[0][1])


def predict_pack_with_ranker(
    ranker: WindowRanker2Round,
    records: Sequence[dict[str, Any]],
    cfg: tuple[float, float, float],
    target_wids: Sequence[str],
) -> dict[str, str]:
    """Apply a fitted ranker to unseen window records (no `oof_r2` required)."""
    from scripts.kaggle_phase4b_b11_dev280 import _format_curves_json, pack_window_pieces_to_slots

    from src.phase4_linker_ranker import _build_r2_features_for_window

    by_wid_win: dict[str, dict[int, list[list[np.ndarray]]]] = {str(w): {} for w in target_wids}
    for wr in records:
        cands = list(wr.get("cands", []))
        if not cands:
            continue
        X1 = np.vstack([c["feat_r1"] for c in cands]).astype(np.float32)
        r1 = (
            np.mean([ranker._predict_reg(m, X1) for m in ranker.r1_models], axis=0)
            if ranker.r1_models
            else np.ones(len(cands), dtype=np.float32)
        )
        order = sorted(range(len(cands)), key=lambda i: (-float(r1[i]), i))
        cands_ord = [cands[i] for i in order]
        scores_ord = np.asarray([r1[i] for i in order], dtype=np.float32)
        X2 = _build_r2_features_for_window(
            cands_ord,
            scores_ord,
            use_dup_clusters=getattr(ranker, "use_dup_clusters", False),
            extra_feature_names=getattr(ranker, "extra_feature_names", ()),
        )
        r2 = (
            np.mean([ranker._predict_reg(m, X2) for m in ranker.r2_models], axis=0)
            if ranker.r2_models
            else np.ones(len(cands_ord), dtype=np.float32)
        )
        idxs = select_indices(scores_ord.tolist(), r2.tolist(), cfg)
        if idxs:
            by_wid_win[str(wr["well_id"])].setdefault(int(wr["k"]), []).extend(
                [cands_ord[i]["parts"] for i in idxs]
            )
    out: dict[str, str] = {}
    for w in target_wids:
        pcs = by_wid_win.get(str(w), {})
        if not pcs:
            out[str(w)] = "[]"
        else:
            curves, _n = pack_window_pieces_to_slots(pcs, round_decimals=0)
            out[str(w)] = _format_curves_json(curves)
    return out


def pack_records(records: Sequence[dict[str, Any]], cfg: tuple[float, float, float], target_wids: Sequence[str]) -> dict[str, str]:
    from scripts.kaggle_phase4b_b11_dev280 import _pack_oof_rank2_predictions

    return _pack_oof_rank2_predictions(
        list(records), tau_first=cfg[0], tau_win=cfg[1], alpha_pq=cfg[2], target_wids=list(target_wids)
    )


def _attach_oof(records: Sequence[dict[str, Any]], oof_r2: np.ndarray) -> None:
    off = 0
    for wr in records:
        for cand in wr.get("_ord_cands", []):
            cand["oof_r2"] = float(oof_r2[off])
            off += 1


def _attach_r1(records: Sequence[dict[str, Any]], oof_r1: np.ndarray) -> None:
    off = 0
    for wr in records:
        for cand in wr["cands"]:
            cand["oof_r1"] = float(oof_r1[off])
            off += 1


# --- Nested threshold evaluation --------------------------------------------


def nested_eval(
    records: Sequence[dict[str, Any]],
    *,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Leave-one-fold-out threshold selection on OOF scores (never sees outsourced GT)."""
    wids = sorted({str(wr["well_id"]) for wr in records})
    if len(wids) < n_splits:
        cfg = pick_thresholds(records)
        return {"cfg": list(cfg), "proxy": proxy_pq(records, cfg), "folds": []}
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(wids))
    folds = [set(wids[i] for i in perm[k::n_splits]) for k in range(n_splits)]
    fold_rows: list[dict[str, Any]] = []
    for k, held in enumerate(folds):
        train = [wr for wr in records if str(wr["well_id"]) not in held]
        test = [wr for wr in records if str(wr["well_id"]) in held]
        cfg = pick_thresholds(train)
        fold_rows.append({"fold": k, "held_wells": len(held), "cfg": list(cfg), "proxy": proxy_pq(test, cfg)})
    cfg = pick_thresholds(records)
    return {"cfg": list(cfg), "proxy": proxy_pq(records, cfg), "folds": fold_rows}


# --- Generic train/eval -----------------------------------------------------


def fit_ranker(
    records: Sequence[dict[str, Any]],
    *,
    use_dup_clusters: bool = True,
    extra_feature_names: tuple[str, ...] = (),
    n_splits: int = 5,
) -> tuple[WindowRanker2Round, dict[str, Any]]:
    ranker = WindowRanker2Round(
        seed=SEED,
        accept_train_delta=0.38,
        use_dup_clusters=bool(use_dup_clusters),
        extra_feature_names=tuple(extra_feature_names),
    )
    oof_r2 = ranker.fit_oof(list(records), n_splits=n_splits)
    ranker.set_single_thread_inference()
    _attach_oof(records, oof_r2)
    return ranker, nested_eval(records, n_splits=n_splits)


def _score_map(pred_map: dict[str, str], gt_df: pd.DataFrame, metric_mod: Any | None) -> dict[str, float]:
    if metric_mod is None:
        return {}
    sub = pd.DataFrame({"id": list(pred_map), "curves": [pred_map[w] for w in pred_map]})
    det = metric_mod.score_per_well(gt_df, sub, "id", details=True, n_jobs=min(4, os.cpu_count() or 1))
    return {str(w): float(v[0]) for w, v in det.items() if v is not None}


def paired_bootstrap(ref: dict[str, float], cand: dict[str, float], wids: Sequence[str], seed: int = SEED) -> dict[str, Any]:
    keys = [w for w in wids if w in ref and w in cand]
    if not keys:
        return {"n": 0, "ref": 0.0, "cand": 0.0, "delta": 0.0, "se": 0.0, "ci": [0.0, 0.0], "p": 0.0}
    r = np.asarray([ref[w] for w in keys], dtype=np.float64)
    c = np.asarray([cand[w] for w in keys], dtype=np.float64)
    d = c - r
    rng = np.random.default_rng(seed)
    bd = d[rng.integers(0, len(keys), size=(10_000, len(keys)))].mean(axis=1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return {
        "n": len(keys),
        "ref": float(r.mean()),
        "cand": float(c.mean()),
        "delta": float(d.mean()),
        "se": float(bd.std(ddof=1)) if len(keys) > 1 else 0.0,
        "ci": [float(lo), float(hi)],
        "p": float((bd > 0).mean()),
    }


def evaluate_on(
    ranker: WindowRanker2Round,
    records: Sequence[dict[str, Any]],
    cfg: tuple[float, float, float],
    wids: Sequence[str],
    gt_df: pd.DataFrame | None,
    metric_mod: Any | None,
) -> dict[str, Any]:
    pred_map = predict_pack_with_ranker(ranker, records, cfg, wids)
    per_well = _score_map(pred_map, gt_df, metric_mod) if gt_df is not None and metric_mod is not None else {}
    if not per_well:
        # GT-free proxy fallback for `--mock`: greedy match against the window's
        # own GT feature vectors, the same quantity the nested tuner maximises.
        import json as _json

        from scipy.spatial import cKDTree

        from src.phase5_streams import curve_list_to_parts

        for w in wids:
            vals = []
            for wr in records:
                if str(wr["well_id"]) != str(w):
                    continue
                pcs = curve_list_to_parts(_json.loads(pred_map[str(w)]) if pred_map.get(str(w)) else [])
                if not pcs:
                    vals.append(0.0)
                    continue
                # Mock GT proxy: candidates that are near-perfect matches (the
                # injected query track has f_vec max 0.95).
                gt_pts = [
                    np.asarray(c["pts_sampled"])
                    for c in wr.get("cands", [])
                    if np.max(np.asarray(c.get("f_vec", [0.0]))) >= 0.90
                ]
                if not gt_pts:
                    vals.append(0.0)
                    continue
                F = np.zeros((len(pcs), len(gt_pts)), dtype=np.float64)
                for i, pc in enumerate(pcs):
                    pts = np.concatenate(pc, axis=0)
                    for gi, g in enumerate(gt_pts):
                        d, _ = cKDTree(g).query(pts, distance_upper_bound=4.0)
                        F[i, gi] = float(np.isfinite(d).mean())
                vals.append(_greedy_best_match_score(F) / (0.5 * (float(wr["n_gt"]) + float(len(pcs)))))
            per_well[str(w)] = float(np.mean(vals)) if vals else 0.0
    return {
        "cfg": list(cfg),
        "pq": float(np.mean(list(per_well.values()))) if per_well else 0.0,
        "per_well": per_well,
        "pred_map": pred_map,
    }


# --- Mock records -----------------------------------------------------------


def make_mock_records(n_wells: int = 40, seed: int = SEED) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for wi in range(n_wells):
        wid = f"mock_{wi:03d}"
        n_gt = int(rng.integers(2, 7))
        gt_y = np.linspace(40, 1500, 600)
        gt_x = np.column_stack([200 + 80 * np.sin(gt_y / 300 + wi), gt_y])
        wr_cands: list[dict[str, Any]] = []
        for gi in range(n_gt):
            src = ["query_instance", "mcf_k2", "c4b_c10", "c4b_ens"][gi % 4]
            noisy = gt_x.copy()
            noisy[:, 0] += rng.normal(0, 2.5 if src == "query_instance" else 5.0, len(noisy))
            f_vec = np.zeros(n_gt, dtype=np.float64)
            f_vec[gi] = 0.95 if src == "query_instance" else 0.55
            wr_cands.append(
                {
                    "source_tag": src,
                    "feat_r1": rng.normal(size=26).astype(np.float32),
                    "pts_sampled": noisy,
                    "f_vec": f_vec,
                    "y_r1": float(f_vec[gi]),
                    "parts": [noisy],
                    "win_arc": float(np.hypot(*np.diff(noisy, axis=0).T).sum()),
                    "mean_conf": 0.8,
                    "mean_in_zone": 1.0,
                    "mean_mult2": 0.5,
                    "query_p_obj": 0.95 if src == QUERY_SOURCE_TAG else 0.0,
                    "tree": None,
                }
            )
        wr = {"well_id": wid, "k": 0, "n_gt": n_gt, "cands": wr_cands}
        add_fusion_features([wr])
        for c in wr["cands"]:
            c.pop("tree", None)
        records.append(wr)
    return records


def run_mock(out_dir: str | Path) -> dict[str, Any]:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    b11 = make_mock_records(48, seed=SEED)
    b12 = make_mock_records(30, seed=SEED + 1)
    fusion_ranker, nested = fit_ranker(b11, use_dup_clusters=True, extra_feature_names=FUSION_FEATURE_NAMES)
    base_ranker, _ = fit_ranker(b11, use_dup_clusters=True, extra_feature_names=())
    # Mock evaluation uses the GT-free proxy (no metric module / GT in mock mode).
    cfg = tuple(nested["cfg"])
    wids = sorted({str(wr["well_id"]) for wr in b12})
    fus = evaluate_on(fusion_ranker, b12, cfg, wids, None, None)
    bas = evaluate_on(base_ranker, b12, cfg, wids, None, None)
    boot = paired_bootstrap(bas["per_well"], fus["per_well"], wids)
    rep = {
        "mode": "mock",
        "n_b11": len(b11),
        "n_b12": len(b12),
        "fusion_feature_names": list(FUSION_FEATURE_NAMES),
        "n_r2_features": len(R2_FEATURE_NAMES) + 6 + len(FUSION_FEATURE_NAMES),
        "nested": nested,
        "baseline_pq": bas["pq"],
        "fusion_pq": fus["pq"],
        "paired_bootstrap": boot,
        "gate_p_gt_0_95": bool(boot["p"] > 0.95 and boot["delta"] > 0),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_p / "phase5_fusion_mock_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)
    return rep


# --- Real pipeline ----------------------------------------------------------


def _load_metric(data_root: str):
    import importlib.util

    p = None
    for dp, _dns, fns in os.walk(data_root):
        if "metric.py" in fns:
            p = os.path.join(dp, "metric.py")
            break
    if p is None:
        raise FileNotFoundError("metric.py not found under data_root")
    spec = importlib.util.spec_from_file_location("metric", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["metric"] = mod
    spec.loader.exec_module(mod)
    return mod


def _query_curves_for_well(
    image: np.ndarray,
    maps: dict[str, np.ndarray],
    phase5_model: Any,
    device: Any,
    *,
    window_h: int = 1600,
    tta_vflip: bool = False,
) -> tuple[list[list[Any]], list[float]]:
    """Run the Phase 5 model on the already-computed v2 maps (no second v2 pass)."""
    from src.phase5_infer import infer_well
    from src.window_query_segmenter import plan_scoring_windows

    h, w = image.shape[:2]
    zone = np.asarray([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
    from src.phase5_streams import make_full_well_map_fn

    offsets = [win.y_ctx0 for win in plan_scoring_windows(h, zone, window_h=window_h)]
    _maps = make_full_well_map_fn(maps, offsets)

    curves, diag = infer_well(
        image, zone, _torch_predictor(phase5_model, device), _maps,
        window_h=window_h, tta_vflip=tta_vflip, return_diagnostics=True,
    )
    objs = list(diag.get("curve_objs", [1.0] * len(curves)))
    return curves, objs


def _torch_predictor(model: Any, device: Any):
    from scripts.infer_phase5_full_well import make_torch_predictor

    return make_torch_predictor(model, device)


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit_short() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _atomic_pickle_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


_REQUIRED_B11_CACHE_KEYS = frozenset(
    {"wid", "img_w", "curves", "zone", "q_tracks", "graph", "cand_edges", "c10_tracks", "ens_tracks"}
)


def _build_cache_meta(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "git_commit": _git_commit_short(),
        "phase5_weights_sha256": _sha256_file(args.phase5_weights),
        "v1_weights_sha256": _sha256_file(args.v1_weights),
        "v2_weights_sha256": _sha256_file(args.v2_weights),
        "window_h": int(args.window_h),
        "tta_vflip": bool(args.tta_vflip),
        "min_query_len": float(args.min_query_len),
    }


def _meta_compatible(cached_meta: dict[str, Any], expected_meta: dict[str, Any]) -> tuple[bool, str]:
    for key in (
        "phase5_weights_sha256",
        "v1_weights_sha256",
        "v2_weights_sha256",
        "window_h",
        "tta_vflip",
        "min_query_len",
    ):
        if cached_meta.get(key) != expected_meta.get(key):
            return False, f"{key}: cached={cached_meta.get(key)!r} != expected={expected_meta.get(key)!r}"
    return True, "ok"


def _load_valid_b11_cache(
    path: Path,
    wid: str,
    expected_meta: dict[str, Any],
    *,
    allow_legacy: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    if not path.is_file():
        return None, "missing"
    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
    except Exception as exc:
        return None, f"corrupt:{exc!r}"
    if not isinstance(obj, dict):
        return None, f"invalid_type:{type(obj).__name__}"
    if not _REQUIRED_B11_CACHE_KEYS.issubset(obj.keys()):
        return None, f"missing_keys:{sorted(_REQUIRED_B11_CACHE_KEYS - set(obj.keys()))}"
    if str(obj.get("wid")) != str(wid):
        return None, f"wid_mismatch:{obj.get('wid')}!={wid}"
    meta = obj.get("meta")
    if meta is None:
        if not allow_legacy:
            return None, "legacy_disallowed"
        return obj, "legacy_ok"
    if not isinstance(meta, dict):
        return None, "invalid_meta"
    ok, reason = _meta_compatible(meta, expected_meta)
    if not ok:
        return None, f"meta_mismatch:{reason}"
    return obj, "ok"


def _compare_well_determinism(cached: dict[str, Any], fresh: dict[str, Any], *, atol: float = 1e-4) -> dict[str, Any]:
    """Compare cached b11 payload against a fresh `_build_well` result."""
    diffs: list[str] = []
    if int(cached["img_w"]) != int(fresh["img_w"]):
        diffs.append(f"img_w {cached['img_w']} != {fresh['img_w']}")
    for k in ("q_tracks", "cand_edges", "c10_tracks", "ens_tracks"):
        if len(cached[k]) != len(fresh[k]):
            diffs.append(f"len({k}) {len(cached[k])} != {len(fresh[k])}")
    max_q_obj_diff = 0.0
    if len(cached["q_tracks"]) == len(fresh["q_tracks"]):
        for i, (tc, tf) in enumerate(zip(cached["q_tracks"], fresh["q_tracks"])):
            oc = float(tc.get("query_p_obj", 0.0)) if isinstance(tc, dict) else 0.0
            of = float(tf.get("query_p_obj", 0.0)) if isinstance(tf, dict) else 0.0
            max_q_obj_diff = max(max_q_obj_diff, abs(oc - of))
            if abs(oc - of) > atol:
                diffs.append(f"q_tracks[{i}].query_p_obj {oc} != {of}")
                break
    if "X_edge" in cached and "X_edge" in fresh:
        xc = np.asarray(cached["X_edge"], dtype=np.float32)
        xf = np.asarray(fresh["X_edge"], dtype=np.float32)
        if xc.shape != xf.shape:
            diffs.append(f"X_edge.shape {xc.shape} != {xf.shape}")
        elif xc.size and not np.allclose(xc, xf, atol=atol, rtol=1e-4, equal_nan=True):
            diffs.append(f"X_edge max_abs_diff={float(np.nanmax(np.abs(xc - xf))):.6g}")
    return {
        "wid": str(cached["wid"]),
        "ok": len(diffs) == 0,
        "max_q_obj_diff": max_q_obj_diff,
        "diffs": diffs,
    }


def _load_excluded_b11_wells(path_str: str) -> set[str]:
    if not path_str:
        return set()
    p = Path(path_str)
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "held_out_b11_wells" in data:
        return {str(w) for w in data["held_out_b11_wells"]}
    if isinstance(data, list):
        return {str(w) for w in data}
    raise ValueError(f"Unsupported exclude-b11-wells JSON format in {p}")


def run_real(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    import scripts.kaggle_phase4b_b11_dev280 as p4b
    from scripts.kaggle_phase4b_b11_dev280 import (
        _extract_graph_and_c4b_tracks,
        _load_and_unlink_5maps,
        label_candidate_edges_gt,
        sort_rows_lpt,
        split_b12_cohorts,
    )
    from src.window_query_segmenter import load_frozen_v2_model, load_phase5_model

    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    data_root = str(args.data_root)
    metric = _load_metric(data_root)
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    phase5 = load_phase5_model(args.phase5_weights, device=device)
    # v1/v2 probability nets come from the frozen Phase 4b builders.
    ck1 = torch.load(args.v1_weights, map_location="cpu", weights_only=False)
    ck2 = torch.load(args.v2_weights, map_location="cpu", weights_only=False)
    net1 = p4b.build_resnet34d_unet(pretrained=False)
    net1.load_state_dict(ck1["model"] if isinstance(ck1, dict) and "model" in ck1 else ck1)
    net1 = net1.to(device).eval()
    net2 = p4b.build_convnext_v2_unet(pretrained=False)
    net2.load_state_dict(ck2["model"] if isinstance(ck2, dict) and "model" in ck2 else ck2)
    net2 = net2.to(device).eval()
    del ck1, ck2
    gc.collect()

    b11_csv = p4b.find("train_curves_b11.csv", data_root)
    b11_img = p4b.find("train_images_b11", data_root)
    b12_csv = p4b.find("train_curves_b12.csv", data_root)
    b12_img = p4b.find("train_images_b12", data_root)
    df11 = pd.read_csv(b11_csv, dtype={"id": str})
    df12 = pd.read_csv(b12_csv, dtype={"id": str})
    excluded_b11 = _load_excluded_b11_wells(str(args.exclude_b11_wells_json))
    if excluded_b11:
        before_n = len(df11)
        df11 = df11[~df11["id"].isin(excluded_b11)].reset_index(drop=True)
        print(
            f"  [b11 split] excluded {before_n - len(df11)} held-out standalone eval wells "
            f"-> {len(df11)} ranker training wells",
            flush=True,
        )
    if int(args.b11_limit) > 0:
        df11 = df11.head(int(args.b11_limit)).reset_index(drop=True)
    _, fresh200, dev280, _holdout135 = split_b12_cohorts(df12, seed=SEED)
    if int(args.b12_limit) > 0:
        dev280 = dev280.head(int(args.b12_limit)).reset_index(drop=True)
    cache_meta = _build_cache_meta(args)

    def _build_well(wid: str, img_dir: str) -> dict[str, Any]:
        from PIL import Image

        img_p = os.path.join(img_dir, f"{wid}.tif")
        with Image.open(img_p) as im:
            image = np.asarray(im.convert("RGB"), dtype=np.uint8)
        maps = _load_and_unlink_5maps(
            p4b.predict_well_5maps(img_p, net1, net2, device, int(args.tile_batch), args.tmp_dir)
        )
        ext = _extract_graph_and_c4b_tracks(image, maps)
        q_curves, q_obj = _query_curves_for_well(
            image, maps, phase5, device, window_h=int(args.window_h), tta_vflip=bool(args.tta_vflip)
        )
        q_tracks = build_query_tracks(
            q_curves,
            image,
            c10_u8=maps["v2_c10"],
            ens_u8=maps["ens_mix"],
            in_zone_u8=maps["in_zone_u8"],
            mult2_u8=maps["mult2_u8"],
            obj_scores=q_obj,
            min_track_len=float(args.min_query_len),
        )
        return {
            "wid": wid,
            "image": image,
            "maps": maps,
            "ext": ext,
            "q_tracks": q_tracks,
        }

    # 1) b11 edge linker OOF. One well at a time, atomic resumable disk cache:
    #    images + 5 maps for 160 wells would need ~80 GB RAM if kept in memory.
    edge_X, edge_y, edge_g = [], [], []
    cache_dir = Path(args.b11_cache_dir) if args.b11_cache_dir else (out_p / "b11_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Optional determinism spot-check on N already-cached wells before resuming.
    det_n = int(args.verify_determinism_n)
    if det_n > 0:
        cached_candidates = []
        for r in df11.itertuples(index=False):
            wid = str(r.id)
            p = cache_dir / f"{wid}.pkl"
            if p.is_file():
                cached_candidates.append((p.stat().st_size, wid, r))
        cached_candidates.sort(key=lambda t: t[0])
        det_rows = []
        for _sz, wid, r in cached_candidates[:det_n]:
            cached_obj, status = _load_valid_b11_cache(
                cache_dir / f"{wid}.pkl", wid, cache_meta, allow_legacy=bool(args.allow_legacy_cache)
            )
            if cached_obj is None:
                raise RuntimeError(f"Determinism check: cached {wid}.pkl invalid ({status})")
            rec = _build_well(wid, b11_img)
            fresh_payload = {
                "wid": wid,
                "img_w": int(rec["image"].shape[1]),
                "q_tracks": rec["q_tracks"],
                "cand_edges": rec["ext"]["cand_edges"],
                "c10_tracks": rec["ext"]["c10_tracks"],
                "ens_tracks": rec["ext"]["ens_tracks"],
                "X_edge": rec["ext"]["X_edge"],
            }
            cmp_res = _compare_well_determinism(cached_obj, fresh_payload)
            det_rows.append(cmp_res)
            print(f"  [determinism check] {wid}: ok={cmp_res['ok']} max_q_obj_diff={cmp_res['max_q_obj_diff']:.6g} diffs={cmp_res['diffs']}", flush=True)
            del rec, fresh_payload, cached_obj
            gc.collect()
            if not cmp_res["ok"]:
                raise RuntimeError(f"Determinism check FAILED for {wid}: {cmp_res['diffs']}")
        if bool(args.verify_determinism_only):
            rep = {"mode": "verify_determinism", "checked": det_rows, "all_ok": all(r["ok"] for r in det_rows)}
            _atomic_write_text(out_p / "phase5_determinism_report.json", json.dumps(rep, indent=2) + "\n")
            return rep

    n_reused = 0
    n_backfilled = 0
    n_computed = 0
    for r in df11.itertuples(index=False):
        wid = str(r.id)
        pkl_path = cache_dir / f"{wid}.pkl"
        cached, status = _load_valid_b11_cache(
            pkl_path, wid, cache_meta, allow_legacy=bool(args.allow_legacy_cache)
        )
        if cached is not None and "X_edge" in cached:
            x_edge = np.asarray(cached["X_edge"], dtype=np.float32)
            y_edge = (
                np.asarray(cached["y_edge"], dtype=np.float32)
                if "y_edge" in cached
                else np.asarray(label_candidate_edges_gt(cached["graph"], cached["cand_edges"], r.curves), dtype=np.float32)
            )
            edge_X.append(x_edge)
            edge_y.append(y_edge)
            edge_g.append(np.full(len(y_edge), wid, dtype=object))
            n_reused += 1
            print(f"  [b11 resume:{status}] {wid} query_tracks={len(cached['q_tracks'])}", flush=True)
            del cached
            continue

        if cached is not None and "X_edge" not in cached:
            # Legacy overnight cache entry: keep exact saved q_tracks/graph/cand_edges/c10/ens
            # and backfill only X_edge (v1+v2 maps + enumerate_candidate_edges) without re-running Phase 5.
            from PIL import Image

            img_p = os.path.join(b11_img, f"{wid}.tif")
            with Image.open(img_p) as im:
                image = np.asarray(im.convert("RGB"), dtype=np.uint8)
            maps = _load_and_unlink_5maps(
                p4b.predict_well_5maps(img_p, net1, net2, device, int(args.tile_batch), args.tmp_dir)
            )
            cand_edges_check, x_edge = p4b.enumerate_candidate_edges(
                cached["graph"], image=image, prob_u8=maps["ens_mix"], valley_u8=maps["valley_u8"]
            )
            if len(cand_edges_check) != len(cached["cand_edges"]):
                raise RuntimeError(
                    f"Legacy cache backfill mismatch for {wid}: len(cand_edges) "
                    f"{len(cand_edges_check)} != {len(cached['cand_edges'])}"
                )
            y_edge = np.asarray(label_candidate_edges_gt(cached["graph"], cached["cand_edges"], r.curves), dtype=np.float32)
            cached["X_edge"] = x_edge
            cached["y_edge"] = y_edge
            cached["meta"] = dict(cache_meta)
            _atomic_pickle_dump(pkl_path, cached)
            edge_X.append(x_edge)
            edge_y.append(y_edge)
            edge_g.append(np.full(len(y_edge), wid, dtype=object))
            n_backfilled += 1
            print(f"  [b11 backfill_x_edge] {wid} query_tracks={len(cached['q_tracks'])}", flush=True)
            del image, maps, cand_edges_check, cached
            gc.collect()
            continue

        rec = _build_well(wid, b11_img)
        y_edge = np.asarray(label_candidate_edges_gt(rec["ext"]["graph"], rec["ext"]["cand_edges"], r.curves), dtype=np.float32)
        edge_X.append(rec["ext"]["X_edge"])
        edge_y.append(y_edge)
        edge_g.append(np.full(len(y_edge), wid, dtype=object))
        payload = {
            "wid": wid,
            "img_w": int(rec["image"].shape[1]),
            "curves": r.curves,
            "zone": r.zone,
            "q_tracks": rec["q_tracks"],
            "graph": rec["ext"]["graph"],
            "cand_edges": rec["ext"]["cand_edges"],
            "X_edge": rec["ext"]["X_edge"],
            "y_edge": y_edge,
            "c10_tracks": rec["ext"]["c10_tracks"],
            "ens_tracks": rec["ext"]["ens_tracks"],
            "meta": dict(cache_meta),
        }
        _atomic_pickle_dump(pkl_path, payload)
        n_computed += 1
        print(f"  [b11 extract] {wid} query_tracks={len(rec['q_tracks'])}", flush=True)
        del rec, payload
        gc.collect()
    print(f"  [b11 cache summary] reused={n_reused} backfilled_x_edge={n_backfilled} computed={n_computed}", flush=True)

    linker = p4b.EdgeLinkerGBDT(seed=SEED)
    oof_ep = linker.fit_oof(
        np.vstack(edge_X), np.concatenate(edge_y), np.concatenate(edge_g), n_splits=5
    )
    del edge_X, edge_y, edge_g
    gc.collect()
    print(f"  [edge linker] b11 OOF trained (n={len(oof_ep)})", flush=True)

    # 2) assemble b11 four-stream window records from the disk cache.
    off = 0
    b11_records: list[dict[str, Any]] = []
    for r in df11.itertuples(index=False):
        wid = str(r.id)
        with open(cache_dir / f"{wid}.pkl", "rb") as f:
            rec = pickle.load(f)
        ep = oof_ep[off : off + len(rec["cand_edges"])]
        off += len(rec["cand_edges"])
        tr_k2 = p4b.solve_dag_mcf_tracks(
            rec["graph"], rec["cand_edges"], ep,
            tau_edge=float(args.tau_edge), enable_k2=True, backend="auto",
            min_track_len=80.0, dp_tol=1.0,
        )
        tracks = union_tracks(rec["q_tracks"], tr_k2, rec["c10_tracks"], rec["ens_tracks"])
        _, _, wr = build_window_training_data_for_well(
            tracks, int(rec["img_w"]), rec["curves"], rec["zone"], wid
        )
        add_fusion_features(wr)
        for w in wr:
            for c in w.get("cands", []):
                c.pop("tree", None)
        b11_records.extend(wr)
        del rec, tracks, tr_k2
        gc.collect()
    print(f"  [b11 records] windows={len(b11_records)}", flush=True)

    fusion, nested = fit_ranker(b11_records, use_dup_clusters=True, extra_feature_names=FUSION_FEATURE_NAMES)
    base, _ = fit_ranker(b11_records, use_dup_clusters=True, extra_feature_names=())
    cfg = tuple(nested["cfg"])
    print(f"  [fusion] nested cfg={cfg} proxy={nested['proxy']:.4f}", flush=True)

    # 3) dev280 evaluation: predict per well with atomic per-well cache/resume.
    fus_pred: dict[str, str] = {}
    bas_pred: dict[str, str] = {}
    dev_cache_dir = Path(args.dev280_cache_dir) if args.dev280_cache_dir else (out_p / "dev280_cache")
    dev_cache_dir.mkdir(parents=True, exist_ok=True)
    dev_meta = dict(cache_meta, tau_edge=float(args.tau_edge), cfg=list(cfg), n_b11=len(df11))
    for r in dev280.itertuples(index=False):
        wid = str(r.id)
        dp = dev_cache_dir / f"{wid}.pkl"
        if dp.is_file():
            try:
                with open(dp, "rb") as f:
                    d_obj = pickle.load(f)
                if (
                    isinstance(d_obj, dict)
                    and d_obj.get("wid") == wid
                    and d_obj.get("meta") == dev_meta
                    and "fus" in d_obj
                    and "bas" in d_obj
                ):
                    fus_pred[wid] = str(d_obj["fus"])
                    bas_pred[wid] = str(d_obj["bas"])
                    continue
            except Exception:
                pass
        rec = _build_well(wid, b12_img)
        ep = linker.predict_proba(rec["ext"]["X_edge"])
        tr_k2 = p4b.solve_dag_mcf_tracks(
            rec["ext"]["graph"], rec["ext"]["cand_edges"], ep,
            tau_edge=float(args.tau_edge), enable_k2=True, backend="auto",
            min_track_len=80.0, dp_tol=1.0,
        )
        tracks = union_tracks(rec["q_tracks"], tr_k2, rec["ext"]["c10_tracks"], rec["ext"]["ens_tracks"])
        records = build_infer_window_records(tracks, int(rec["image"].shape[1]), wid)
        for w in records:
            for c in w.get("cands", []):
                c.pop("tree", None)
        f_one = predict_pack_with_ranker(fusion, records, cfg, [wid])
        b_one = predict_pack_with_ranker(base, records, cfg, [wid])
        fus_pred.update(f_one)
        bas_pred.update(b_one)
        _atomic_pickle_dump(dp, {"wid": wid, "fus": f_one[wid], "bas": b_one[wid], "meta": dev_meta})
        rec["maps"].clear()
        del rec, records, tracks, tr_k2
        gc.collect()

    wids = [str(w) for w in dev280["id"]]
    fus_pw = _score_map(fus_pred, dev280, metric)
    bas_pw = _score_map(bas_pred, dev280, metric)
    fus_eval = {"pq": float(np.mean(list(fus_pw.values()))) if fus_pw else 0.0, "per_well": fus_pw}
    bas_eval = {"pq": float(np.mean(list(bas_pw.values()))) if bas_pw else 0.0, "per_well": bas_pw}
    boot = paired_bootstrap(bas_eval["per_well"], fus_eval["per_well"], wids)
    rep = {
        "mode": "real",
        "b11_windows": len(b11_records),
        "dev280_wells": len(wids),
        "cfg": list(cfg),
        "nested": nested,
        "baseline_pq": bas_eval["pq"],
        "fusion_pq": fus_eval["pq"],
        "paired_bootstrap": boot,
        "gate_p_gt_0_95": bool(boot["p"] > 0.95 and boot["delta"] > 0),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    pkl_p = out_p / "phase5_fusion_rankers.pkl"
    _atomic_pickle_dump(
        pkl_p,
        {
            "fusion": fusion,
            "baseline": base,
            "linker": linker,
            "cfg": cfg,
            "tau_edge": float(args.tau_edge),
            "fusion_feature_names": FUSION_FEATURE_NAMES,
            "gate": rep["gate_p_gt_0_95"],
            "meta": cache_meta,
        },
    )
    rep["models_pkl"] = str(pkl_p)
    rep["cache_meta"] = cache_meta
    _atomic_write_text(out_p / "phase5_fusion_report.json", json.dumps(rep, indent=2, default=float) + "\n")
    print(json.dumps({k: rep[k] for k in ("baseline_pq", "fusion_pq", "paired_bootstrap", "gate_p_gt_0_95")}, indent=2), flush=True)
    return rep


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 5 4-stream fusion ranker")
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--out-dir", default="/kaggle/working/phase5_fusion")
    ap.add_argument("--phase5-weights", default="")
    ap.add_argument("--v1-weights", default="")
    ap.add_argument("--v2-weights", default="")
    ap.add_argument("--tmp-dir", default="/tmp/_phase5_fusion_prob")
    ap.add_argument("--b11-cache-dir", default="", help="Override b11_cache directory (e.g. /mnt/e/rogii_cache/p5_run1/b11_cache)")
    ap.add_argument("--dev280-cache-dir", default="", help="Override dev280_cache directory (e.g. /mnt/e/rogii_cache/p5_run1/dev280_cache)")
    ap.add_argument("--exclude-b11-wells-json", default="", help="JSON manifest of held-out b11 wells to exclude from ranker training")
    ap.add_argument("--allow-legacy-cache", action=argparse.BooleanOptionalAction, default=True, help="Allow resuming pre-patch b11 .pkl files without meta/X_edge")
    ap.add_argument("--verify-determinism-n", type=int, default=0, help="Recompute N cached b11 wells to verify determinism before resuming")
    ap.add_argument("--verify-determinism-only", action="store_true", help="Exit after verifying determinism on N cached b11 wells")
    ap.add_argument("--window-h", type=int, default=1600)
    ap.add_argument("--tta-vflip", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--tile-batch", type=int, default=3)
    ap.add_argument("--min-query-len", type=float, default=60.0)
    ap.add_argument("--tau-edge", type=float, default=0.50)
    ap.add_argument("--b11-limit", type=int, default=0)
    ap.add_argument("--b12-limit", type=int, default=0)
    ap.add_argument("--mock", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mock:
        run_mock(args.out_dir)
        return
    if not args.phase5_weights or not args.v1_weights or not args.v2_weights:
        raise SystemExit("--phase5-weights, --v1-weights and --v2-weights are required (or use --mock)")
    run_real(args)


if __name__ == "__main__":
    main()
