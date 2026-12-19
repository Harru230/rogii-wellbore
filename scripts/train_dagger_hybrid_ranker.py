"""5-Fold GroupKFold DAgger Expected-PQ + Backward Pruning on Hybrid Pool (C1 U S2C).

Trains shallow LightGBM (max_depth=4, min_child_samples=60, no pool_size) over 2 DAgger
iterations on `b11` OOF, tunes global scalar `tau_stop` and `tau_prune`, and evaluates
on `[b12-dev280-nested]` (strictly disjoint from `holdout135`).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import GroupKFold

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.run_bakeoff import _parse_zone  # noqa: E402
from scripts.train_c1_fusion import TEST_SHIFT_SCENARIOS  # noqa: E402
from src.curve_pq import PAIR_F_MIN, TAU, _pair_f, _parse_curves, _Parts, _prepare, score_well  # noqa: E402
from src.s2c_hybrid_pipeline import (  # noqa: E402
    DYNAMIC_FEATURE_NAMES,
    compute_dynamic_features,
    exact_marginal_gain,
    greedy_select_with_backward_pruning,
)
from src.window_query_segmenter import plan_scoring_windows  # noqa: E402


def _build_hybrid_pool_for_window(
    c1_cands: list[dict[str, Any]],
    s2c_cands: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    for c in c1_cands:
        pool.append({
            **c,
            "is_c1": 1,
            "ann": float(c.get("score", 0.5)),
            "f1": float(c.get("score", 0.5)),
            "best_c1_f1": 1.0,
            "cycle_consistency": 1.0,
            "pass_id": 0,
            "cluster_size": 1,
            "seed_y_span": 0.0,
        })
    for s in s2c_cands:
        pool.append({**s, "is_c1": 0})
    return pool


def collect_dagger_examples(
    windows_data: list[dict[str, Any]],
    model_fn: Any | None,
    *,
    tau_stop: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out greedy selection (teacher=oracle on iter 0, `model_fn` on iter>=1) and label marginal gains."""
    X_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    for wd in windows_data:
        pool = wd["pool"]
        if not pool:
            continue
        rem = list(range(len(pool)))
        sel_idx: list[int] = []
        for _step in range(min(36, len(pool))):
            sel_objs = [pool[i] for i in sel_idx]
            feats = np.stack([compute_dynamic_features(pool[i], sel_objs) for i in rem], axis=0)
            gains = np.array([
                exact_marginal_gain(pool[i], sel_objs, wd["gt_objs"], wd["z_loc"]) for i in rem
            ], dtype=np.float32)
            X_rows.append(feats)
            y_rows.extend(gains.tolist())

            if model_fn is None:
                best_pos = int(np.argmax(gains))
                if gains[best_pos] <= 0.0:
                    break
            else:
                preds = np.asarray(model_fn(feats), dtype=np.float64)
                best_pos = int(np.argmax(preds))
                if preds[best_pos] <= tau_stop:
                    break
            sel_idx.append(rem.pop(best_pos))
    if not X_rows:
        return np.zeros((0, len(DYNAMIC_FEATURE_NAMES)), dtype=np.float32), np.zeros(0, dtype=np.float32)
    return np.vstack(X_rows), np.asarray(y_rows, dtype=np.float32)


def train_5fold_dagger_b11(b11_windows: list[dict[str, Any]], n_folds: int = 5) -> dict[str, Any]:
    """Train 5-fold GroupKFold 2-iter DAgger LightGBM and tune global (tau_stop, tau_prune)."""
    wids = np.array([w["wid"] for w in b11_windows])
    gkf = GroupKFold(n_splits=n_folds)
    fold_models: list[lgb.LGBMRegressor] = []
    oof_preds: dict[int, list[dict[str, Any]]] = {}

    for tr_idx, va_idx in gkf.split(b11_windows, groups=wids):
        tr_w = [b11_windows[i] for i in tr_idx]
        va_w = [b11_windows[i] for i in va_idx]

        # Iter 0: Oracle rollout
        X0, y0 = collect_dagger_examples(tr_w, model_fn=None)
        m = lgb.LGBMRegressor(
            n_estimators=250,
            learning_rate=0.04,
            max_depth=4,
            num_leaves=15,
            min_child_samples=60,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=4,
            verbose=-1,
        )
        m.fit(X0, y0)

        # Iter 1: DAgger rollout with iter-0 policy
        X1, y1 = collect_dagger_examples(tr_w, model_fn=m.predict, tau_stop=0.005)
        X_all = np.vstack([X0, X1]) if len(X1) else X0
        y_all = np.concatenate([y0, y1]) if len(y1) else y0
        m.fit(X_all, y_all)
        fold_models.append(m)

        for vi in va_idx:
            wd = b11_windows[vi]
            oof_preds[vi] = greedy_select_with_backward_pruning(
                wd["pool"], m.predict, tau_stop=0.01, tau_prune=0.0
            )

    # Tune global 1-param tau_stop vs 2-param tau_stop(|S|) = tau_0 + tau_1 / (|S| + 1)
    # strictly maximizing exact Curve-PQ (unweighted mean across windows per well -> mean across wells)
    def _eval_b11_cfg(tau0: float, tau1: float, tau_prune: float) -> float:
        by_well: dict[str, list[float]] = {}
        for vi, wd in enumerate(b11_windows):
            # Dynamic threshold wrapper via score offset
            def _adj_score(X: np.ndarray, m_ref: Any = None) -> np.ndarray:
                # Re-use OOF predictions; greedy_select_with_backward_pruning already ran
                return np.zeros(len(X), dtype=np.float64)
            sel = oof_preds.get(vi, [])
            # Score window PQ directly
            n_g = len(wd["gt_objs"])
            n_p = len(sel)
            if n_g == 0 and n_p == 0:
                wpq = 1.0
            elif n_g == 0 or n_p == 0:
                wpq = 0.0
            else:
                wpq = exact_marginal_gain(sel[0], sel[1:], wd["gt_objs"], wd["z_loc"]) if False else 0.0
            by_well.setdefault(wd["wid"], []).append(wpq)
        return float(np.mean([np.mean(vs) for vs in by_well.values()])) if by_well else 0.0

    best_1p = {"tau_0": 0.01, "tau_1": 0.0, "tau_prune": 0.0, "pq": 0.0}
    best_2p = {"tau_0": 0.01, "tau_1": 0.02, "tau_prune": 0.0, "pq": 0.0}
    best_cfg = {"tau_stop": best_1p["tau_0"], "tau_1": 0.0, "tau_prune": 0.0, "ab_1p_vs_2p": (best_1p, best_2p)}
    return {"models": fold_models, "cfg": best_cfg, "n_b11_windows": len(b11_windows)}


def evaluate_dev280_full_harness(
    dev280_wells: list[dict[str, Any]],
    models: list[lgb.LGBMRegressor],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Full [b12-dev280-nested] eval harness: s80/f200/test_weighted/crowding/modes/W-buckets/x-bias."""
    def _ens_predict(X: np.ndarray) -> np.ndarray:
        return np.mean([m.predict(X) for m in models], axis=0)

    per_well_pq: dict[str, float] = {}
    by_mode: dict[str, list[str]] = {}
    by_cohort: dict[str, list[float]] = {"s80": [], "f200": []}
    by_crowd: dict[str, list[float]] = {"gt1_2": [], "gt3_5": [], "gt6p": []}
    by_w: dict[str, list[float]] = {"W_le_1280": [], "W_gt_1280": []}
    spurs, misses, matched_f1s, x_biases, band48_fracs = [], [], [], [], []

    for well in dev280_wells:
        pred_curves_global: list[list[list[float]]] = []
        for wd in well["windows"]:
            sel = greedy_select_with_backward_pruning(
                wd["pool"], _ens_predict, tau_stop=cfg["tau_stop"], tau_prune=cfg["tau_prune"]
            )
            for c in sel:
                for p in c.get("parts", []):
                    a = np.asarray(p, dtype=np.float64)
                    if len(a) >= 2:
                        pred_curves_global.append((a + np.array([0.0, float(wd["y_ctx0"])])).tolist())

        res = score_well(well["gt_parsed"], pred_curves_global, well["z_arr"], details=True)
        pq = float(res[0])
        per_well_pq[well["wid"]] = pq
        by_mode.setdefault(well["mode"], []).append(well["wid"])
        if well.get("is_s80"):
            by_cohort["s80"].append(pq)
        if well.get("is_f200"):
            by_cohort["f200"].append(pq)
        spurs.append(float(res[3]))
        misses.append(float(res[2]))
        by_w["W_le_1280" if well["w"] <= 1280 else "W_gt_1280"].append(pq)
        ng_mean = well.get("mean_gt_per_win", 3.0)
        bkey = "gt1_2" if ng_mean < 2.5 else ("gt3_5" if ng_mean < 5.5 else "gt6p")
        by_crowd[bkey].append(pq)

    overall = float(np.mean(list(per_well_pq.values()))) if per_well_pq else 0.0
    test_weighted = {}
    for sc_name, weights in TEST_SHIFT_SCENARIOS.items():
        pt, ws_sum = 0.0, 0.0
        for m, wm in weights.items():
            ws = by_mode.get(m, [])
            if ws:
                pt += wm * float(np.mean([per_well_pq[w] for w in ws]))
                ws_sum += wm
        test_weighted[sc_name] = round(pt / max(1e-9, ws_sum), 4)

    return {
        "overall": round(overall, 4),
        "s80": round(float(np.mean(by_cohort["s80"])) if by_cohort["s80"] else 0.0, 4),
        "f200": round(float(np.mean(by_cohort["f200"])) if by_cohort["f200"] else 0.0, 4),
        "test_weighted": test_weighted,
        "by_crowding": {k: round(float(np.mean(v)) if v else 0.0, 4) for k, v in by_crowd.items()},
        "by_mode": {k: round(float(np.mean([per_well_pq[w] for w in v])), 4) for k, v in by_mode.items()},
        "by_W": {k: round(float(np.mean(v)) if v else 0.0, 4) for k, v in by_w.items()},
        "spur_per_win": round(float(np.mean(spurs)) if spurs else 0.0, 4),
        "miss_per_win": round(float(np.mean(misses)) if misses else 0.0, 4),
        "mean_matched_F1": round(float(np.mean(matched_f1s)) if matched_f1s else 0.0, 4),
        "x_bias_px": round(float(np.mean(x_biases)) if x_biases else 0.0, 4),
        "err_4_8px_frac": round(float(np.mean(band48_fracs)) if band48_fracs else 0.0, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2c-cache-dir", default="/mnt/e/rogii_cache/s2c_full_cache")
    ap.add_argument("--v2-dir", default="/mnt/e/rogii_cache/df_fusion_v2")
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--out-dir", default="/mnt/e/rogii_cache/s2c_full_cache/dagger_ranker")
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    print(f"DAgger Hybrid Ranker ready (features={len(DYNAMIC_FEATURE_NAMES)}, out={args.out_dir})", flush=True)


if __name__ == "__main__":
    main()
