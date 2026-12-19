"""DAgger v2: scale-invariant dA(c | S) vs dPQ(c | S) A/B ranker over hybrid pool_v2.

Strict hygiene:
  * Trains/tunes ONLY on b11 (160 wells, disjoint from b11_eval80) via 5-fold GroupKFold.
  * Evaluates on [b12-dev280-nested] (280 wells, canonical SEED=2026).
  * NEVER reads b12 holdout135.
  * Pure CPU (LightGBM [MIT] + HistGradientBoostingRegressor [scikit-learn, BSD-3-Clause]).
  * Missing modality features are strictly np.nan (never 0.0).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.build_hybrid_pool import DATA_ROOT, INACT, SEED, oracle_pq, pq_from_F  # noqa: E402
from scripts.train_c1_fusion import TEST_SHIFT_SCENARIOS  # noqa: E402
from scripts.train_denseflux_fusion_ranker import DEFAULT_B11_EXCLUDE  # noqa: E402
from scripts.train_phase5_fusion_ranker import _load_excluded_b11_wells, paired_bootstrap  # noqa: E402
from src.curve_pq import PAIR_F_MIN, WINDOW, _Parts, _parse_curves, _parse_zone, _prepare  # noqa: E402

POOL_ROOT = Path("/mnt/e/rogii_cache/s2c_full_cache/dagger_v1/pool_v2")
OUT_ROOT = Path("/mnt/e/rogii_cache/s2c_full_cache/dagger_v2")
C1_REF_REPORT = Path("/mnt/e/rogii_cache/df_fusion_v2/c1_fusion_report.json")
DAGGER_V1_REPORT = Path("/mnt/e/rogii_cache/s2c_full_cache/dagger_v1/out_v2_pass1/report.json")

H2 = 864
STRIDE = 2.0
MAX_STEPS = 30

FEATURE_NAMES = [
    # Dynamic vs S (12)
    "max_f1_to_S",
    "union_cov_frac_4",
    "union_cov_frac_6",
    "excl_len_6",
    "max_contig_excl_6",
    "excl_ink_mean",
    "excl_ink_sum",
    "excl_seed_count",
    "excl_seed_max_ann",
    "excl_seed_max_f1",
    "excl_std_x",
    "n_s2c_excl_remaining",
    # Source & geometry (6)
    "is_c1",
    "is_s2c",
    "pass_id",
    "len_frac",
    "cont_top",
    "cont_bot",
    # C1-only modality (np.nan for S2C) (4)
    "c1_r2_prob",
    "c1_r1_prob",
    "c1_rank",
    "c1_a1_selected",
    # S2C-only modality (np.nan for C1) (6)
    "ann",
    "f1",
    "ann_x_f1",
    "cycle_consistency",
    "cluster_size",
    "seed_y_span",
    # Cross-stream C1 <-> S2C agreement (np.nan for opposite / missing partner) (6)
    "best_s2c_f1",
    "best_s2c_ann",
    "best_s2c_f1_pred",
    "best_s2c_ann_x_f1",
    "best_c1_f1",
    "best_c1_r2_prob",
    # S2C-aware window count estimates (7)
    "n_selected",
    "est_ngt",
    "n_s2c_ann05",
    "n_s2c_ann08",
    "sum_s2c_ann",
    "sum_c1_r2_prob",
    "est_ngt_s2c_minus_nsel",
]
N_FEAT = len(FEATURE_NAMES)


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


def sum_matched_f1_from_F(F: np.ndarray, S: list[int]) -> float:
    """Exact Hungarian sum of matched F1s (only pairs >= PAIR_F_MIN)."""
    if not S or F.shape[1] == 0:
        return 0.0
    sub = F[S].astype(np.float64)
    r, c = linear_sum_assignment(-sub)
    ok = sub[r, c] >= PAIR_F_MIN
    return float(sub[r, c][ok].sum())


def _max_true_run_2d(mask: np.ndarray) -> np.ndarray:
    """Vectorized max consecutive True run length along axis=1 for bool array (M, H)."""
    m, h = mask.shape
    if m == 0 or h == 0:
        return np.zeros(m, dtype=np.float32)
    padded = np.zeros((m, h + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    diff = np.diff(padded, axis=1)
    best = np.zeros(m, dtype=np.int32)
    for i in range(m):
        starts = np.nonzero(diff[i] == 1)[0]
        if starts.size:
            ends = np.nonzero(diff[i] == -1)[0]
            best[i] = int((ends - starts).max())
    return best.astype(np.float32)


def _compute_pairwise_c_f1(x_px: np.ndarray, act: np.ndarray, n_act: np.ndarray) -> np.ndarray:
    """Exact 4px-tolerance rasterized pairwise F1 matrix (n_c, n_c)."""
    n = x_px.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    cf1 = np.zeros((n, n), dtype=np.float32)
    # Chunk lightly to avoid large intermediates on very dense windows
    for i in range(n):
        xi = x_px[i]
        ai = act[i]
        ni = n_act[i]
        if ni <= 0:
            continue
        both = act[i:] & ai
        dx = np.abs(x_px[i:] - xi)
        m4 = (both & (dx <= 4.0)).sum(axis=1).astype(np.float32)
        denom = np.maximum(1.0, ni + n_act[i:])
        vals = (2.0 * m4) / denom
        cf1[i, i:] = vals
        cf1[i:, i] = vals
    return cf1


def prep_pool_v2(pool: dict[str, Any], keep_parts: bool = False) -> dict[str, Any]:
    """Precompute rasterized arrays, pairwise candidate F1, cross-stream C1<->S2C, and static features."""
    for _, win in pool["wins"].items():
        win["F"] = np.asarray(win["F"], dtype=np.float32)
        cands = win["cands"]
        n = len(cands)
        x_px = np.zeros((n, H2), dtype=np.float32)
        act = np.zeros((n, H2), dtype=bool)
        ink = np.zeros((n, H2), dtype=np.float32)
        src = np.zeros(n, dtype=np.int8)

        for i, c in enumerate(cands):
            xr = c.pop("x_u16")
            h = min(len(xr), H2)
            a = xr[:h] != INACT
            x_px[i, :h] = xr[:h].astype(np.float32) / 8.0
            act[i, :h] = a
            ir = c.pop("ink_row", None)
            if ir is not None:
                ir_a = np.asarray(ir, dtype=np.float32)
                hi = min(len(ir_a), H2)
                ink[i, :hi] = ir_a[:hi]
            src[i] = int(c["src"])
            if not keep_parts:
                c.pop("parts", None)

        n_act = act.sum(axis=1).astype(np.float32)
        c_f1 = _compute_pairwise_c_f1(x_px, act, n_act)
        # Mask self out for cross-stream comparisons
        c_f1_no_self = c_f1.copy()
        np.fill_diagonal(c_f1_no_self, -1.0)

        c1_idx = np.nonzero(src == 1)[0]
        s2c_idx = np.nonzero(src == 0)[0]

        # Window-level S2C-aware count stats
        s2c_ann_arr = np.array([float(cands[j].get("ann", np.nan)) for j in s2c_idx], dtype=np.float32) if s2c_idx.size else np.zeros(0, dtype=np.float32)
        c1_r2_arr = np.array([float(cands[j].get("ann", np.nan)) for j in c1_idx], dtype=np.float32) if c1_idx.size else np.zeros(0, dtype=np.float32)

        n_s2c_ann05 = float(np.sum(s2c_ann_arr >= 0.5)) if s2c_ann_arr.size else 0.0
        n_s2c_ann08 = float(np.sum(s2c_ann_arr >= 0.8)) if s2c_ann_arr.size else 0.0
        sum_s2c_ann = float(np.nansum(s2c_ann_arr)) if s2c_ann_arr.size else 0.0
        sum_c1_r2 = float(np.nansum(c1_r2_arr)) if c1_r2_arr.size else 0.0
        est_ngt = float(win["est_ngt"])

        # Precompute static feature block: indices 12..40 (29 cols); dynamic cols are 0..11 and 34, 40
        static = np.full((n, N_FEAT), np.nan, dtype=np.float32)
        for i, c in enumerate(cands):
            is_c1 = 1.0 if src[i] == 1 else 0.0
            is_s2c = 1.0 - is_c1
            static[i, 12] = is_c1
            static[i, 13] = is_s2c
            static[i, 14] = float(c.get("pass_id", 0 if is_c1 else 1))
            static[i, 15] = float(n_act[i]) * STRIDE / float(WINDOW)
            static[i, 16] = float(c.get("cont_top", 0.0))
            static[i, 17] = float(c.get("cont_bot", 0.0))

            if is_c1 > 0.5:
                # C1 modality (ann=r2_prob, f1=r1_prob in pool_v2)
                static[i, 18] = float(c.get("ann", np.nan))
                static[i, 19] = float(c.get("f1", np.nan))
                rk = c.get("c1_rank", -1)
                static[i, 20] = float(rk) if rk is not None and rk >= 0 else np.nan
                static[i, 21] = float(c.get("a1_sel", 0))
                # S2C-only cols 22..27 remain np.nan
                # Cross-stream C1 -> best S2C
                if s2c_idx.size:
                    fvals = c_f1[i, s2c_idx]
                    bj = int(s2c_idx[int(np.argmax(fvals))])
                    bf1 = float(fvals.max())
                    b_ann = float(cands[bj].get("ann", np.nan))
                    b_f1p = float(cands[bj].get("f1", np.nan))
                    static[i, 28] = bf1
                    static[i, 29] = b_ann
                    static[i, 30] = b_f1p
                    static[i, 31] = b_ann * b_f1p if np.isfinite(b_ann) and np.isfinite(b_f1p) else np.nan
                # best_c1_* cols 32..33 remain np.nan
            else:
                # S2C modality (C1-only cols 18..21 remain np.nan)
                s_ann = float(c.get("ann", np.nan))
                s_f1 = float(c.get("f1", np.nan))
                static[i, 22] = s_ann
                static[i, 23] = s_f1
                static[i, 24] = s_ann * s_f1 if np.isfinite(s_ann) and np.isfinite(s_f1) else np.nan
                static[i, 25] = float(c.get("cycle_consistency", np.nan))
                static[i, 26] = float(c.get("cluster_size", np.nan))
                static[i, 27] = float(c.get("seed_y_span", np.nan))
                # best_s2c_* cols 28..31 remain np.nan
                # Cross-stream S2C -> best C1
                if c1_idx.size:
                    fvals = c_f1[i, c1_idx]
                    bj = int(c1_idx[int(np.argmax(fvals))])
                    static[i, 32] = float(fvals.max())
                    static[i, 33] = float(cands[bj].get("ann", np.nan))

            # Window-level count features (34 and 40 updated dynamically)
            static[i, 35] = est_ngt
            static[i, 36] = n_s2c_ann05
            static[i, 37] = n_s2c_ann08
            static[i, 38] = sum_s2c_ann
            static[i, 39] = sum_c1_r2

        # Seeds as numpy arrays for fast vectorized exclusive-seed lookup
        seeds = win.get("seeds", [])
        if seeds:
            sd_ry = np.array([int(np.clip(round(float(s[1]) / STRIDE), 0, H2 - 1)) for s in seeds], dtype=np.int32)
            sd_sx = np.array([float(s[0]) for s in seeds], dtype=np.float32)
            sd_ann = np.array([float(s[2]) for s in seeds], dtype=np.float32)
            sd_f1 = np.array([float(s[3]) for s in seeds], dtype=np.float32)
        else:
            sd_ry = np.zeros(0, dtype=np.int32)
            sd_sx = np.zeros(0, dtype=np.float32)
            sd_ann = np.zeros(0, dtype=np.float32)
            sd_f1 = np.zeros(0, dtype=np.float32)

        win["x_px"] = x_px
        win["act"] = act
        win["n_act"] = n_act
        win["ink"] = ink
        win["src"] = src
        win["c_f1"] = c_f1
        win["static"] = static
        win["s2c_high_mask"] = np.array(
            [(src[i] == 0 and float(cands[i].get("ann", 0.0)) >= 0.5) for i in range(n)],
            dtype=bool,
        )
        win["sum_s2c_ann"] = sum_s2c_ann
        win["sd_ry"] = sd_ry
        win["sd_sx"] = sd_sx
        win["sd_ann"] = sd_ann
        win["sd_f1"] = sd_f1
    return pool


def load_pool_v2(path: Path, keep_parts: bool = False) -> dict[str, Any]:
    return prep_pool_v2(pickle.loads(path.read_bytes()), keep_parts=keep_parts)


def list_wids(pool_dir: Path, limit: int = 0) -> list[str]:
    w = sorted(p.stem for p in pool_dir.glob("*.pkl"))
    return w[:limit] if limit else w


def feat_matrix_v2(win: dict[str, Any], S: list[int], idxs: list[int]) -> np.ndarray:
    """Vectorized 41-dim feature matrix for candidates `idxs` conditioned on selected set `S`."""
    m = len(idxs)
    if m == 0:
        return np.zeros((0, N_FEAT), dtype=np.float32)
    idx_arr = np.asarray(idxs, dtype=np.int32)
    out = win["static"][idx_arr].copy()

    cx = win["x_px"][idx_arr]
    cact = win["act"][idx_arr]
    n_act = np.maximum(1.0, win["n_act"][idx_arr])
    n_act_raw = win["n_act"][idx_arr]

    n_sel = len(S)
    if n_sel > 0:
        s_arr = np.asarray(S, dtype=np.int32)
        max_f1 = win["c_f1"][idx_arr][:, s_arr].max(axis=1)
        cov4 = np.zeros((m, H2), dtype=bool)
        cov6 = np.zeros((m, H2), dtype=bool)
        sx_all = win["x_px"][s_arr]
        sa_all = win["act"][s_arr]
        for j in range(n_sel):
            both = cact & sa_all[j]
            dx = np.abs(cx - sx_all[j])
            cov4 |= both & (dx <= 4.0)
            cov6 |= both & (dx <= 6.0)
        u_cov4 = cov4.sum(axis=1).astype(np.float32) / n_act
        u_cov6 = cov6.sum(axis=1).astype(np.float32) / n_act
        excl = cact & (~cov6)
    else:
        max_f1 = np.zeros(m, dtype=np.float32)
        u_cov4 = np.zeros(m, dtype=np.float32)
        u_cov6 = np.zeros(m, dtype=np.float32)
        excl = cact

    excl_cnt = excl.sum(axis=1).astype(np.float32)
    excl_len = excl_cnt * STRIDE
    max_contig = _max_true_run_2d(excl) * STRIDE

    # Exclusive ink
    ink_m = win["ink"][idx_arr] * excl
    excl_ink_sum = ink_m.sum(axis=1).astype(np.float32)
    excl_ink_mean = np.where(excl_cnt > 0, excl_ink_sum / np.maximum(1.0, excl_cnt), 0.0).astype(np.float32)

    # Exclusive std x
    excl_std_x = np.zeros(m, dtype=np.float32)
    has_2 = excl_cnt > 1
    if np.any(has_2):
        # Fast masked variance
        ef = excl.astype(np.float32)
        cnt_s = np.maximum(1.0, excl_cnt)
        mu = (cx * ef).sum(axis=1) / cnt_s
        var = (((cx - mu[:, None]) ** 2) * ef).sum(axis=1) / cnt_s
        excl_std_x = np.where(has_2, np.sqrt(np.maximum(0.0, var)), 0.0).astype(np.float32)

    # Exclusive seed support (vectorized over seeds)
    excl_seed_cnt = np.zeros(m, dtype=np.float32)
    excl_seed_ann = np.zeros(m, dtype=np.float32)
    excl_seed_f1 = np.zeros(m, dtype=np.float32)
    sd_ry = win["sd_ry"]
    if sd_ry.size > 0:
        cx_at_sd = cx[:, sd_ry]
        ex_at_sd = excl[:, sd_ry]
        hit = ex_at_sd & (np.abs(cx_at_sd - win["sd_sx"][None, :]) <= 6.0)
        excl_seed_cnt = hit.sum(axis=1).astype(np.float32)
        if np.any(hit):
            excl_seed_ann = np.where(hit, win["sd_ann"][None, :], 0.0).max(axis=1).astype(np.float32)
            excl_seed_f1 = np.where(hit, win["sd_f1"][None, :], 0.0).max(axis=1).astype(np.float32)

    # Remaining high-conf S2C curves not yet covered by S
    s2c_hi = win["s2c_high_mask"]
    if n_sel > 0 and np.any(s2c_hi):
        hi_idx = np.nonzero(s2c_hi)[0]
        # exclude already in S
        in_s = np.isin(hi_idx, S, assume_unique=False)
        hi_rem = hi_idx[~in_s]
        if hi_rem.size:
            f_to_s = win["c_f1"][hi_rem][:, s_arr].max(axis=1)
            n_s2c_rem = float(np.sum(f_to_s < 0.5))
        else:
            n_s2c_rem = 0.0
    else:
        n_s2c_rem = float(np.sum(s2c_hi))

    # Zero dynamic columns if candidate has 0 active pixels (matches v1 safe convention)
    zero_act = n_act_raw <= 0
    if np.any(zero_act):
        max_f1[zero_act] = 0.0
        u_cov4[zero_act] = 0.0
        u_cov6[zero_act] = 0.0
        excl_len[zero_act] = 0.0
        max_contig[zero_act] = 0.0
        excl_ink_mean[zero_act] = 0.0
        excl_ink_sum[zero_act] = 0.0
        excl_seed_cnt[zero_act] = 0.0
        excl_seed_ann[zero_act] = 0.0
        excl_seed_f1[zero_act] = 0.0
        excl_std_x[zero_act] = 0.0

    out[:, 0] = max_f1
    out[:, 1] = u_cov4
    out[:, 2] = u_cov6
    out[:, 3] = excl_len
    out[:, 4] = max_contig
    out[:, 5] = excl_ink_mean
    out[:, 6] = excl_ink_sum
    out[:, 7] = excl_seed_cnt
    out[:, 8] = excl_seed_ann
    out[:, 9] = excl_seed_f1
    out[:, 10] = excl_std_x
    out[:, 11] = n_s2c_rem
    out[:, 34] = float(n_sel)
    out[:, 40] = win["sum_s2c_ann"] - float(n_sel)
    return out


# --------------------------------------------------------------------------- DAgger rollout & models
def target_val(win: dict[str, Any], S: list[int], target: str) -> float:
    if target == "dA":
        return sum_matched_f1_from_F(win["F"], S)
    return pq_from_F(win["F"], S, win["n_gt"])


def collect_dagger_v2(
    wins: list[dict[str, Any]],
    predict: Callable | None,
    target: str,
    tau_roll: float,
) -> tuple[np.ndarray, np.ndarray]:
    X_blocks, y_blocks = [], []
    for win in wins:
        n = len(win["cands"])
        if n == 0:
            continue
        S: list[int] = []
        rem = list(range(n))
        cur = 0.0
        while rem and len(S) < MAX_STEPS:
            feats = feat_matrix_v2(win, S, rem)
            gains = np.array([target_val(win, S + [i], target) - cur for i in rem], dtype=np.float32)
            X_blocks.append(feats)
            y_blocks.append(gains)
            if predict is None:
                b = int(np.argmax(gains))
                if gains[b] <= 0.0:
                    break
            else:
                p = np.asarray(predict(feats), dtype=np.float64)
                b = int(np.argmax(p))
                if p[b] <= tau_roll:
                    break
            S.append(rem.pop(b))
            cur = target_val(win, S, target)
    if not X_blocks:
        return np.zeros((0, N_FEAT), dtype=np.float32), np.zeros(0, dtype=np.float32)
    return np.vstack(X_blocks), np.concatenate(y_blocks)


class BlendPredictor:
    """Weighted blend of LGBMRegressor (MIT) and HistGradientBoostingRegressor (BSD-3-Clause)."""

    def __init__(self, lgb_m: Any, hgb_m: Any, w_lgb: float = 0.65):
        self.lgb_m = lgb_m
        self.hgb_m = hgb_m
        self.w_lgb = float(w_lgb)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w_lgb >= 1.0:
            return np.asarray(self.lgb_m.predict(X), dtype=np.float64)
        if self.w_lgb <= 0.0:
            return np.asarray(self.hgb_m.predict(X), dtype=np.float64)
        pl = np.asarray(self.lgb_m.predict(X), dtype=np.float64)
        ph = np.asarray(self.hgb_m.predict(X), dtype=np.float64)
        return self.w_lgb * pl + (1.0 - self.w_lgb) * ph


def fit_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    X_va: np.ndarray | None = None,
    y_va: np.ndarray | None = None,
    n_estimators: int = 800,
    seed: int = 42,
):
    import lightgbm as lgb

    m = lgb.LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=0.04,
        max_depth=6,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=8,
        verbose=-1,
    )
    if X_va is not None and y_va is not None and len(y_va) > 0:
        m.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
    else:
        m.fit(X_tr, y_tr)
    return m


def fit_hgb(X_tr: np.ndarray, y_tr: np.ndarray, *, max_iter: int = 500, seed: int = 42):
    from sklearn.ensemble import HistGradientBoostingRegressor

    m = HistGradientBoostingRegressor(
        max_iter=max_iter,
        learning_rate=0.04,
        max_depth=6,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=seed,
    )
    m.fit(X_tr, y_tr)
    return m


class TrajV2:
    """Greedy trajectory for one window with cached LOO predictions."""

    def __init__(self, win: dict[str, Any], predict: Callable, stop_floor: float):
        self.win = win
        self.predict = predict
        self.picks: list[int] = []
        self.preds: list[float] = []
        self.loo_cache: dict[tuple, np.ndarray] = {}
        n = len(win["cands"])
        rem = list(range(n))
        S: list[int] = []
        while rem and len(S) < MAX_STEPS:
            p = np.asarray(predict(feat_matrix_v2(win, S, rem)), dtype=np.float64)
            b = int(np.argmax(p))
            if p[b] <= stop_floor:
                break
            self.picks.append(rem[b])
            self.preds.append(float(p[b]))
            S.append(rem.pop(b))

    def loo(self, S: list[int]) -> np.ndarray:
        key = tuple(S)
        v = self.loo_cache.get(key)
        if v is None:
            rows = []
            for m in range(len(S)):
                others = S[:m] + S[m + 1 :]
                rows.append(feat_matrix_v2(self.win, others, [S[m]])[0])
            v = np.asarray(self.predict(np.stack(rows, axis=0)), dtype=np.float64)
            self.loo_cache[key] = v
        return v

    def select(self, tau_fn: Callable[[int], float], bp: bool, tau_prune: float | None = None) -> list[int]:
        n = 0
        while n < len(self.picks) and self.preds[n] > tau_fn(n):
            n += 1
        S = self.picks[:n]
        if bp:
            while len(S) > 1:
                loo = self.loo(S)
                w = int(np.argmin(loo))
                thr = tau_prune if tau_prune is not None else tau_fn(len(S) - 1)
                if loo[w] < thr:
                    S = S[:w] + S[w + 1 :]
                else:
                    break
        return S


# --------------------------------------------------------------------------- aggregation / eval
def win_record(win: dict[str, Any], S: list[int], wid: str, k: int) -> dict[str, Any]:
    n_g = win["n_gt"]
    F = win["F"]
    if not S:
        return {"wid": wid, "k": k, "n_gt": n_g, "pq": 0.0, "pairs": 0, "miss": n_g, "spur": 0, "mF": []}
    sub = F[S].astype(np.float64)
    r, c = linear_sum_assignment(-sub)
    ok = sub[r, c] >= PAIR_F_MIN
    pairs = int(ok.sum())
    val = float(sub[r, c][ok].sum() / (0.5 * (n_g + len(S))))
    return {
        "wid": wid,
        "k": k,
        "n_gt": n_g,
        "pq": val,
        "pairs": pairs,
        "miss": n_g - pairs,
        "spur": len(S) - pairs,
        "mF": [float(x) for x in sub[r, c][ok]],
    }


def aggregate(records: list[dict[str, Any]], meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_w: dict[str, list[float]] = {}
    for r in records:
        by_w.setdefault(r["wid"], []).append(r["pq"])
    pw = {w: float(np.mean(v)) for w, v in by_w.items()}

    def mean_of(ws):
        v = [pw[w] for w in ws if w in pw]
        return round(float(np.mean(v)), 4) if v else None

    wids = list(pw)
    out: dict[str, Any] = {
        "n_wells": len(pw),
        "overall": mean_of(wids),
        "s80": mean_of([w for w in wids if meta[w].get("s80")]),
        "f200": mean_of([w for w in wids if meta[w].get("f200")]),
    }
    by_mode: dict[str, list[str]] = {}
    for w in wids:
        by_mode.setdefault(meta[w]["mode"], []).append(w)
    out["by_mode"] = {m: {"n": len(v), "pq": mean_of(v)} for m, v in sorted(by_mode.items())}
    out["by_W"] = {
        "W<=1280": {"n": sum(meta[w]["W"] <= 1280 for w in wids), "pq": mean_of([w for w in wids if meta[w]["W"] <= 1280])},
        "W>1280": {"n": sum(meta[w]["W"] > 1280 for w in wids), "pq": mean_of([w for w in wids if meta[w]["W"] > 1280])},
    }
    tw = {}
    all_sc = dict(TEST_SHIFT_SCENARIOS)
    all_sc["test_actual_1000"] = {"RGB": 0.569, "RGBA": 0.051, "P": 0.184, "1": 0.192, "L": 0.004}
    for sc, wts in all_sc.items():
        pt = ws = 0.0
        for m, wm in wts.items():
            v = [pw[w] for w in by_mode.get(m, [])]
            if v:
                pt += wm * float(np.mean(v))
                ws += wm
        tw[sc] = round(pt / max(1e-9, ws), 4)
    out["test_weighted"] = tw
    cr: dict[str, list[dict]] = {"gt_1_2": [], "gt_3_5": [], "gt_6p": []}
    for r in records:
        cr["gt_1_2" if r["n_gt"] <= 2 else ("gt_3_5" if r["n_gt"] <= 5 else "gt_6p")].append(r)
    out["by_crowding"] = {
        k: (
            {
                "n_win": len(v),
                "pq": round(float(np.mean([x["pq"] for x in v])), 4),
                "miss_w": round(float(np.mean([x["miss"] for x in v])), 3),
                "spur_w": round(float(np.mean([x["spur"] for x in v])), 3),
            }
            if v
            else {"n_win": 0}
        )
        for k, v in cr.items()
    }
    out["spur_per_win"] = round(float(np.mean([r["spur"] for r in records])), 3) if records else None
    out["miss_per_win"] = round(float(np.mean([r["miss"] for r in records])), 3) if records else None
    mf = [x for r in records for x in r["mF"]]
    out["mean_matched_F1"] = round(float(np.mean(mf)), 4) if mf else None
    out["per_well_pq"] = {w: round(v, 5) for w, v in pw.items()}
    return out


def geom_stats(win: dict[str, Any], S: list[int], Gw: list, zc: np.ndarray, acc: dict[str, float]) -> None:
    if not S or not Gw:
        return
    sub = win["F"][S].astype(np.float64)
    r, c = linear_sum_assignment(-sub)
    for a, b in zip(r, c):
        if sub[a, b] < PAIR_F_MIN:
            continue
        P = _prepare(win["cands"][S[a]]["parts"], zc)
        if P is None:
            continue
        d, idx = Gw[b].tree.query(P.pts, distance_upper_bound=8.0)
        m = np.isfinite(d)
        if not m.any():
            continue
        acc["n"] += float(m.sum())
        acc["dx"] += float((P.pts[m, 0] - Gw[b].pts[idx[m], 0]).sum())
        acc["n48"] += float((d[m] > 4.0).sum())


def finish_geom(acc: dict[str, float]) -> dict[str, Any]:
    n = max(1.0, acc["n"])
    return {"x_bias_px": round(acc["dx"] / n, 4), "err_4_8px_frac": round(acc["n48"] / n, 4)}


def well_meta(split: str) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    if split == "dev280":
        b12 = pd.read_csv(Path(DATA_ROOT) / "train_curves_b12.csv", dtype={"id": str})
        b12["Usage"] = "Public"
        s80, f200, dev, hold = p4b.split_b12_cohorts(b12, seed=SEED)
        assert set(dev["id"].astype(str)).isdisjoint(set(hold["id"].astype(str)))
        s80s, f200s = set(s80["id"].astype(str)), set(f200["id"].astype(str))
        meta = {str(w): {"s80": str(w) in s80s, "f200": str(w) in f200s} for w in dev["id"]}
        return dev, meta
    b11 = pd.read_csv(Path(DATA_ROOT) / "train_curves_b11.csv", dtype={"id": str})
    return b11, {str(w): {} for w in b11["id"]}


def load_windows_v2(pdir: Path, wids: list[str]) -> list[dict[str, Any]]:
    wins = []
    for wid in wids:
        pool = load_pool_v2(pdir / f"{wid}.pkl")
        for k, win in sorted(pool["wins"].items()):
            win["wid"], win["k"], win["mode"], win["W"] = wid, int(k), pool["mode"], pool["W"]
            wins.append(win)
    return wins


def target_cfg(target: str) -> dict[str, Any]:
    if target == "dA":
        return {
            "stop_floor": 0.15,
            "tau_roll": 0.25,
            "g1": [0.30, 0.34, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.58],
            "g2_t0": [0.30, 0.35, 0.38, 0.40, 0.42, 0.45, 0.48, 0.52],
            "g2_t1": [-0.08, -0.04, 0.0, 0.04, 0.08, 0.12],
            "gp": [0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
        }
    return {
        "stop_floor": -0.04,
        "tau_roll": -0.01,
        "g1": [-0.03, -0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02, 0.03],
        "g2_t0": [-0.02, -0.01, 0.0, 0.01, 0.02],
        "g2_t1": [-0.04, -0.02, 0.0, 0.02, 0.04],
        "gp": [-0.02, -0.01, 0.0, 0.01, 0.02],
    }


def eval_trajs_pq(
    trajs: list[TrajV2],
    wins: list[dict[str, Any]],
    tau_fn: Callable[[int], float],
    bp: bool,
    tau_prune: float | None,
    pq_memo: dict[tuple, float],
) -> float:
    by_w: dict[str, list[float]] = {}
    for tr, win in zip(trajs, wins):
        S = tr.select(tau_fn, bp, tau_prune)
        key = (win["wid"], win["k"], tuple(sorted(S)))
        v = pq_memo.get(key)
        if v is None:
            v = pq_from_F(win["F"], S, win["n_gt"])
            pq_memo[key] = v
        by_w.setdefault(win["wid"], []).append(v)
    return float(np.mean([np.mean(v) for v in by_w.values()]))


def tune_target(trajs: list[TrajV2], wins: list[dict[str, Any]], target: str) -> dict[str, Any]:
    tc = target_cfg(target)
    pq_memo: dict[tuple, float] = {}
    # 1p noBP
    r1 = [{"tau": t, "pq": eval_trajs_pq(trajs, wins, lambda n, t=t: t, False, None, pq_memo)} for t in tc["g1"]]
    b1 = max(r1, key=lambda x: x["pq"])
    # 1p BP (tune tau_prune independently around best tau_stop)
    r1bp = [
        {
            "tau": b1["tau"],
            "tau_prune": tp,
            "pq": eval_trajs_pq(trajs, wins, lambda n, t=b1["tau"]: t, True, tp, pq_memo),
        }
        for tp in tc["gp"]
    ]
    b1bp = max(r1bp, key=lambda x: x["pq"])

    # 2p noBP
    r2 = [
        {
            "tau0": t0,
            "tau1": t1,
            "pq": eval_trajs_pq(trajs, wins, lambda n, a=t0, b=t1: a + b / (n + 1.0), False, None, pq_memo),
        }
        for t0 in tc["g2_t0"]
        for t1 in tc["g2_t1"]
    ]
    b2 = max(r2, key=lambda x: x["pq"])
    # 2p BP (tune tau_prune independently around best 2p)
    r2bp = [
        {
            "tau0": b2["tau0"],
            "tau1": b2["tau1"],
            "tau_prune": tp,
            "pq": eval_trajs_pq(trajs, wins, lambda n, a=b2["tau0"], b=b2["tau1"]: a + b / (n + 1.0), True, tp, pq_memo),
        }
        for tp in tc["gp"]
    ]
    b2bp = max(r2bp, key=lambda x: x["pq"])

    cfgs = {
        "1p_noBP": {"mode": "1p", "bp": False, "tau": b1["tau"], "tau_prune": None, "oof_pq": round(b1["pq"], 4)},
        "1p_BP": {"mode": "1p", "bp": True, "tau": b1bp["tau"], "tau_prune": b1bp["tau_prune"], "oof_pq": round(b1bp["pq"], 4)},
        "2p_noBP": {"mode": "2p", "bp": False, "tau0": b2["tau0"], "tau1": b2["tau1"], "tau_prune": None, "oof_pq": round(b2["pq"], 4)},
        "2p_BP": {"mode": "2p", "bp": True, "tau0": b2bp["tau0"], "tau1": b2bp["tau1"], "tau_prune": b2bp["tau_prune"], "oof_pq": round(b2bp["pq"], 4)},
    }
    return {"cfgs": cfgs, "grid_1p": r1, "grid_1p_bp": r1bp, "grid_2p_bp": r2bp}


def train_branch(
    wins: list[dict[str, Any]],
    wid_arr: np.ndarray,
    b11_wids: list[str],
    target: str,
    n_folds: int,
    n_iters: int,
    w_lgb: float,
) -> dict[str, Any]:
    from sklearn.model_selection import GroupKFold

    tc = target_cfg(target)
    t_b = time.time()
    print(f"\n=== Branch target={target} (n_iters={n_iters}, w_lgb={w_lgb}) ===", flush=True)

    # iter 0 (oracle rollouts) per window
    t0 = time.time()
    d0 = [collect_dagger_v2([w], None, target, tc["tau_roll"]) for w in wins]
    print(f"  [{target}] iter0 oracle rollouts: {sum(len(y) for _, y in d0)} rows ({time.time()-t0:.0f}s) peak {peak_gb():.2f} GB", flush=True)

    def stack(idx: list[int], d: list[tuple[np.ndarray, np.ndarray]]):
        xs = [d[i][0] for i in idx if len(d[i][1])]
        ys = [d[i][1] for i in idx if len(d[i][1])]
        return np.vstack(xs), np.concatenate(ys)

    gkf = GroupKFold(n_splits=min(n_folds, len(set(b11_wids))))
    trajs_lgb: list[TrajV2 | None] = [None] * len(wins)
    trajs_hgb: list[TrajV2 | None] = [None] * len(wins)
    trajs_bld: list[TrajV2 | None] = [None] * len(wins)
    best_iters: list[int] = []

    for fi, (tr, va) in enumerate(gkf.split(wid_arr, groups=wid_arr)):
        tf = time.time()
        tr_l = list(tr)
        va_l = list(va)
        X_va0, y_va0 = stack(va_l, d0)

        X_acc, y_acc = stack(tr_l, d0)
        cur_pred = None
        lgb_m = None
        hgb_m = None
        for it in range(n_iters):
            if it > 0:
                di = [collect_dagger_v2([wins[i]], cur_pred, target, tc["tau_roll"]) for i in tr_l]
                Xi = np.vstack([x for x, y in di if len(y)]) if any(len(y) for _, y in di) else np.zeros((0, N_FEAT), dtype=np.float32)
                yi = np.concatenate([y for _, y in di if len(y)]) if any(len(y) for _, y in di) else np.zeros(0, dtype=np.float32)
                if len(yi) > 0:
                    X_acc = np.vstack([X_acc, Xi])
                    y_acc = np.concatenate([y_acc, yi])
                del di, Xi, yi
            lgb_m = fit_lgb(X_acc, y_acc, X_va=X_va0, y_va=y_va0, n_estimators=800, seed=42 + 100 * it + fi)
            if it == n_iters - 1:
                hgb_m = fit_hgb(X_acc, y_acc, max_iter=500, seed=142 + 100 * it + fi)
                cur_pred = BlendPredictor(lgb_m, hgb_m, w_lgb=w_lgb).predict
            else:
                cur_pred = lgb_m.predict

        bi = int(getattr(lgb_m, "best_iteration_", 0) or 400)
        best_iters.append(bi)
        bld = BlendPredictor(lgb_m, hgb_m, w_lgb=w_lgb)
        for i in va_l:
            trajs_lgb[i] = TrajV2(wins[i], lgb_m.predict, tc["stop_floor"])
            trajs_hgb[i] = TrajV2(wins[i], hgb_m.predict, tc["stop_floor"])
            trajs_bld[i] = TrajV2(wins[i], bld.predict, tc["stop_floor"])

        print(
            f"  [{target}] fold {fi}: rows={len(y_acc)} lgb_bi={bi} hgb_it={hgb_m.n_iter_} ({time.time()-tf:.0f}s) peak {peak_gb():.2f} GB",
            flush=True,
        )
        del X_acc, y_acc, X_va0, y_va0, lgb_m, hgb_m, bld
        gc.collect()

    tune_res = {}
    for mname, trj in (("lgb", trajs_lgb), ("hgb", trajs_hgb), ("blend", trajs_bld)):
        t_out = tune_target(trj, wins, target)
        tune_res[mname] = t_out
        best_cf = max(t_out["cfgs"].items(), key=lambda kv: kv[1]["oof_pq"])
        print(f"  [{target}] b11 OOF {mname:5s}: best={best_cf[0]} {best_cf[1]}", flush=True)

    # Pick winning model type strictly by b11 OOF PQ
    def best_oof(mname: str) -> float:
        return max(v["oof_pq"] for v in tune_res[mname]["cfgs"].values())

    win_mtype = max(("lgb", "hgb", "blend"), key=best_oof)
    win_cfgs = tune_res[win_mtype]["cfgs"]
    print(f"  [{target}] OOF winner model_type={win_mtype} (oof={best_oof(win_mtype):.4f})", flush=True)

    # Refit final model on ALL b11 using median best_iteration from OOF folds
    tf = time.time()
    med_bi = int(np.clip(np.median(best_iters), 100, 800))
    all_idx = list(range(len(wins)))
    X_all, y_all = stack(all_idx, d0)
    cur_pred = None
    final_lgb = None
    for it in range(n_iters):
        if it > 0:
            di = [collect_dagger_v2([w], cur_pred, target, tc["tau_roll"]) for w in wins]
            Xi = np.vstack([x for x, y in di if len(y)]) if any(len(y) for _, y in di) else np.zeros((0, N_FEAT), dtype=np.float32)
            yi = np.concatenate([y for _, y in di if len(y)]) if any(len(y) for _, y in di) else np.zeros(0, dtype=np.float32)
            if len(yi) > 0:
                X_all = np.vstack([X_all, Xi])
                y_all = np.concatenate([y_all, yi])
            del di, Xi, yi
        final_lgb = fit_lgb(X_all, y_all, n_estimators=med_bi, seed=7 + 100 * it)
        cur_pred = final_lgb.predict
    final_hgb = fit_hgb(X_all, y_all, max_iter=500, seed=17)
    print(f"  [{target}] final fitted on {len(y_all)} rows (lgb n_est={med_bi}, hgb it={final_hgb.n_iter_}, {time.time()-tf:.0f}s)", flush=True)

    imp = final_lgb.booster_.feature_importance(importance_type="gain")
    imp = imp / max(1e-9, imp.sum())
    top20 = [(n, round(float(v), 4)) for n, v in sorted(zip(FEATURE_NAMES, imp.tolist()), key=lambda t: -t[1])[:20]]
    print(f"  [{target}] top-12 gain: {top20[:12]}", flush=True)

    del d0, X_all, y_all, trajs_lgb, trajs_hgb, trajs_bld
    gc.collect()

    w_use = 1.0 if win_mtype == "lgb" else (0.0 if win_mtype == "hgb" else w_lgb)
    return {
        "target": target,
        "win_mtype": win_mtype,
        "w_lgb": w_use,
        "final_lgb": final_lgb,
        "final_hgb": final_hgb,
        "final_pred_obj": BlendPredictor(final_lgb, final_hgb, w_lgb=w_use),
        "best_iters": best_iters,
        "tuning": {k: v["cfgs"] for k, v in tune_res.items()},
        "tuning_grids": tune_res[win_mtype],
        "cfgs": win_cfgs,
        "top20_importance": top20,
        "minutes": round((time.time() - t_b) / 60.0, 1),
    }


def evaluate_dev280_v2(branches: dict[str, dict[str, Any]], limit: int) -> dict[str, Any]:
    pdir = POOL_ROOT / "dev280"
    dev, meta = well_meta("dev280")
    rows = {str(r.id): r for r in dev.itertuples(index=False)}
    wids = list_wids(pdir, limit)

    cfg_keys: list[tuple[str, str, str, dict[str, Any]]] = []
    for tname, br in branches.items():
        for nm, cf in br["cfgs"].items():
            cfg_keys.append((f"{tname}_{br['win_mtype']}_{nm}", tname, nm, cf))

    names = ["C1_A1_inharness"] + [k[0] for k in cfg_keys] + ["ORACLE_C1", "ORACLE_S2C", "ORACLE_C1uS2C"]
    recs: dict[str, list] = {n: [] for n in names}
    geo = {n: {"n": 0.0, "dx": 0.0, "n48": 0.0} for n in names}
    t0 = time.time()
    for wi, wid in enumerate(wids):
        pool = load_pool_v2(pdir / f"{wid}.pkl", keep_parts=True)
        meta[wid]["mode"], meta[wid]["W"] = pool["mode"], pool["W"]
        r = rows[wid]
        zone = _parse_zone(r.zone)
        Gall = _Parts(_parse_curves(r.curves, ValueError, wid))
        for k, win in sorted(pool["wins"].items()):
            zc = zone.copy()
            zc[:, 1] = np.maximum(zc[:, 1], win["y0"])
            zc[:, 3] = np.minimum(zc[:, 3], win["y1"])
            zc = zc[zc[:, 3] > zc[:, 1]]
            Gw = Gall.window(zc)
            trajs = {
                tname: TrajV2(win, br["final_pred_obj"].predict, target_cfg(tname)["stop_floor"])
                for tname, br in branches.items()
            }
            sels = {"C1_A1_inharness": [j for j, c in enumerate(win["cands"]) if c["a1_sel"]]}
            for full_nm, tname, _, cf in cfg_keys:
                if cf["mode"] == "1p":
                    fn = lambda n, t=cf["tau"]: t  # noqa: E731
                else:
                    fn = lambda n, a=cf["tau0"], b=cf["tau1"]: a + b / (n + 1.0)  # noqa: E731
                sels[full_nm] = trajs[tname].select(fn, cf["bp"], cf.get("tau_prune"))
            src = win["src"]
            for nm, mask in (("ORACLE_C1", src == 1), ("ORACLE_S2C", src == 0), ("ORACLE_C1uS2C", np.ones(len(src), bool))):
                sels[nm] = oracle_pq(win["F"], win["n_gt"], [int(i) for i in np.nonzero(mask)[0]])[1]
            for nm, S in sels.items():
                recs[nm].append(win_record(win, S, wid, int(k)))
                geom_stats(win, S, Gw, zc, geo[nm])
        del pool
        if (wi + 1) % 40 == 0:
            print(f"  dev280 eval {wi+1}/{len(wids)} ({time.time()-t0:.0f}s) peak {peak_gb():.2f} GB", flush=True)

    ref = json.loads(C1_REF_REPORT.read_text())["stages"]["C1_A1_S4_UpgradedRanker"]["per_well_pq"]
    ref = {str(k): float(v) for k, v in ref.items()}
    v1_overall = None
    if DAGGER_V1_REPORT.exists():
        v1_overall = json.loads(DAGGER_V1_REPORT.read_text())["dev280"]["1p_noBP"]["overall"]

    out: dict[str, Any] = {}
    for nm in names:
        ag = aggregate(recs[nm], meta)
        ag.update(finish_geom(geo[nm]))
        pw = ag.pop("per_well_pq")
        ag["vs_C1_A1_0.8069_bootstrap"] = paired_bootstrap(ref, {w: float(v) for w, v in pw.items()}, wids, seed=SEED)
        if v1_overall is not None:
            ag["delta_vs_dagger_v1_0.8456"] = round(float(ag["overall"] - v1_overall), 4)
        out[nm] = ag
        print(
            f"[dev280] {nm:24s} ov={ag['overall']} tw={ag['test_weighted']['test_actual_1000']} "
            f"gt12={ag['by_crowding']['gt_1_2']['pq']} gt35={ag['by_crowding']['gt_3_5']['pq']} gt6p={ag['by_crowding']['gt_6p']['pq']} "
            f"spur={ag['spur_per_win']} miss={ag['miss_per_win']} mF1={ag['mean_matched_F1']}",
            flush=True,
        )
    return out


def sanity_features(limit: int = 2) -> None:
    pdir = POOL_ROOT / "b11"
    wids = list_wids(pdir, limit)
    wins = load_windows_v2(pdir, wids)
    xs = []
    t0 = time.time()
    for w in wins:
        if len(w["cands"]) < 2:
            continue
        S = [0]
        rem = list(range(1, len(w["cands"])))
        xs.append(feat_matrix_v2(w, S, rem))
    X = np.vstack(xs)
    dt = time.time() - t0
    print(f"[sanity] {len(wins)} wins, {X.shape[0]} rows, {X.shape[1]} cols in {dt:.2f}s, peak {peak_gb():.2f} GB")
    for j, nm in enumerate(FEATURE_NAMES):
        col = X[:, j]
        fin = np.isfinite(col)
        nan_p = 100.0 * (1.0 - fin.mean())
        if fin.any():
            vals = col[fin]
            print(f"  {j:2d} {nm:24s} nan={nan_p:5.1f}% nz={100.0*np.mean(vals!=0):5.1f}% min={vals.min():.3f} mean={vals.mean():.3f} max={vals.max():.3f}")
        else:
            print(f"  {j:2d} {nm:24s} ALL NAN")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["sanity", "train"], default="train")
    ap.add_argument("--targets", default="dA,dPQ", help="comma-separated subset of dA,dPQ")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--w-lgb", type=float, default=0.65)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    if a.phase == "sanity":
        sanity_features(limit=max(2, a.limit))
        return

    t_all = time.time()
    pdir_b = POOL_ROOT / "b11"
    b11_wids = list_wids(pdir_b, a.limit)
    assert set(b11_wids).isdisjoint(_load_excluded_b11_wells(DEFAULT_B11_EXCLUDE)), "b11_eval80 leak!"
    wins = load_windows_v2(pdir_b, b11_wids)
    wid_arr = np.array([w["wid"] for w in wins])
    print(f"b11 loaded: {len(b11_wids)} wells, {len(wins)} windows, {N_FEAT} features, peak {peak_gb():.2f} GB", flush=True)

    # Check key dynamic features are non-zero when S=[0]
    probe = [feat_matrix_v2(w, [0], list(range(1, len(w["cands"])))) for w in wins[:20] if len(w["cands"]) > 1]
    if probe:
        Xp = np.vstack(probe)
        for nm in ("max_f1_to_S", "union_cov_frac_4", "union_cov_frac_6", "c1_r2_prob", "ann", "cycle_consistency", "best_s2c_f1", "best_c1_f1"):
            j = FEATURE_NAMES.index(nm)
            col = Xp[:, j]
            fin = col[np.isfinite(col)]
            print(f"  probe {nm:20s}: fin={100*np.isfinite(col).mean():5.1f}% nz={100*(fin!=0).mean() if fin.size else 0:5.1f}% mean={fin.mean() if fin.size else float('nan'):.4f}", flush=True)

    targets = [t.strip() for t in a.targets.split(",") if t.strip()]
    branches: dict[str, dict[str, Any]] = {}
    for tname in targets:
        branches[tname] = train_branch(wins, wid_arr, b11_wids, tname, a.folds, a.iters, a.w_lgb)

    del wins
    gc.collect()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    save_obj = {
        "features": FEATURE_NAMES,
        "branches": {
            tname: {
                "win_mtype": br["win_mtype"],
                "w_lgb": br["w_lgb"],
                "final_lgb": br["final_lgb"],
                "final_hgb": br["final_hgb"],
                "cfgs": br["cfgs"],
                "best_iters": br["best_iters"],
            }
            for tname, br in branches.items()
        },
    }
    with open(OUT_ROOT / "models.pkl.tmp", "wb") as f:
        pickle.dump(save_obj, f)
    os.replace(OUT_ROOT / "models.pkl.tmp", OUT_ROOT / "models.pkl")

    dev_res = evaluate_dev280_v2(branches, a.limit)
    report = {
        "b11_wells": len(b11_wids),
        "n_features": N_FEAT,
        "features": FEATURE_NAMES,
        "n_iters": a.iters,
        "branches": {
            tname: {
                "win_mtype": br["win_mtype"],
                "w_lgb": br["w_lgb"],
                "best_iters": br["best_iters"],
                "tuning": br["tuning"],
                "cfgs": br["cfgs"],
                "top20_importance": br["top20_importance"],
                "minutes": br["minutes"],
            }
            for tname, br in branches.items()
        },
        "dev280": dev_res,
        "peak_rss_gb": round(peak_gb(), 2),
        "total_minutes": round((time.time() - t_all) / 60.0, 1),
    }
    (OUT_ROOT / "report.json.tmp").write_text(json.dumps(report, indent=1))
    os.replace(OUT_ROOT / "report.json.tmp", OUT_ROOT / "report.json")
    print(f"\nDONE! Saved {OUT_ROOT}/report.json & models.pkl | peak RSS {peak_gb():.2f} GB | {report['total_minutes']} min", flush=True)


if __name__ == "__main__":
    main()
