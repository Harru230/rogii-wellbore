"""C1 Multi-Stream Fusion Ranker: DF v1 + DF v2 (POOL_P4) + C4b, LGBM+HistGBDT Ensemble & Expected-PQ Selection.

Key upgrades over `WindowRanker2Round` (v1):
  1. `C1_FUSION_FEATURE_NAMES` (22 features): per-family cross-stream IoU (`df_v1`, `df_v2`, `c4b_c10`, `c4b_ens`),
     independent family agreement count (`1..3`), and window-level anti-spurious features (relative arc/conf/in_zone,
     family count ratios) fed into BOTH Round 1 and Round 2.
  2. `use_dup_clusters=True` in Round 2 (6 duplicate-cluster competition features) + 4 extra window/prior-kept context features.
  3. Diverse commercial-clean GBDT ensemble (`LightGBM` [MIT] + `HistGradientBoostingRegressor` [BSD-3-Clause]) in R1, R2,
     and a dedicated 5-fold OOF `WindowNgtRegressor` predicting expected `N_gt` per window.
  4. Expected-PQ subset selection (Invariant I6): chooses the candidate subset maximizing
     `E[PQ(S)] = sum(r2_i) / (0.5 * (N_gt_hat + |S|))` with optional non-twin duplicate suppression.
  5. Shared feature extraction & prediction path for 100% `b11 OOF == dev280 eval == Kaggle sub` parity.
"""
from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from src.denseflux_fusion import (
    DF2_ALT_TAG,
    DF2_MAIN_TAG,
    DF2_TWIN_TAG,
    DF_ALT_TAG,
    DF_MAIN_TAG,
    DF_TWIN_TAG,
)
from src.phase4_linker_ranker import (
    R1_FEATURE_NAMES,
    R2_CLUSTER_FEATURE_NAMES,
    R2_FEATURE_NAMES,
    SOURCE_TAG_TO_CODE,
    TAU,
    _build_r2_features_and_prior_kept,
    _greedy_best_match_score,
)

C1_FUSION_FEATURE_NAMES: tuple[str, ...] = (
    "df_fg_mean",
    "df_fg_p10",
    "df_m2_mean",
    "df_m2_frac",
    "df_views_agree",
    "df_is_twin",
    "iou_with_df_v1",
    "iou_with_df_v2",
    "iou_with_c4b_c10",
    "iou_with_c4b_ens",
    "n_agreeing_streams",
    "n_agreeing_families",
    "cand_source_code",
    "win_n_cands_total",
    "win_n_df1_main",
    "win_n_df2_main",
    "win_n_c4b_c10",
    "win_df_to_c4b_ratio",
    "win_frac_multi_family",
    "cand_arc_rel_to_win_max",
    "cand_conf_rel_to_win_top",
    "cand_iz_rel_to_win_top",
)

C1_R2_CTX_FEATURE_NAMES: tuple[str, ...] = (
    "win_sum_r1",
    "win_cnt_r1_ge45",
    "cand_r1_ratio_to_top",
    "n_prior_kept",
)

_FAMILY_MAP: dict[str, str] = {
    DF_MAIN_TAG: "df_v1",
    DF_ALT_TAG: "df_v1",
    DF_TWIN_TAG: "df_v1",
    DF2_MAIN_TAG: "df_v2",
    DF2_ALT_TAG: "df_v2",
    DF2_TWIN_TAG: "df_v2",
    "c4b_c10": "c4b",
    "c4b_ens": "c4b",
    "mcf_k2": "mcf",
}


def _stream_bucket(tag: str) -> str:
    if tag in (DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG):
        return "df_v1"
    if tag in (DF2_MAIN_TAG, DF2_ALT_TAG, DF2_TWIN_TAG):
        return "df_v2"
    if tag == "c4b_c10":
        return "c4b_c10"
    if tag == "c4b_ens":
        return "c4b_ens"
    return tag


def add_c1_fusion_features(
    records: Sequence[dict[str, Any]],
    *,
    tracks: Sequence[dict[str, Any]] | None = None,
    tau: float = 2.5,
    agree_iou: float = 0.55,
) -> None:
    """Attach 22-dim `fusion_features` (`C1_FUSION_FEATURE_NAMES`) to every candidate in every window."""
    reach = float(tau) + 1e-6
    for wr in records:
        cands = list(wr.get("cands", []))
        n = len(cands)
        if n == 0:
            continue

        tags = [str(c.get("source_tag") or "mcf_k2") for c in cands]
        streams = [_stream_bucket(t) for t in tags]
        fams = [_FAMILY_MAP.get(t, "other") for t in tags]

        pts_list = [np.asarray(c.get("pts_sampled", np.zeros((0, 2))), dtype=np.float64)[::4] for c in cands]
        trees: list[cKDTree | None] = []
        bboxes: list[tuple[float, float, float, float] | None] = []
        for pts in pts_list:
            if len(pts) == 0:
                trees.append(None)
                bboxes.append(None)
            else:
                trees.append(cKDTree(pts, balanced_tree=False, compact_nodes=False))
                lo = pts.min(axis=0)
                hi = pts.max(axis=0)
                bboxes.append((float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])))

        iou_mat = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            iou_mat[i, i] = 1.0
            bi, ti = bboxes[i], trees[i]
            if bi is None or ti is None:
                continue
            pi = pts_list[i]
            for j in range(i + 1, n):
                bj, tj = bboxes[j], trees[j]
                if bj is None or tj is None:
                    continue
                if (
                    bi[0] > bj[2] + reach
                    or bi[2] < bj[0] - reach
                    or bi[1] > bj[3] + reach
                    or bi[3] < bj[1] - reach
                ):
                    continue
                d_ij, _ = tj.query(pi, distance_upper_bound=reach)
                c_ij = float(np.isfinite(d_ij).mean())
                if c_ij <= 0.0:
                    continue
                d_ji, _ = ti.query(pts_list[j], distance_upper_bound=reach)
                v = float(min(c_ij, float(np.isfinite(d_ji).mean())))
                iou_mat[i, j] = iou_mat[j, i] = v

        df1_idx = [i for i, t in enumerate(tags) if t == DF_MAIN_TAG]
        df2_idx = [i for i, t in enumerate(tags) if t == DF2_MAIN_TAG]
        c10_idx = [i for i, t in enumerate(tags) if t == "c4b_c10"]
        ens_idx = [i for i, t in enumerate(tags) if t == "c4b_ens"]

        n_df1_main = float(len(df1_idx))
        n_df2_main = float(len(df2_idx))
        n_c4b_c10 = float(len(c10_idx))
        df_to_c4b = (n_df1_main + n_df2_main) / max(1.0, 2.0 * n_c4b_c10)

        # Per-candidate agreement counts
        n_ag_streams = np.zeros(n, dtype=np.float32)
        n_ag_fams = np.zeros(n, dtype=np.float32)
        for i in range(n):
            st_set = {streams[i]}
            fm_set = {fams[i]}
            for j in range(n):
                if j != i and float(iou_mat[i, j]) >= float(agree_iou):
                    st_set.add(streams[j])
                    fm_set.add(fams[j])
            n_ag_streams[i] = float(len(st_set))
            n_ag_fams[i] = float(len(fm_set))

        win_frac_mf = float((n_ag_fams >= 2.0).mean())

        arcs = np.asarray([float(c["feat_r1"][0]) for c in cands], dtype=np.float32)
        confs = np.asarray([float(c.get("win_mean_conf", c["feat_r1"][20])) for c in cands], dtype=np.float32)
        izs = np.asarray([float(c.get("win_mean_iz", c["feat_r1"][23])) for c in cands], dtype=np.float32)
        max_arc = max(100.0, float(arcs.max()))
        max_conf = max(0.05, float(confs.max()))
        max_iz = max(0.05, float(izs.max()))

        for i, cand in enumerate(cands):
            meta = cand.get("df_meta")
            if meta is None and tracks is not None:
                t_idx = cand.get("track_idx")
                if t_idx is not None and 0 <= int(t_idx) < len(tracks):
                    meta = tracks[int(t_idx)].get("df_meta")
            meta = meta or {}

            iou_df1 = float(max((iou_mat[i, j] for j in df1_idx), default=0.0))
            iou_df2 = float(max((iou_mat[i, j] for j in df2_idx), default=0.0))
            iou_c10 = float(max((iou_mat[i, j] for j in c10_idx), default=0.0))
            iou_ens = float(max((iou_mat[i, j] for j in ens_idx), default=0.0))

            cand["fusion_features"] = np.asarray(
                [
                    float(meta.get("df_fg_mean", 0.0)),
                    float(meta.get("df_fg_p10", 0.0)),
                    float(meta.get("df_m2_mean", 0.0)),
                    float(meta.get("df_m2_frac", 0.0)),
                    float(meta.get("df_views_agree", 0.0)),
                    float(meta.get("df_is_twin", 0.0)),
                    iou_df1,
                    iou_df2,
                    iou_c10,
                    iou_ens,
                    float(n_ag_streams[i]),
                    float(n_ag_fams[i]),
                    float(SOURCE_TAG_TO_CODE.get(tags[i], 4.0)),
                    float(n),
                    n_df1_main,
                    n_df2_main,
                    n_c4b_c10,
                    float(df_to_c4b),
                    win_frac_mf,
                    float(arcs[i] / max_arc),
                    float(confs[i] / max_conf),
                    float(izs[i] / max_iz),
                ],
                dtype=np.float32,
            )


def _make_lgbm_reg(seed: int, n_samples: int, *, n_estimators: int = 340, lr: float = 0.04) -> Any:
    from lightgbm import LGBMRegressor

    min_child = min(28, max(4, int(n_samples) // 16))
    n_jobs = min(4, max(1, os.cpu_count() or 1))
    return LGBMRegressor(
        n_estimators=int(n_estimators),
        learning_rate=float(lr),
        num_leaves=31,
        min_child_samples=min_child,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=int(seed),
        n_jobs=n_jobs,
        verbose=-1,
    )


def _make_hgb_reg(seed: int, n_samples: int, *, max_iter: int = 280, lr: float = 0.045) -> Any:
    min_leaf = min(28, max(4, int(n_samples) // 16))
    return HistGradientBoostingRegressor(
        max_iter=int(max_iter),
        learning_rate=float(lr),
        max_leaf_nodes=31,
        min_samples_leaf=min_leaf,
        l2_regularization=5.0,
        max_features=0.75,
        random_state=int(seed),
    )


def _predict_single(model: Any, X: np.ndarray, *, clip_hi: float = 1.0) -> np.ndarray:
    if len(X) == 0:
        return np.zeros(0, dtype=np.float32)
    if isinstance(model, tuple) and model[0] == "const":
        return np.full(len(X), float(model[1]), dtype=np.float32)
    if hasattr(model, "booster_"):
        raw = model.booster_.predict(X)
    else:
        raw = model.predict(X)
    return np.clip(raw, 0.0, float(clip_hi)).astype(np.float32)


def _predict_ensemble(models: Sequence[tuple[Any, Any]], X: np.ndarray, w_lgb: float = 0.60, clip_hi: float = 1.0) -> np.ndarray:
    if len(X) == 0:
        return np.zeros(0, dtype=np.float32)
    if not models:
        return np.ones(len(X), dtype=np.float32)
    preds = []
    for m_lgb, m_hgb in models:
        p1 = _predict_single(m_lgb, X, clip_hi=clip_hi)
        if m_hgb is not None:
            p2 = _predict_single(m_hgb, X, clip_hi=clip_hi)
            preds.append(float(w_lgb) * p1 + (1.0 - float(w_lgb)) * p2)
        else:
            preds.append(p1)
    return np.mean(preds, axis=0).astype(np.float32)


def _build_r1_matrix_for_cands(
    cands: Sequence[dict[str, Any]],
    use_fusion_in_r1: bool,
    n_extra_features: int = len(C1_FUSION_FEATURE_NAMES),
) -> np.ndarray:
    if not cands:
        n_f = len(R1_FEATURE_NAMES) + (int(n_extra_features) if use_fusion_in_r1 else 0)
        return np.zeros((0, n_f), dtype=np.float32)
    rows = []
    n_ff = int(n_extra_features)
    for c in cands:
        base = np.asarray(c["feat_r1"], dtype=np.float32).reshape(-1)
        if use_fusion_in_r1 and n_ff > 0:
            ff = c.get("fusion_features")
            if ff is None:
                ff_arr = np.zeros(n_ff, dtype=np.float32)
            else:
                a = np.asarray(ff, dtype=np.float32).reshape(-1)
                if len(a) >= n_ff:
                    ff_arr = a[:n_ff]
                else:
                    ff_arr = np.pad(a, (0, n_ff - len(a)))
            rows.append(np.concatenate([base, ff_arr]))
        else:
            rows.append(base)
    return np.vstack(rows).astype(np.float32)


def _build_c1_r2_matrix(
    cands_ordered: list[dict[str, Any]],
    r1_scores: np.ndarray,
    *,
    use_dup_clusters: bool = True,
    extra_feature_names: tuple[str, ...] = C1_FUSION_FEATURE_NAMES,
) -> tuple[np.ndarray, list[list[int]]]:
    X2_base, prior_kept = _build_r2_features_and_prior_kept(
        cands_ordered,
        r1_scores,
        use_dup_clusters=use_dup_clusters,
        extra_feature_names=extra_feature_names,
    )
    m = len(cands_ordered)
    if m == 0:
        return np.zeros((0, X2_base.shape[1] + len(C1_R2_CTX_FEATURE_NAMES)), dtype=np.float32), prior_kept

    win_sum_r1 = float(np.sum(r1_scores))
    win_cnt_ge45 = float(np.sum(r1_scores >= 0.45))
    top_r1 = max(0.05, float(r1_scores[0]))

    ctx = np.empty((m, len(C1_R2_CTX_FEATURE_NAMES)), dtype=np.float32)
    for rk in range(m):
        ctx[rk, 0] = win_sum_r1
        ctx[rk, 1] = win_cnt_ge45
        ctx[rk, 2] = float(r1_scores[rk]) / top_r1
        ctx[rk, 3] = float(len(prior_kept[rk]))
    return np.hstack([X2_base, ctx]).astype(np.float32), prior_kept


def _build_window_ngt_features(cands_ord: Sequence[dict[str, Any]], r1_ord: np.ndarray, r2_ord: np.ndarray) -> np.ndarray:
    """14 label-free window-level summary features predicting expected `N_gt` in one scoring window."""
    m = len(cands_ord)
    if m == 0:
        return np.zeros(14, dtype=np.float32)
    ff0 = cands_ord[0].get("fusion_features")
    if ff0 is not None and len(ff0) >= 19:
        n_df1 = float(ff0[14])
        n_df2 = float(ff0[15])
        n_c10 = float(ff0[16])
        frac_mf = float(ff0[18])
    else:
        n_df1 = n_df2 = n_c10 = frac_mf = 0.0
    iz_vals = np.asarray([float(c.get("win_mean_iz", c["feat_r1"][23])) for c in cands_ord], dtype=np.float32)
    return np.asarray(
        [
            float(m),
            float(np.sum(r1_ord)),
            float(np.sum(r2_ord)),
            float(np.sum(r1_ord >= 0.35)),
            float(np.sum(r1_ord >= 0.50)),
            float(np.sum(r2_ord >= 0.25)),
            float(np.sum(r2_ord >= 0.38)),
            float(np.max(r1_ord)),
            float(np.max(r2_ord)),
            float(np.mean(r1_ord[: min(3, m)])),
            n_df1,
            n_df2,
            n_c10,
            frac_mf * float(np.mean(iz_vals)),
        ],
        dtype=np.float32,
    )


def select_expected_pq_indices(
    cands_ord: Sequence[dict[str, Any]],
    r1_ord: Sequence[float],
    r2_ord: Sequence[float],
    *,
    est_ngt: float | None = None,
    tau_first: float = 0.14,
    tau_win: float = 0.28,
    alpha_pq: float = 0.65,
    sort_by_r2: bool = False,
    dup_nms_thr: float = 0.0,
    twin_m2_allow: float = 0.35,
) -> list[int]:
    """Expected-PQ subset selection (Invariant I6) with optional non-twin duplicate suppression.

    Exact marginal gain condition for `E[PQ(S)] = sum(r2_i) / (0.5 * (N_gt_hat + |S|))`:
        adding candidate `i` with marginal gain `d = r2_i` increases `E[PQ]` iff
        `d > sum_sel / (N_gt_hat + |S|)` (scaled by `alpha_pq` and floored by `tau_win`).
    """
    m = len(r2_ord)
    if m == 0:
        return []

    if sort_by_r2:
        order = sorted(range(m), key=lambda i: (-float(r2_ord[i]), -float(r1_ord[i]), i))
    else:
        order = list(range(m))

    if est_ngt is None or not np.isfinite(est_ngt):
        est_gt = max(1.0, float(sum(float(x) for x in r2_ord if float(x) >= 0.22)))
    else:
        est_gt = max(0.5, float(est_ngt))

    sel_idxs: list[int] = []
    sel_pts: list[np.ndarray] = []
    sel_trees: list[cKDTree] = []
    sum_sel = 0.0
    use_nms = float(dup_nms_thr) > 0.0

    for idx in order:
        sc2 = float(r2_ord[idx])
        n_sel = len(sel_idxs)
        if n_sel == 0:
            ok = sc2 >= float(tau_first)
        else:
            hurdle = max(float(tau_win), float(alpha_pq) * (sum_sel / (est_gt + float(n_sel))))
            ok = sc2 >= hurdle

        if not ok:
            continue

        # Optional non-twin geometric duplicate suppression across streams
        if use_nms and sel_trees:
            c = cands_ord[idx]
            ff = c.get("fusion_features")
            m2_val = float(ff[2]) if (ff is not None and len(ff) > 2) else float(c.get("win_mean_m2", 0.0))
            is_tw = float(ff[5]) if (ff is not None and len(ff) > 5) else 0.0
            if (is_tw < 0.5) and (m2_val < float(twin_m2_allow)):
                pts = np.asarray(c["pts_sampled"], dtype=np.float64)[::4]
                if len(pts) > 0:
                    tr = cKDTree(pts, balanced_tree=False, compact_nodes=False)
                    is_dup = False
                    for sp, st in zip(sel_pts, sel_trees):
                        d1, _ = st.query(pts, distance_upper_bound=TAU + 1e-6)
                        c1 = float(np.isfinite(d1).mean())
                        if c1 >= float(dup_nms_thr):
                            d2, _ = tr.query(sp, distance_upper_bound=TAU + 1e-6)
                            if min(c1, float(np.isfinite(d2).mean())) >= float(dup_nms_thr):
                                is_dup = True
                                break
                    if is_dup:
                        continue

        sel_idxs.append(idx)
        sum_sel += sc2
        if use_nms:
            pts = np.asarray(cands_ord[idx]["pts_sampled"], dtype=np.float64)[::4]
            if len(pts) > 0:
                sel_pts.append(pts)
                sel_trees.append(cKDTree(pts, balanced_tree=False, compact_nodes=False))

    return sel_idxs


class C1WindowRanker2Round:
    """Upgraded 2-Round Ensemble Ranker (`LightGBM` + `HistGBDT`) + `WindowNgtRegressor`."""

    def __init__(
        self,
        *,
        seed: int = 2026,
        use_fusion_in_r1: bool = True,
        use_dup_clusters: bool = True,
        use_hgb_ensemble: bool = True,
        w_lgb: float = 0.60,
        extra_feature_names: tuple[str, ...] = C1_FUSION_FEATURE_NAMES,
    ):
        self.seed = int(seed)
        self.use_fusion_in_r1 = bool(use_fusion_in_r1)
        self.use_dup_clusters = bool(use_dup_clusters)
        self.use_hgb_ensemble = bool(use_hgb_ensemble)
        self.w_lgb = float(w_lgb)
        self.extra_feature_names = tuple(str(n) for n in extra_feature_names)
        self.r1_models: list[tuple[Any, Any]] = []
        self.r2_models: list[tuple[Any, Any]] = []
        self.ngt_models: list[tuple[Any, Any]] = []

    def _fit_pair(self, X_tr: np.ndarray, y_tr: np.ndarray, seed: int, *, n_est: int = 340, lr: float = 0.04) -> tuple[Any, Any]:
        if float(np.std(y_tr)) < 1e-8:
            return (("const", float(np.mean(y_tr))), None)
        m1 = _make_lgbm_reg(seed, len(y_tr), n_estimators=n_est, lr=lr)
        m1.fit(X_tr, y_tr)
        m2 = None
        if self.use_hgb_ensemble:
            m2 = _make_hgb_reg(seed + 777, len(y_tr), max_iter=max(120, n_est - 60), lr=lr + 0.005)
            m2.fit(X_tr, y_tr)
        return (m1, m2)

    def fit_oof(self, well_win_records: list[dict[str, Any]], n_splits: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Fit 5-fold well-grouped R1, R2, and WindowNgt ensembles; return `(oof_r2, oof_ngt_per_window)`."""
        if not well_win_records:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

        all_cands = [c for wr in well_win_records for c in wr["cands"]]
        if not all_cands:
            return np.zeros(0, dtype=np.float32), np.zeros(len(well_win_records), dtype=np.float32)

        X1 = _build_r1_matrix_for_cands(all_cands, self.use_fusion_in_r1, len(self.extra_feature_names))
        y1 = np.asarray([c["y_r1"] for c in all_cands], dtype=np.float32)
        g1 = np.asarray([wr["well_id"] for wr in well_win_records for _ in wr["cands"]])

        uniq_w = np.unique(g1)
        k = min(int(n_splits), len(uniq_w))
        self.r1_models = []
        oof_r1 = np.zeros(len(X1), dtype=np.float32)

        if k < 2:
            pair = self._fit_pair(X1, y1, self.seed)
            self.r1_models.append(pair)
            oof_r1 = _predict_ensemble([pair], X1, w_lgb=self.w_lgb)
        else:
            gkf = GroupKFold(n_splits=k)
            for fold, (tr_idx, va_idx) in enumerate(gkf.split(X1, y1, g1)):
                pair = self._fit_pair(X1[tr_idx], y1[tr_idx], self.seed + fold)
                self.r1_models.append(pair)
                oof_r1[va_idx] = _predict_ensemble([pair], X1[va_idx], w_lgb=self.w_lgb)

        # Build Round-2 features & GT marginal Hungarian delta strictly from OOF R1 order
        offset = 0
        X2_blocks: list[np.ndarray] = []
        y2_list: list[float] = []
        g2_list: list[str] = []

        for wr in well_win_records:
            m = len(wr["cands"])
            scores_w = oof_r1[offset : offset + m]
            offset += m
            order = sorted(range(m), key=lambda idx: (-float(scores_w[idx]), idx))
            cands_ord = [wr["cands"][idx] for idx in order]
            scores_ord = scores_w[order]
            for idx_ord, cand_ord in enumerate(cands_ord):
                cand_ord["oof_r1"] = float(scores_ord[idx_ord])
            wr["_ord_cands"] = cands_ord

            X2_w, prior_kept = _build_c1_r2_matrix(
                cands_ord,
                scores_ord,
                use_dup_clusters=self.use_dup_clusters,
                extra_feature_names=self.extra_feature_names,
            )
            X2_blocks.append(X2_w)
            for rank, cand in enumerate(cands_ord):
                prior_f = [cands_ord[p]["f_vec"] for p in prior_kept[rank]]
                base_m = _greedy_best_match_score(np.vstack(prior_f)) if prior_f else 0.0
                new_m = _greedy_best_match_score(np.vstack(prior_f + [cand["f_vec"]]))
                dm = max(0.0, new_m - base_m)
                y2_list.append(dm)
                g2_list.append(wr["well_id"])
                cand["y_r2"] = dm

        X2 = np.vstack(X2_blocks).astype(np.float32)
        y2 = np.asarray(y2_list, dtype=np.float32)
        g2 = np.asarray(g2_list)

        self.r2_models = []
        oof_r2 = np.zeros(len(X2), dtype=np.float32)
        if k < 2:
            pair = self._fit_pair(X2, y2, self.seed + 100)
            self.r2_models.append(pair)
            oof_r2 = _predict_ensemble([pair], X2, w_lgb=self.w_lgb)
        else:
            gkf2 = GroupKFold(n_splits=k)
            for fold, (tr_idx, va_idx) in enumerate(gkf2.split(X2, y2, g2)):
                pair = self._fit_pair(X2[tr_idx], y2[tr_idx], self.seed + 100 + fold)
                self.r2_models.append(pair)
                oof_r2[va_idx] = _predict_ensemble([pair], X2[va_idx], w_lgb=self.w_lgb)

        # Attach oof_r2 & fit 5-fold OOF WindowNgtRegressor
        off = 0
        Xw_list: list[np.ndarray] = []
        yw_list: list[float] = []
        gw_list: list[str] = []
        for wr in well_win_records:
            cands_ord = wr.get("_ord_cands", [])
            m = len(cands_ord)
            r2_w = oof_r2[off : off + m]
            off += m
            r1_w = np.asarray([float(c.get("oof_r1", 0.0)) for c in cands_ord], dtype=np.float32)
            for idx_c, c in enumerate(cands_ord):
                c["oof_r2"] = float(r2_w[idx_c])
            Xw_list.append(_build_window_ngt_features(cands_ord, r1_w, r2_w))
            yw_list.append(float(wr["n_gt"]))
            gw_list.append(str(wr["well_id"]))

        Xw = np.vstack(Xw_list).astype(np.float32)
        yw = np.asarray(yw_list, dtype=np.float32)
        gw = np.asarray(gw_list)

        self.ngt_models = []
        oof_ngt = np.zeros(len(Xw), dtype=np.float32)
        if k < 2:
            pair = self._fit_pair(Xw, yw, self.seed + 200, n_est=180, lr=0.05)
            self.ngt_models.append(pair)
            oof_ngt = np.clip(_predict_ensemble([pair], Xw, w_lgb=self.w_lgb, clip_hi=40.0), 0.5, 40.0)
        else:
            gkfw = GroupKFold(n_splits=k)
            for fold, (tr_idx, va_idx) in enumerate(gkfw.split(Xw, yw, gw)):
                pair = self._fit_pair(Xw[tr_idx], yw[tr_idx], self.seed + 200 + fold, n_est=180, lr=0.05)
                self.ngt_models.append(pair)
                oof_ngt[va_idx] = np.clip(
                    _predict_ensemble([pair], Xw[va_idx], w_lgb=self.w_lgb, clip_hi=40.0), 0.5, 40.0
                )

        for wr, ngt in zip(well_win_records, oof_ngt.tolist()):
            wr["_oof_ngt"] = float(ngt)

        return oof_r2, oof_ngt

    def set_single_thread_inference(self) -> None:
        for pair in self.r1_models + self.r2_models + self.ngt_models:
            for m in pair:
                if m is not None and hasattr(m, "n_jobs"):
                    m.n_jobs = 1

    def score_well_windows_batched(
        self,
        records: Sequence[dict[str, Any]],
    ) -> list[tuple[int, list[dict[str, Any]], np.ndarray, np.ndarray, float]]:
        """Score ALL windows of one well with 1 batched `predict()` call per stage (30-60x faster for HistGBDT!)."""
        valid_wrs = [wr for wr in records if wr.get("cands")]
        if not valid_wrs:
            return []

        # 1) Batched R1 across all windows of this well
        cands_flat = [c for wr in valid_wrs for c in wr["cands"]]
        X1_all = _build_r1_matrix_for_cands(cands_flat, self.use_fusion_in_r1, len(self.extra_feature_names))
        r1_all = _predict_ensemble(self.r1_models, X1_all, w_lgb=self.w_lgb)

        # 2) Build R2 matrices per window, then 1 batched R2 predict across the entire well
        off = 0
        ord_per_win: list[tuple[int, list[dict[str, Any]], np.ndarray]] = []
        X2_blocks: list[np.ndarray] = []
        for wr in valid_wrs:
            cands = list(wr["cands"])
            m = len(cands)
            r1_w = r1_all[off : off + m]
            off += m
            order = sorted(range(m), key=lambda i: (-float(r1_w[i]), i))
            cands_ord = [cands[i] for i in order]
            scores_ord = r1_w[order]
            built_trees = []
            for c in cands_ord:
                if c.get("tree") is None:
                    c["tree"] = cKDTree(c["pts_sampled"], balanced_tree=False, compact_nodes=False)
                    built_trees.append(c)
            try:
                X2_w, _ = _build_c1_r2_matrix(
                    cands_ord,
                    scores_ord,
                    use_dup_clusters=self.use_dup_clusters,
                    extra_feature_names=self.extra_feature_names,
                )
            finally:
                for c in built_trees:
                    c.pop("tree", None)
            ord_per_win.append((int(wr["k"]), cands_ord, scores_ord))
            X2_blocks.append(X2_w)

        X2_all = np.vstack(X2_blocks).astype(np.float32)
        r2_all = _predict_ensemble(self.r2_models, X2_all, w_lgb=self.w_lgb)

        # 3) Batched WindowNgt predict across all windows of this well
        off2 = 0
        r2_per_win: list[np.ndarray] = []
        Xw_rows: list[np.ndarray] = []
        for _k, cands_ord, scores_ord in ord_per_win:
            m = len(cands_ord)
            r2_w = r2_all[off2 : off2 + m]
            off2 += m
            r2_per_win.append(r2_w)
            Xw_rows.append(_build_window_ngt_features(cands_ord, scores_ord, r2_w))

        Xw_all = np.vstack(Xw_rows).astype(np.float32)
        ngt_all = np.clip(_predict_ensemble(self.ngt_models, Xw_all, w_lgb=self.w_lgb, clip_hi=40.0), 0.5, 40.0)

        return [
            (k, cands_ord, scores_ord, r2_w, float(ngt_v))
            for (k, cands_ord, scores_ord), r2_w, ngt_v in zip(ord_per_win, r2_per_win, ngt_all.tolist())
        ]

    def score_window_candidates(
        self,
        cands: Sequence[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, float]:
        """Score one window's candidates identically for dev280 eval & Kaggle submission."""
        if not cands:
            return [], np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), 1.0
        built_trees = []
        for c in cands:
            if c.get("tree") is None:
                c["tree"] = cKDTree(c["pts_sampled"], balanced_tree=False, compact_nodes=False)
                built_trees.append(c)
        try:
            X1 = _build_r1_matrix_for_cands(cands, self.use_fusion_in_r1, len(self.extra_feature_names))
            r1 = _predict_ensemble(self.r1_models, X1, w_lgb=self.w_lgb)
            order = sorted(range(len(cands)), key=lambda i: (-float(r1[i]), i))
            cands_ord = [cands[i] for i in order]
            scores_ord = np.asarray([r1[i] for i in order], dtype=np.float32)
            X2, _ = _build_c1_r2_matrix(
                cands_ord,
                scores_ord,
                use_dup_clusters=self.use_dup_clusters,
                extra_feature_names=self.extra_feature_names,
            )
            r2 = _predict_ensemble(self.r2_models, X2, w_lgb=self.w_lgb)
            xw = _build_window_ngt_features(cands_ord, scores_ord, r2)[None, :]
            est_ngt = float(np.clip(_predict_ensemble(self.ngt_models, xw, w_lgb=self.w_lgb, clip_hi=40.0)[0], 0.5, 40.0))
            return cands_ord, scores_ord, r2, est_ngt
        finally:
            for c in built_trees:
                c.pop("tree", None)
