"""Unit tests for C1 Fusion Ranker (features, Expected-PQ selection, fit/infer parity)."""
import numpy as np

from src.c1_fusion_ranker import (
    C1_FUSION_FEATURE_NAMES,
    C1WindowRanker2Round,
    add_c1_fusion_features,
    select_expected_pq_indices,
)
from src.phase4_linker_ranker import R1_FEATURE_NAMES


def _mk_cand(x_off: float, tag: str, y_r1: float, f_vec: list[float], fg: float = 0.8, m2: float = 0.05) -> dict:
    ys = np.linspace(100.0, 900.0, 41, dtype=np.float32)
    xs = np.full_like(ys, x_off)
    pts = np.column_stack([xs, ys])
    feat_r1 = np.zeros(len(R1_FEATURE_NAMES), dtype=np.float32)
    feat_r1[0] = 800.0
    feat_r1[20] = 0.8
    feat_r1[23] = 0.9
    return {
        "parts": [pts],
        "pts_sampled": pts,
        "feat_r1": feat_r1,
        "y_r1": float(y_r1),
        "f_vec": np.asarray(f_vec, dtype=np.float32),
        "source_tag": tag,
        "win_mean_conf": 0.8,
        "win_mean_iz": 0.9,
        "win_mean_m2": m2,
        "mean_in_zone": 0.9,
        "mean_mult2": m2,
        "pts_m2": np.full(len(pts), m2, dtype=np.float32),
        "df_meta": {
            "df_fg_mean": fg,
            "df_fg_p10": fg * 0.7,
            "df_m2_mean": m2,
            "df_m2_frac": 0.0,
            "df_views_agree": 2.0,
            "df_is_twin": 0.0,
        },
    }


def test_c1_features_and_fit_infer_parity():
    recs = []
    for w_i in range(6):
        wid = f"w{w_i}"
        cands = [
            _mk_cand(200.0, "df_main", 0.92, [0.95, 0.0]),
            _mk_cand(200.5, "df2_main", 0.90, [0.93, 0.0]),
            _mk_cand(200.2, "c4b_c10", 0.88, [0.91, 0.0]),
            _mk_cand(500.0, "df2_main", 0.85, [0.0, 0.90]),
            _mk_cand(800.0, "df_alt", 0.05, [0.0, 0.0], fg=0.35),
        ]
        recs.append({"well_id": wid, "k": 0, "n_gt": 2, "cands": cands})

    add_c1_fusion_features(recs)
    ff = recs[0]["cands"][0]["fusion_features"]
    assert ff.shape == (len(C1_FUSION_FEATURE_NAMES),)
    # All 3 families agree on x=200
    assert ff[11] == 3.0  # n_agreeing_families
    assert ff[6] > 0.9 and ff[7] > 0.9 and ff[8] > 0.9

    ranker = C1WindowRanker2Round(seed=42, use_fusion_in_r1=True, use_dup_clusters=True, use_hgb_ensemble=True)
    oof_r2, oof_ngt = ranker.fit_oof(recs, n_splits=3)
    assert len(oof_r2) == 30
    assert len(oof_ngt) == 6
    ranker.set_single_thread_inference()

    c_ord, r1, r2, ngt = ranker.score_window_candidates(recs[0]["cands"])
    assert len(c_ord) == 5
    assert 0.5 <= ngt <= 40.0
    sel = select_expected_pq_indices(
        c_ord, r1.tolist(), r2.tolist(), est_ngt=ngt, tau_first=0.14, tau_win=0.25, alpha_pq=0.65, dup_nms_thr=0.85
    )
    assert len(sel) >= 1
