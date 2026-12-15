"""Unit tests for `src/denseflux_fusion.py` candidate pool, twin cloner, and fusion feature propagation."""
from __future__ import annotations

import numpy as np

from src.denseflux_fusion import (
    DF_FUSION_FEATURE_NAMES,
    DF_MAIN_TAG,
    DF_TWIN_TAG,
    add_denseflux_fusion_features,
    _generate_mult2_twins,
    _sample_parts_dense,
)
from src.phase4_linker_ranker import WindowRanker2Round, extract_window_candidates
from src.phase5_streams import _chain_from_parts
from src.phase4_linker_ranker import s5_chains_to_candidate_tracks
from scipy.spatial import cKDTree


def test_mult2_twin_cloner_emits_uncovered_shared_stem():
    ys = np.linspace(100.0, 900.0, 400)
    xs = np.full_like(ys, 200.0)
    parts = [np.column_stack([xs, ys])]
    pts = _sample_parts_dense(parts, step=3.0)
    trees = [cKDTree(pts)]

    # stride=2 map of size 500x300 -> curve at x=100, y=50..450
    m2 = np.zeros((500, 300), dtype=np.float32)
    m2[100:350, 98:103] = 0.85

    twins = _generate_mult2_twins([parts], [pts], trees, m2, stride=2)
    assert len(twins) >= 1, "Expected at least one twin clone on high-mult2 shared stem"

    # If a second sibling curve ALREADY covers that stem, twin cloner should NOT emit a duplicate
    twins_covered = _generate_mult2_twins([parts, parts], [pts, pts], [cKDTree(pts), cKDTree(pts)], m2, stride=2)
    assert len(twins_covered) == 0, "Covered shared stem should not trigger extra twin clone"


def test_df_meta_propagates_through_extract_window_candidates():
    h, w = 1600, 400
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.uint8)
    ys = np.arange(100, 900)
    prob[ys, 150] = 240
    iz = np.full((h, w), 255, dtype=np.uint8)
    m2 = np.zeros((h, w), dtype=np.uint8)
    m2[ys, 150] = 200

    pts = np.column_stack([np.full(len(ys), 150.0), ys.astype(np.float64)])
    chains = [_chain_from_parts([pts], obj=0.91)]
    trs = s5_chains_to_candidate_tracks(
        chains, image=img, prob_u8=prob, ens_prob_u8=prob, in_zone_u8=iz, mult2_u8=m2, has_inzone=True,
        min_track_len=50.0, source_tag=DF_MAIN_TAG,
    )
    assert len(trs) == 1
    trs[0]["source_tag"] = DF_MAIN_TAG
    trs[0]["df_meta"] = {
        "df_fg_mean": 0.91,
        "df_fg_p10": 0.77,
        "df_m2_mean": 0.78,
        "df_m2_frac": 0.95,
        "df_views_agree": 3.0,
        "df_is_twin": 0.0,
    }

    win_cands = extract_window_candidates(trs, img_w=w, min_win_arc=50.0)
    records = [{"well_id": "w0", "k": k, "n_gt": 1, "cands": cs} for k, cs in win_cands.items()]
    add_denseflux_fusion_features(records, tracks=trs)

    ff = records[0]["cands"][0]["fusion_features"]
    assert ff.shape == (len(DF_FUSION_FEATURE_NAMES),)
    assert abs(float(ff[0]) - 0.91) < 1e-5
    assert abs(float(ff[1]) - 0.77) < 1e-5
    assert abs(float(ff[4]) - 3.0) < 1e-5
    assert float(ff[6]) == 1.0  # iou_with_df_main (self)
