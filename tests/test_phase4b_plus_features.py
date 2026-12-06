"""Tests for Phase 4b+ opt-in features: v2 jump/dual-tangent edge features and R2 duplicate-cluster fusion."""
from __future__ import annotations

import numpy as np

from src.phase4_linker_ranker import (
    EDGE_FEATURE_NAMES,
    EDGE_FEATURE_NAMES_PLUS,
    R1_FEATURE_NAMES,
    R2_FEATURE_NAMES_PLUS,
    WindowRanker2Round,
    _build_r2_features_and_prior_kept,
    build_window_training_data_for_well,
    enumerate_candidate_edges,
)


def _arc(x0: float, y0: float, x1: float, y1: float, in_z: int = -1, out_z: int = -1) -> dict:
    dx = x1 - x0
    dy = max(1.0, y1 - y0)
    vx = dx / dy
    nrm = float(np.hypot(dx, dy))
    u = np.array([dx / nrm, dy / nrm], dtype=np.float64)
    return {
        "y_top": y0,
        "y_bot": y1,
        "x_top": x0,
        "x_bot": x1,
        "arc": nrm,
        "stem_mult": 1.0,
        "mean_conf": 0.9,
        "mean_ens": 0.9,
        "in_z": in_z,
        "out_z": out_z,
        "vx_top_6": vx,
        "vx_bot_6": vx,
        "vx_top_8": vx,
        "vx_bot_8": vx,
        "ang_top_8": float(np.arctan(vx)),
        "ang_bot_8": float(np.arctan(vx)),
        "vx_top_20": vx,
        "vx_bot_20": vx,
        "vx_top_40": vx,
        "vx_bot_40": vx,
        "col_top": np.array([20.0, 20.0, 200.0]),
        "col_bot": np.array([20.0, 20.0, 200.0]),
        "lab_top": np.array([50.0, 40.0, -30.0]),
        "lab_bot": np.array([50.0, 40.0, -30.0]),
        "med_w": 2.0,
        "u_top": -u,
        "u_bot": u,
    }


def test_enumerate_candidate_edges_v2_extra_opt_in() -> None:
    H, W = 120, 120
    a0 = _arc(40.0, 10.0, 40.0, 40.0, out_z=0)
    a1 = _arc(40.0, 60.0, 40.0, 100.0, in_z=0)
    graph = {"empty": False, "arcs": [a0, a1], "topo_rank": [0, 1], "image_hw": (H, W)}

    edges0, X0 = enumerate_candidate_edges(graph, use_v2_extra=False)
    assert len(edges0) == 1
    assert X0.shape == (1, len(EDGE_FEATURE_NAMES))

    jump_u8 = np.zeros((H, W), dtype=np.uint8)
    jump_u8[42:58, 38:43] = 200
    tan_i8 = np.zeros((4, H, W), dtype=np.int8)
    # Left tangent points straight down (0, +1); right tangent at midpoint points right (+1, 0)
    tan_i8[0, :, :] = 0
    tan_i8[1, :, :] = 127
    tan_i8[2, :, :] = 127
    tan_i8[3, :, :] = 0

    edges1, X1 = enumerate_candidate_edges(graph, jump_u8=jump_u8, tan_i8=tan_i8, use_v2_extra=True)
    assert edges1 == edges0
    assert X1.shape == (1, len(EDGE_FEATURE_NAMES_PLUS))
    assert np.allclose(X1[:, : len(EDGE_FEATURE_NAMES)], X0)

    extra = X1[0, len(EDGE_FEATURE_NAMES) :]
    # bridge_jump_mean > 0.5, bridge_jump_max == 200/255
    assert extra[0] > 0.5
    assert np.isclose(extra[1], 200.0 / 255.0, atol=1e-4)
    # Vertical bridge aligns with downward tangent (0, 1) -> cos ~ 1.0, orthogonal spread ~ 1.0
    assert np.isclose(extra[2], 1.0, atol=1e-3)
    assert np.isclose(extra[3], 1.0, atol=1e-3)
    assert np.isclose(extra[4], 1.0, atol=1e-3)
    assert np.isclose(extra[5], 1.0, atol=1e-3)


def _make_track(xs: np.ndarray, ys: np.ndarray, source_tag: str, mult2: float = 0.05, flow2: frozenset = frozenset()) -> dict:
    poly = [[float(x), float(y)] for x, y in zip(xs, ys)]
    return {
        "poly": poly,
        "arc": float(ys[-1] - ys[0]),
        "mean_conf": 0.9,
        "mean_ens": 0.9,
        "mean_in_zone": 0.95,
        "has_in_zone": 1.0,
        "mean_mult2": mult2,
        "stem_mult_max": 2.0 if mult2 >= 0.35 else 1.0,
        "stem_mult_mean": 1.8 if mult2 >= 0.35 else 1.0,
        "cloned_arc_frac": 0.5 if flow2 else 0.0,
        "frac_wrapped": 0.0,
        "edge_prob_mean": 0.9,
        "edge_prob_min": 0.85,
        "body_dark_frac": 0.8,
        "source_tag": source_tag,
        "source_is_s5": 1.0 if source_tag in ("c4b_c10", "c4b_ens") else 0.0,
        "source_is_ens": 1.0 if source_tag == "c4b_ens" else 0.0,
        "flow2_arc_ids": flow2,
        "all_arc_ids": frozenset({hash((source_tag, float(xs[0])))}),
    }


def test_r2_dup_cluster_features_and_k2_protection() -> None:
    ys = np.linspace(100.0, 900.0, 81)
    tracks = [
        _make_track(np.full_like(ys, 50.0), ys, "mcf_k2"),
        _make_track(np.full_like(ys, 51.0), ys, "c4b_c10"),
        _make_track(np.full_like(ys, 51.5), ys, "c4b_ens"),
        _make_track(np.full_like(ys, 150.0), ys, "c4b_c10"),  # solo spurious
        _make_track(np.full_like(ys, 250.0), ys, "mcf_k2", mult2=0.80, flow2=frozenset({7})),
        _make_track(np.full_like(ys, 250.5), ys, "mcf_k2", mult2=0.80, flow2=frozenset({7})),
    ]
    gt = [[[50.5, float(y)] for y in ys], [[250.2, float(y)] for y in ys], [[250.3, float(y)] for y in ys]]
    zone = [[0.0, 0.0, 350.0, 1600.0]]
    _, _, recs = build_window_training_data_for_well(tracks, img_w=350, gt_curves_raw=gt, zone_raw=zone, well_id="w0")
    assert len(recs) == 1
    cands = recs[0]["cands"]
    r1 = np.array([0.95, 0.90, 0.85, 0.30, 0.88, 0.86], dtype=np.float32)
    order = sorted(range(len(cands)), key=lambda i: -float(r1[i]))
    cands_ord = [cands[i] for i in order]
    r1_ord = r1[order]

    X2, _ = _build_r2_features_and_prior_kept(cands_ord, r1_ord, use_dup_clusters=True)
    assert X2.shape == (6, len(R2_FEATURE_NAMES_PLUS))

    idx_sz = R2_FEATURE_NAMES_PLUS.index("dup_cluster_size")
    idx_ns = R2_FEATURE_NAMES_PLUS.index("dup_cluster_n_sources")
    idx_rk = R2_FEATURE_NAMES_PLUS.index("dup_cluster_r1_rank")
    idx_sh = R2_FEATURE_NAMES_PLUS.index("dup_cluster_shared_ge2")

    # Rank 0 is mcf_k2 at x=50 -> 3-source cluster
    assert X2[0, idx_sz] == 3.0 and X2[0, idx_ns] == 3.0 and X2[0, idx_rk] == 0.0 and X2[0, idx_sh] == 0.0
    # k=2 sibling pair at x=250 -> size=2, n_sources=1, shared_ge2=1.0
    k2_rows = [i for i, c in enumerate(cands_ord) if c["flow2_arc_ids"]]
    assert len(k2_rows) == 2
    assert all(X2[i, idx_sz] == 2.0 and X2[i, idx_sh] == 1.0 for i in k2_rows)
    # Solo spurious at x=150 (last rank) -> size=1, n_sources=1
    assert X2[-1, idx_sz] == 1.0 and X2[-1, idx_ns] == 1.0


def test_r2_plus_dup_clusters_strictly_invariant_to_gt_labels() -> None:
    ys = np.linspace(100.0, 900.0, 81)
    tracks = [
        _make_track(np.full_like(ys, 50.0), ys, "mcf_k2"),
        _make_track(np.full_like(ys, 51.0), ys, "c4b_c10"),
        _make_track(np.full_like(ys, 150.0), ys, "c4b_ens"),
    ]
    zone = [[0.0, 0.0, 350.0, 1600.0]]
    _, _, r_real = build_window_training_data_for_well(
        tracks, img_w=350, gt_curves_raw=[[[50.5, float(y)] for y in ys]], zone_raw=zone, well_id="w0",
    )
    _, _, r_rand = build_window_training_data_for_well(
        tracks, img_w=350, gt_curves_raw=[[[300.0, float(y)] for y in ys]], zone_raw=zone, well_id="w0",
    )
    c_real = list(r_real[0]["cands"])
    c_rand = list(r_rand[0]["cands"])
    c_nogt = [{k: v for k, v in c.items() if k not in ("f_vec", "y_r1")} for c in c_real]
    r1 = np.array([0.92, 0.85, 0.25], dtype=np.float32)

    X_real, _ = _build_r2_features_and_prior_kept(c_real, r1, use_dup_clusters=True)
    X_rand, _ = _build_r2_features_and_prior_kept(c_rand, r1, use_dup_clusters=True)
    X_nogt, _ = _build_r2_features_and_prior_kept(c_nogt, r1, use_dup_clusters=True)
    assert np.array_equal(X_real, X_rand)
    assert np.array_equal(X_real, X_nogt)


def test_window_ranker_2round_with_dup_clusters_end_to_end() -> None:
    ys = np.linspace(100.0, 900.0, 81)
    tracks = [
        _make_track(np.full_like(ys, 50.0), ys, "mcf_k2"),
        _make_track(np.full_like(ys, 51.0), ys, "c4b_c10"),
        _make_track(np.full_like(ys, 180.0), ys, "c4b_ens"),
    ]
    gt = [[[50.5, float(y)] for y in ys]]
    zone = [[0.0, 0.0, 350.0, 1600.0]]
    all_recs = []
    for wi in range(4):
        _, _, recs = build_window_training_data_for_well(tracks, img_w=350, gt_curves_raw=gt, zone_raw=zone, well_id=f"w{wi}")
        all_recs.extend(recs)

    ranker = WindowRanker2Round(seed=2026, use_dup_clusters=True)
    oof_r2 = ranker.fit_oof(all_recs, n_splits=2)
    assert oof_r2.shape == (len(all_recs) * 3,)
    curves = ranker.predict_and_pack_curves(tracks, img_w=350, tau_win=0.25, tau_first=0.15)
    assert len(curves) >= 1
    assert R1_FEATURE_NAMES[0] == "win_arc"
