from __future__ import annotations

import numpy as np

from src.curve_pq import _parse_curves, _parse_zone, score_well
from src.phase4_linker_ranker import (
    EDGE_FEATURE_NAMES,
    R1_FEATURE_NAMES,
    R2_FEATURE_NAMES,
    EdgeLinkerGBDT,
    WindowRanker2Round,
    _compute_r2_row_against_kept,
    build_window_training_data_for_well,
    enumerate_candidate_edges,
    extract_atomic_reeb_graph,
    extract_window_candidates,
    label_candidate_edges_gt,
    s5_chains_to_candidate_tracks,
    solve_dag_mcf_tracks,
)
from src.reeb_v9_fast import (
    _apply_s2_host_bridge,
    _apply_s3_win_graft,
    _apply_wrap_or_prob_chord,
    extract_fast_chain_state,
)


def _draw_poly(canvas: np.ndarray, pts: np.ndarray, val: int = 255, thick: int = 2) -> None:
    arr = np.rint(pts).astype(np.int32)
    for i in range(len(arr) - 1):
        p0 = (int(arr[i, 0]), int(arr[i, 1]))
        p1 = (int(arr[i + 1, 0]), int(arr[i + 1, 1]))
        # Draw simple 8-connected line
        steps = max(2, int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])) * 2))
        xs = np.rint(np.linspace(p0[0], p1[0], steps)).astype(np.int32)
        ys = np.rint(np.linspace(p0[1], p1[1], steps)).astype(np.int32)
        for dy in range(-thick // 2, thick // 2 + 1):
            for dx in range(-thick // 2, thick // 2 + 1):
                yy = np.clip(ys + dy, 0, canvas.shape[0] - 1)
                xx = np.clip(xs + dx, 0, canvas.shape[1] - 1)
                canvas[yy, xx] = val


def _make_x_crossing_well(H: int = 500, W: int = 400):
    """Build a synthetic 2->1->2 shared-stem crossing where two curves share a 90px stem."""
    ys_top = np.linspace(30.0, 179.0, 150)
    ys_stem = np.linspace(180.0, 270.0, 91)
    ys_bot = np.linspace(271.0, 420.0, 150)

    c1_pts = np.vstack([
        np.column_stack([120.0 + (200.0 - 120.0) * (ys_top - 30.0) / 149.0, ys_top]),
        np.column_stack([np.full(len(ys_stem), 200.0), ys_stem]),
        np.column_stack([200.0 + (280.0 - 200.0) * (ys_bot - 271.0) / 149.0, ys_bot]),
    ])
    c2_pts = np.vstack([
        np.column_stack([280.0 - (280.0 - 200.0) * (ys_top - 30.0) / 149.0, ys_top]),
        np.column_stack([np.full(len(ys_stem), 200.0), ys_stem]),
        np.column_stack([200.0 - (200.0 - 120.0) * (ys_bot - 271.0) / 149.0, ys_bot]),
    ])

    fg = np.zeros((H, W), dtype=bool)
    tmp = np.zeros((H, W), dtype=np.uint8)
    _draw_poly(tmp, c1_pts, val=255, thick=2)
    _draw_poly(tmp, c2_pts, val=255, thick=2)
    fg = tmp > 0

    img = np.full((H, W, 3), 255, dtype=np.uint8)
    # Give curve 1 a blue-ish tint on arms & curve 2 a red-ish tint on arms
    _draw_poly(img[:, :, 0], c1_pts[:150], val=20, thick=2)
    _draw_poly(img[:, :, 2], c1_pts[:150], val=200, thick=2)
    _draw_poly(img[:, :, 0], c1_pts[-150:], val=20, thick=2)
    _draw_poly(img[:, :, 2], c1_pts[-150:], val=200, thick=2)
    _draw_poly(img[:, :, 0], c2_pts[:150], val=200, thick=2)
    _draw_poly(img[:, :, 2], c2_pts[:150], val=20, thick=2)
    _draw_poly(img[:, :, 0], c2_pts[-150:], val=200, thick=2)
    _draw_poly(img[:, :, 2], c2_pts[-150:], val=20, thick=2)

    gt = [c1_pts.tolist(), c2_pts.tolist()]
    zone = [[0.0, 0.0, float(W), float(H)]]
    return fg, img, gt, zone


def test_strict_dag_and_ortools_ssp_equivalence():
    fg, img, _, _ = _make_x_crossing_well()
    graph = extract_atomic_reeb_graph(fg, image=img, min_arc_len=15.0)
    assert not graph["empty"]
    assert len(graph["arcs"]) >= 5  # 4 arms + shared stem

    cand_edges, X = enumerate_candidate_edges(graph, image=img)
    assert len(cand_edges) > 0
    assert X.shape == (len(cand_edges), len(EDGE_FEATURE_NAMES))
    assert X.shape[1] == 39
    assert len(R1_FEATURE_NAMES) == 26 and len(R2_FEATURE_NAMES) == 40
    topo_rank = graph["topo_rank"]
    for i, j, _ in cand_edges:
        assert topo_rank[i] < topo_rank[j]

    rng = np.random.default_rng(7)
    edge_probs = rng.uniform(0.15, 0.98, size=len(cand_edges)).astype(np.float32)

    t_or = solve_dag_mcf_tracks(graph, cand_edges, edge_probs, tau_edge=0.50, enable_k2=True, backend="ortools")
    t_ssp = solve_dag_mcf_tracks(graph, cand_edges, edge_probs, tau_edge=0.50, enable_k2=True, backend="ssp")
    assert len(t_or) == len(t_ssp)
    assert [round(t["arc"], 2) for t in t_or] == [round(t["arc"], 2) for t in t_ssp]


def test_shared_stem_k2_recovers_both_curves():
    fg, img, gt, zone = _make_x_crossing_well()
    graph = extract_atomic_reeb_graph(fg, image=img, min_arc_len=15.0)
    cand_edges, X = enumerate_candidate_edges(graph, image=img)
    labels = label_candidate_edges_gt(graph, cand_edges, [np.asarray(gt[0]), np.asarray(gt[1])])
    assert labels.sum() >= 4  # both top->stem and stem->bot edges

    edge_probs = np.where(labels > 0, 0.95, 0.02).astype(np.float32)
    tracks_k1 = solve_dag_mcf_tracks(graph, cand_edges, edge_probs, tau_edge=0.50, enable_k2=False, backend="ortools")
    tracks_k2 = solve_dag_mcf_tracks(graph, cand_edges, edge_probs, tau_edge=0.50, enable_k2=True, backend="ortools")

    pq_k1 = float(score_well(_parse_curves(gt, ValueError, "gt"), _parse_curves([t["poly"] for t in tracks_k1], ValueError, "p1"), _parse_zone(zone)))
    pq_k2 = float(score_well(_parse_curves(gt, ValueError, "gt"), _parse_curves([t["poly"] for t in tracks_k2], ValueError, "p2"), _parse_zone(zone)))
    assert pq_k2 > 0.95
    assert pq_k2 > pq_k1 + 0.15


def test_end_to_end_linker_and_2round_window_ranker():
    # Build 6 synthetic wells so 5-fold GroupKFold has multiple wells & trains both OOF models
    edge_Xs, edge_ys, edge_gs = [], [], []
    well_data = []
    for wid_idx in range(6):
        fg, img, gt, zone = _make_x_crossing_well()
        # Add an unannotated spurious vertical noise line in well
        noise_pts = np.column_stack([np.full(140, 60.0 + 3 * wid_idx), np.linspace(50.0, 220.0, 140)])
        tmp = (fg.astype(np.uint8) * 255)
        _draw_poly(tmp, noise_pts, val=255, thick=2)
        fg_n = tmp > 0

        graph = extract_atomic_reeb_graph(fg_n, image=img, min_arc_len=15.0)
        cand_edges, X = enumerate_candidate_edges(graph, image=img)
        y = label_candidate_edges_gt(graph, cand_edges, [np.asarray(gt[0]), np.asarray(gt[1])])
        wid = f"w{wid_idx}"
        edge_Xs.append(X)
        edge_ys.append(y)
        edge_gs.extend([wid] * len(y))
        well_data.append((wid, img, gt, zone, graph, cand_edges, X))

    X_e = np.vstack(edge_Xs)
    y_e = np.concatenate(edge_ys)
    g_e = np.asarray(edge_gs)

    linker = EdgeLinkerGBDT(seed=2026)
    oof_p = linker.fit_oof(X_e, y_e, g_e, n_splits=5)
    assert len(oof_p) == len(y_e)
    assert float(oof_p[y_e == 1].mean()) > float(oof_p[y_e == 0].mean()) + 0.3

    win_recs = []
    offset = 0
    for wid, img, gt, zone, graph, cand_edges, X in well_data:
        m = len(X)
        ep = oof_p[offset:offset + m]
        offset += m
        tracks = solve_dag_mcf_tracks(graph, cand_edges, ep, tau_edge=0.50, enable_k2=True, backend="ortools")
        # Inject an exact duplicate of track 0 into well 0..5 to verify 2-Round Ranker gives delta_M == 0
        dup_tr = dict(tracks[0])
        dup_tr["mean_conf"] = tracks[0]["mean_conf"] * 0.85
        tracks_with_dup = tracks + [dup_tr]
        _, _, recs_w = build_window_training_data_for_well(tracks_with_dup, img.shape[1], gt, zone, wid)
        win_recs.extend(recs_w)

    ranker = WindowRanker2Round(seed=2026)
    oof_r2 = ranker.fit_oof(win_recs, n_splits=5)
    assert len(oof_r2) >= 12
    # Check duplicate in Round-2 received target ~0.0 whereas real stem-sharing second curve received high target
    y_r2_all = np.array([c["y_r2"] for wr in win_recs for c in wr["_ord_cands"]], dtype=np.float64)
    assert float((y_r2_all > 0.75).sum()) >= 10
    assert float((y_r2_all < 0.05).sum()) >= 6

    # Predict & pack final integer slot curves and verify official metric parser accepts them
    _, img0, gt0, zone0, graph0, _, X0 = well_data[0]
    ep0 = linker.predict_proba(X0)
    tracks0 = solve_dag_mcf_tracks(graph0, well_data[0][5], ep0, tau_edge=0.50, enable_k2=True, backend="ortools")
    final_curves = ranker.predict_and_pack_curves(tracks0, img_w=img0.shape[1], tau_win=0.38, round_decimals=0)
    parsed = _parse_curves(final_curves, ValueError, "pred")
    assert len(parsed) == 2
    pq_final = float(score_well(_parse_curves(gt0, ValueError, "gt"), parsed, _parse_zone(zone0)))
    assert pq_final > 0.90


def test_mcf_break_even_threshold_blocks_low_prob_edges():
    fg = np.zeros((320, 200), dtype=bool)
    tmp = np.zeros((320, 200), dtype=np.uint8)
    top_pts = np.column_stack([np.full(110, 100.0), np.linspace(20.0, 129.0, 110)])
    bot_pts = np.column_stack([np.full(110, 100.0), np.linspace(160.0, 269.0, 110)])
    _draw_poly(tmp, top_pts, val=255, thick=2)
    _draw_poly(tmp, bot_pts, val=255, thick=2)
    fg = tmp > 0

    graph = extract_atomic_reeb_graph(fg, min_arc_len=15.0)
    cand_edges, _ = enumerate_candidate_edges(graph)
    assert len(cand_edges) == 1

    tracks_low = solve_dag_mcf_tracks(
        graph, cand_edges, np.array([0.08], dtype=np.float32), tau_edge=0.40, enable_k2=True, backend="ortools"
    )
    assert len(tracks_low) == 2

    tracks_high = solve_dag_mcf_tracks(
        graph, cand_edges, np.array([0.90], dtype=np.float32), tau_edge=0.40, enable_k2=True, backend="ortools"
    )
    assert len(tracks_high) == 1


def test_short_inter_junction_bridge_preserved():
    # Two crossings connected by a short (~11px) vertical stem (< min_arc_len=12.0)
    tmp = np.zeros((300, 240), dtype=np.uint8)
    _draw_poly(tmp, np.column_stack([np.linspace(80, 120, 60), np.linspace(60, 120, 60)]), thick=1)
    _draw_poly(tmp, np.column_stack([np.linspace(160, 120, 60), np.linspace(60, 120, 60)]), thick=1)
    _draw_poly(tmp, np.column_stack([np.full(9, 120.0), np.linspace(120, 128, 9)]), thick=1)
    _draw_poly(tmp, np.column_stack([np.linspace(120, 80, 60), np.linspace(128, 190, 60)]), thick=1)
    _draw_poly(tmp, np.column_stack([np.linspace(120, 160, 60), np.linspace(128, 190, 60)]), thick=1)
    fg = tmp > 0

    graph = extract_atomic_reeb_graph(fg, min_arc_len=12.0)
    assert not graph["empty"]
    assert any(a["arc"] < 12.0 and a["in_z"] >= 0 and a["out_z"] >= 0 for a in graph["arcs"])


def test_union_s5_and_mcf_deduplicated_by_window_ranker():
    win_recs = []
    first_union = None
    first_meta = None
    for wid_idx in range(6):
        fg, img, gt, zone = _make_x_crossing_well()
        graph = extract_atomic_reeb_graph(fg, image=img, min_arc_len=12.0)
        cand_edges, _ = enumerate_candidate_edges(graph, image=img)
        labels = label_candidate_edges_gt(graph, cand_edges, [np.asarray(gt[0]), np.asarray(gt[1])])
        ep = np.where(labels > 0, 0.92, 0.05).astype(np.float32)
        mcf_tracks = solve_dag_mcf_tracks(graph, cand_edges, ep, tau_edge=0.45, enable_k2=True, backend="ortools")

        st = extract_fast_chain_state(fg, image=img, prob_u8=None, split_valleys=False, use_prob_centroid=False, min_chain_arc=80.0)
        c1 = _apply_wrap_or_prob_chord(st["chains"], image=img, prob_max3_u8=None, has_inzone=False)
        c2 = _apply_s2_host_bridge(st, c1, image=img)
        c3 = _apply_s3_win_graft(st, c2, image=img)
        s5_tracks = s5_chains_to_candidate_tracks(c3, image=img, has_inzone=False, min_track_len=80.0)
        assert s5_tracks and all(t["source_is_s5"] == 1.0 for t in s5_tracks)

        union_tracks = mcf_tracks + s5_tracks
        wid = f"wu{wid_idx}"
        _, _, recs_w = build_window_training_data_for_well(union_tracks, img.shape[1], gt, zone, wid)
        win_recs.extend(recs_w)
        if first_union is None:
            first_union = union_tracks
            first_meta = (img, gt, zone)

    ranker = WindowRanker2Round(seed=2026)
    oof_r2 = ranker.fit_oof(win_recs, n_splits=5)
    assert len(oof_r2) >= 12
    img0, gt0, zone0 = first_meta
    curves = ranker.predict_and_pack_curves(first_union, img_w=img0.shape[1], tau_win=0.32, tau_first=0.22, alpha_pq=0.35, round_decimals=0)
    parsed = _parse_curves(curves, ValueError, "pred")
    assert len(parsed) == 2
    assert float(score_well(_parse_curves(gt0, ValueError, "gt"), parsed, _parse_zone(zone0))) > 0.90


def test_prob2x_window_local_neural_features_and_dual_source():
    H, W = 3200, 300
    tmp = np.zeros((H, W), dtype=np.uint8)
    pts = np.column_stack([np.full(3000, 150.0), np.linspace(50.0, 3049.0, 3000)])
    _draw_poly(tmp, pts, val=255, thick=2)
    fg = tmp > 0
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    _draw_poly(img[:, :, 0], pts, val=30, thick=2)

    v2_c10 = np.where(fg, 220, 0).astype(np.uint8)
    ens_mix = np.where(fg, 200, 0).astype(np.uint8)
    in_zone_u8 = np.zeros((H, W), dtype=np.uint8)
    in_zone_u8[:1600, :] = 235
    in_zone_u8[1600:, :] = 25
    mult2_u8 = np.zeros((H, W), dtype=np.uint8)
    mult2_u8[:1600, :] = 225
    mult2_u8[1600:, :] = 15

    graph = extract_atomic_reeb_graph(
        fg, image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, min_arc_len=12.0
    )
    assert not graph["empty"]
    assert "pts_neural_u8" in graph["arcs"][0] and "mean_ens" in graph["arcs"][0]

    # Add a small second curve so enumerate_candidate_edges has pairs
    pts2 = np.column_stack([np.full(200, 150.0), np.linspace(3065.0, 3180.0, 200)])
    _draw_poly(tmp, pts2, val=255, thick=2)
    fg2 = tmp > 0
    v2_c10 = np.where(fg2, 220, 0).astype(np.uint8)
    ens_mix = np.where(fg2, 200, 0).astype(np.uint8)
    g2 = extract_atomic_reeb_graph(
        fg2, image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, min_arc_len=12.0
    )
    ce, X = enumerate_candidate_edges(g2, image=img, prob_u8=ens_mix)
    assert len(ce) >= 1 and X.shape == (len(ce), 39)

    mcf_tr = solve_dag_mcf_tracks(g2, ce, np.ones(len(ce), dtype=np.float32) * 0.9, tau_edge=0.35, enable_k2=True, backend="ortools")
    win_cands = extract_window_candidates(mcf_tr, img_w=W)
    assert 0 in win_cands and 1 in win_cands
    c0, c1 = win_cands[0][0], win_cands[1][0]
    assert c0["feat_r1"].shape == (26,)
    assert c0["win_mean_iz"] > 0.75 and c1["win_mean_iz"] < 0.20
    assert c0["win_mean_m2"] > 0.70 and c1["win_mean_m2"] < 0.15

    ens_tracks = s5_chains_to_candidate_tracks(
        [{"parts": [pts], "arc": 2999.0, "orig_mean_conf": 0.85, "mean_in_zone": 0.5, "mean_mult2": 0.5}],
        image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8,
        has_inzone=True, source_tag="c4b_ens",
    )
    assert len(ens_tracks) == 1
    assert ens_tracks[0]["source_is_s5"] == 0.0 and ens_tracks[0]["source_is_ens"] == 1.0
    wc_ens = extract_window_candidates(ens_tracks, img_w=W)
    assert wc_ens[0][0]["win_mean_iz"] > 0.75 and wc_ens[1][0]["win_mean_iz"] < 0.20
    assert wc_ens[0][0]["feat_r1"][-1] == 1.0


def test_k2_clone_vs_spurious_duplicate_features_and_selection():
    """Verify R2 distinguishes intentional k=2 shared-stem siblings from 3rd copies and k=1 duplicates."""
    H, W = 520, 440
    ys_top = np.linspace(30.0, 179.0, 150)
    ys_stem = np.linspace(180.0, 270.0, 91)
    ys_bot = np.linspace(271.0, 420.0, 150)
    c1_pts = np.vstack([
        np.column_stack([120.0 + (200.0 - 120.0) * (ys_top - 30.0) / 149.0, ys_top]),
        np.column_stack([np.full(len(ys_stem), 200.0), ys_stem]),
        np.column_stack([200.0 + (280.0 - 200.0) * (ys_bot - 271.0) / 149.0, ys_bot]),
    ])
    c2_pts = np.vstack([
        np.column_stack([280.0 - (280.0 - 200.0) * (ys_top - 30.0) / 149.0, ys_top]),
        np.column_stack([np.full(len(ys_stem), 200.0), ys_stem]),
        np.column_stack([200.0 - (200.0 - 120.0) * (ys_bot - 271.0) / 149.0, ys_bot]),
    ])
    c3_pts = np.column_stack([np.full(391, 360.0), np.linspace(30.0, 420.0, 391)])

    tmp = np.zeros((H, W), dtype=np.uint8)
    for arr in (c1_pts, c2_pts, c3_pts):
        _draw_poly(tmp, arr, val=255, thick=2)
    fg = tmp > 0
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    _draw_poly(img[:, :, 0], c1_pts, val=30, thick=2)
    _draw_poly(img[:, :, 2], c2_pts, val=30, thick=2)
    _draw_poly(img[:, :, 1], c3_pts, val=30, thick=2)

    mult2_u8 = np.full((H, W), 10, dtype=np.uint8)
    mult2_u8[175:276, 192:209] = 235
    prob_u8 = np.where(fg, 220, 0).astype(np.uint8)
    iz_u8 = np.full((H, W), 240, dtype=np.uint8)

    graph = extract_atomic_reeb_graph(
        fg, image=img, prob_u8=prob_u8, ens_prob_u8=prob_u8, in_zone_u8=iz_u8, mult2_u8=mult2_u8, min_arc_len=15.0
    )
    cand_edges, _ = enumerate_candidate_edges(graph, image=img, prob_u8=prob_u8)
    gt_list = [c1_pts, c2_pts, c3_pts]
    labels = label_candidate_edges_gt(graph, cand_edges, gt_list)
    ep = np.where(labels > 0, 0.95, 0.02).astype(np.float32)
    mcf_tracks = solve_dag_mcf_tracks(graph, cand_edges, ep, tau_edge=0.45, enable_k2=True, backend="ortools", min_track_len=80.0)
    assert len(mcf_tracks) == 3

    stem_pair = sorted([t for t in mcf_tracks if t["cloned_arc_frac"] > 0.05], key=lambda t: -t["cloned_arc_frac"])
    iso_tr = [t for t in mcf_tracks if t["cloned_arc_frac"] <= 0.05][0]
    assert len(stem_pair) == 2

    stem_copy3 = dict(stem_pair[0])
    stem_copy3["mean_conf"] = 0.72
    stem_copy3["source_is_s5"] = 1.0
    stem_copy3["cloned_arc_frac"] = 0.0
    stem_copy3["flow2_arc_ids"] = frozenset()
    stem_copy3["all_arc_ids"] = frozenset()

    iso_dup = dict(iso_tr)
    iso_dup["mean_conf"] = 0.75
    iso_dup["source_is_s5"] = 1.0
    iso_dup["flow2_arc_ids"] = frozenset()
    iso_dup["all_arc_ids"] = frozenset()

    all_tracks = stem_pair + [iso_tr, stem_copy3, iso_dup]
    cands0 = extract_window_candidates(all_tracks, img_w=W)[0]
    scores0 = np.array([0.95, 0.92, 0.90, 0.78, 0.75], dtype=np.float32)
    top_iz = float(cands0[0]["win_mean_iz"])
    n_r1 = len(R1_FEATURE_NAMES)
    idx_f4_ge2 = R2_FEATURE_NAMES.index("frac_cov_ge2_prev")
    idx_ov_m2 = R2_FEATURE_NAMES.index("overlap_m2_mean")
    idx_cap_av = R2_FEATURE_NAMES.index("cap_avail_frac")
    idx_sib = R2_FEATURE_NAMES.index("is_mcf_k2_sibling")

    # 2nd k=2 sibling sees 1st sibling (0 prior >=2 cov, sibling=1.0, full k=2 capacity available)
    row_sib = _compute_r2_row_against_kept(cands0[1], 1, 5, scores0, top_iz, [cands0[0]])
    assert row_sib[idx_sib] == 1.0
    assert row_sib[idx_f4_ge2] == 0.0
    assert row_sib[idx_cap_av] > 0.90

    # 3rd copy on shared stem sees >=2 kept coverage on the stem & reduced capacity
    row_copy3 = _compute_r2_row_against_kept(cands0[3], 3, 5, scores0, top_iz, [cands0[0], cands0[1], cands0[2]])
    assert row_copy3[idx_f4_ge2] > 0.20
    assert row_copy3[idx_cap_av] < 0.85

    # 2nd copy on isolated k=1 curve sees low mult2 on overlap & low capacity available
    row_isodup = _compute_r2_row_against_kept(cands0[4], 4, 5, scores0, top_iz, [cands0[0], cands0[1], cands0[2]])
    assert row_isodup[idx_sib] == 0.0
    assert row_isodup[idx_ov_m2] < 0.15
    assert row_isodup[idx_cap_av] < 0.15
    assert n_r1 == 26

    gt_json = [c1_pts.tolist(), c2_pts.tolist(), c3_pts.tolist()]
    zone_json = [[0.0, 0.0, float(W), float(H)]]
    win_recs = []
    for wi in range(6):
        _, _, recs_w = build_window_training_data_for_well(all_tracks, W, gt_json, zone_json, f"wk2_{wi}")
        win_recs.extend(recs_w)
    ranker = WindowRanker2Round(seed=2026)
    ranker.fit_oof(win_recs, n_splits=5)
    final_curves = ranker.predict_and_pack_curves(all_tracks, img_w=W, tau_win=0.35, tau_first=0.22, alpha_pq=0.35, round_decimals=0)
    parsed = _parse_curves(final_curves, ValueError, "pred")
    assert len(parsed) == 3
    pq = float(score_well(_parse_curves(gt_json, ValueError, "gt"), parsed, _parse_zone(zone_json)))
    assert pq > 0.92


def test_r2_features_invariant_to_random_gt_labels():
    """Verify Round-2 features in training are 100% invariant when GT curves or F-scores are randomized."""
    H, W = 520, 440
    ys = np.linspace(30.0, 420.0, 391)
    c1_pts = np.column_stack([120.0 + 30.0 * np.sin((ys - 30.0) / 80.0), ys])
    c2_pts = np.column_stack([240.0 - 25.0 * np.cos((ys - 30.0) / 70.0), ys])
    c3_pts = np.column_stack([np.full(len(ys), 360.0), ys])

    tmp = np.zeros((H, W), dtype=np.uint8)
    for arr in (c1_pts, c2_pts, c3_pts):
        _draw_poly(tmp, arr, val=255, thick=2)
    fg = tmp > 0
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    _draw_poly(img[:, :, 0], c1_pts, val=30, thick=2)
    _draw_poly(img[:, :, 2], c2_pts, val=30, thick=2)
    _draw_poly(img[:, :, 1], c3_pts, val=30, thick=2)

    prob_u8 = np.where(fg, 220, 0).astype(np.uint8)
    iz_u8 = np.full((H, W), 240, dtype=np.uint8)
    m2_u8 = np.full((H, W), 15, dtype=np.uint8)
    graph = extract_atomic_reeb_graph(
        fg, image=img, prob_u8=prob_u8, ens_prob_u8=prob_u8, in_zone_u8=iz_u8, mult2_u8=m2_u8, min_arc_len=15.0
    )
    cand_edges, _ = enumerate_candidate_edges(graph, image=img, prob_u8=prob_u8)
    gt_real = [c1_pts.tolist(), c2_pts.tolist(), c3_pts.tolist()]
    labels = label_candidate_edges_gt(graph, cand_edges, [np.asarray(g) for g in gt_real])
    ep = np.where(labels > 0, 0.95, 0.02).astype(np.float32)
    tracks = solve_dag_mcf_tracks(graph, cand_edges, ep, tau_edge=0.45, enable_k2=True, backend="ortools", min_track_len=80.0)
    dup0 = dict(tracks[0])
    dup0["mean_conf"] = 0.70
    tracks_all = tracks + [dup0]
    zone_json = [[0.0, 0.0, float(W), float(H)]]

    rng = np.random.default_rng(123)
    win_recs_real = []
    win_recs_rand_gt = []
    win_recs_scrambled = []
    win_recs_no_gt = []

    for wi in range(6):
        wid = f"w_{wi}"
        _, _, r_real = build_window_training_data_for_well(tracks_all, W, gt_real, zone_json, wid)
        rand_curves = [
            np.column_stack([np.clip(rng.uniform(40.0, 400.0) + 15.0 * np.sin(ys / 50.0), 5.0, W - 5.0), ys]).tolist()
            for _ in range(int(rng.integers(1, 5)))
        ]
        _, _, r_rand = build_window_training_data_for_well(tracks_all, W, rand_curves, zone_json, wid)
        win_recs_real.extend(r_real)
        win_recs_rand_gt.extend(r_rand)

        for wr in r_real:
            wr_scr = {"well_id": wr["well_id"], "k": wr["k"], "n_gt": int(rng.integers(1, 8)), "cands": []}
            wr_nogt = {"well_id": wr["well_id"], "k": wr["k"], "n_gt": 0, "cands": []}
            for c in wr["cands"]:
                c_s = dict(c)
                c_s["f_vec"] = rng.uniform(0.0, 1.0, size=len(c["f_vec"])).astype(np.float64)
                c_s["y_r1"] = float(rng.uniform(0.0, 1.0))
                wr_scr["cands"].append(c_s)

                c_n = {kk: vv for kk, vv in c.items() if kk not in ("f_vec", "y_r1")}
                wr_nogt["cands"].append(c_n)
            win_recs_scrambled.append(wr_scr)
            win_recs_no_gt.append(wr_nogt)

    n_total = sum(len(wr["cands"]) for wr in win_recs_real)
    oof_r1 = rng.uniform(0.10, 0.98, size=n_total).astype(np.float32)

    X2_real = WindowRanker2Round.build_r2_features_from_r1_oof(win_recs_real, oof_r1)
    X2_rand_gt = WindowRanker2Round.build_r2_features_from_r1_oof(win_recs_rand_gt, oof_r1)
    X2_scrambled = WindowRanker2Round.build_r2_features_from_r1_oof(win_recs_scrambled, oof_r1)
    X2_no_gt = WindowRanker2Round.build_r2_features_from_r1_oof(win_recs_no_gt, oof_r1)

    assert X2_real.shape == (n_total, len(R2_FEATURE_NAMES))
    assert np.array_equal(X2_real, X2_rand_gt)
    assert np.array_equal(X2_real, X2_scrambled)
    assert np.array_equal(X2_real, X2_no_gt)
