"""CPU-only synthetic unit tests (12 windows, <100 MB RAM, zero GPU) for s2c_hybrid_pipeline."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.s2c_hybrid_pipeline import (
    DYNAMIC_FEATURE_NAMES,
    compute_dynamic_features,
    decode_1d_local_softargmax,
    greedy_medoid_cluster,
    greedy_select_with_backward_pruning,
    pack_compact_1d_curve,
    select_pass1_isolated_seeds,
    select_pass2_residual_seeds,
    unpack_compact_1d_curve,
)


def _make_curve_rec(x_fn, h2: int = 864, ann: float = 0.9, f1: float = 0.9, pass_id: int = 1, seed_y: float = 200.0):
    ys = np.arange(h2, dtype=np.float32) * 2.0
    xs = x_fn(ys).astype(np.float32)
    pres = np.full(h2, 0.95, dtype=np.float32)
    return pack_compact_1d_curve(
        xs, pres, ann=ann, f1=f1, seed_xy=(float(xs[int(seed_y // 2)]), seed_y), seed_priority=ann, pass_id=pass_id
    )


def test_1d_softargmax_and_wrap_jump() -> None:
    h2, w2 = 200, 128
    rx = np.full((h2, w2), -10.0, dtype=np.float32)
    rp = np.full(h2, 5.0, dtype=np.float32)
    # First 100 rows at col 10 (x=20), then wrap jump to col 110 (x=220)
    rx[:100, 10] = 5.0
    rx[100:, 110] = 5.0
    x_sub, pres, parts = decode_1d_local_softargmax(rx, rp, stride=2.0, jump_break_px=40.0)
    assert len(parts) == 2, f"Wrap jump must split into 2 parts, got {len(parts)}"
    assert abs(x_sub[10] - 20.0) < 0.2
    assert abs(x_sub[150] - 220.0) < 0.2


def test_compact_serialization_size() -> None:
    rec = _make_curve_rec(lambda y: 150.0 + 10.0 * np.sin(y / 80.0))
    raw_bytes = len(pickle.dumps(rec, protocol=pickle.HIGHEST_PROTOCOL))
    assert raw_bytes < 4096, f"Expected <4KB compact curve, got {raw_bytes}"
    x_out, p_out = unpack_compact_1d_curve(rec)
    assert x_out.shape == (864,) and p_out.shape == (864,)


def test_2pass_seeding_synthetic_12_windows() -> None:
    for w_idx in range(12):
        c1_cands = [
            {"parts": [[[100.0, float(y)] for y in range(20, 1600, 8)]], "score": 0.9},
            {"parts": [[[100.0 + (0.0 if y < 800 else 60.0), float(y)] for y in range(20, 1600, 8)]], "score": 0.85},
        ]
        s1 = select_pass1_isolated_seeds(c1_cands, win_h=1728, win_w=512, y_ctx0=0, seeds_per_curve=3)
        assert len(s1) >= 2

        ink = np.zeros((1728, 512), dtype=np.float32)
        ink[200:400, 350:353] = 0.85  # uncovered residual ink component
        p1_rec = _make_curve_rec(lambda y: np.full_like(y, 100.0))
        s2 = select_pass2_residual_seeds(ink, [p1_rec], mode="P" if w_idx % 2 == 0 else "RGB")
        assert len(s2) >= 1, f"Window {w_idx}: Pass 2 must find residual ink"


def test_greedy_medoid_preserves_shared_stems_and_merges_dups() -> None:
    # True duplicate pair (1px apart)
    r1 = _make_curve_rec(lambda y: np.full_like(y, 100.0), ann=0.95, f1=0.95, seed_y=100.0)
    r2 = _make_curve_rec(lambda y: np.full_like(y, 101.0), ann=0.85, f1=0.88, seed_y=900.0)
    # 85% shared stem twin (identical for y<1400, diverges 50px for y>=1400 -> 328px > 30px!)
    r3 = _make_curve_rec(lambda y: np.where(y < 1400.0, 100.0, 150.0), ann=0.90, f1=0.90, seed_y=1500.0)

    clusters = greedy_medoid_cluster([r1, r2, r3])
    assert len(clusters) == 2, f"Expected 2 clusters (dup merged, shared-stem kept), got {len(clusters)}"
    merged = [c for c in clusters if c["cluster_size"] == 2][0]
    assert merged["seed_y_span"] == 800.0
    assert merged["cycle_consistency"] > 0.95


def test_dynamic_features_and_backward_pruning_chimera() -> None:
    c_a = _make_curve_rec(lambda y: np.full_like(y, 100.0), ann=0.9, f1=0.9)
    c_b = _make_curve_rec(lambda y: np.full_like(y, 200.0), ann=0.9, f1=0.9)
    # Chimera: top half on 100, bottom half on 200
    c_chi = _make_curve_rec(lambda y: np.where(y < 864.0, 100.0, 200.0), ann=0.7, f1=0.7)

    c_a_c = greedy_medoid_cluster([c_a])[0]
    c_b_c = greedy_medoid_cluster([c_b])[0]
    c_chi_c = greedy_medoid_cluster([c_chi])[0]

    feats = compute_dynamic_features(c_chi_c, [c_a_c, c_b_c])
    assert len(feats) == len(DYNAMIC_FEATURE_NAMES)
    # union_cov_frac_4 of chimera given {A, B} must be ~1.0!
    assert feats[DYNAMIC_FEATURE_NAMES.index("union_cov_frac_4")] > 0.95

    # Scorer rewards exclusive length (>200px) and penalizes union_cov_frac_4 > 0.9
    def _mock_scorer(X: np.ndarray) -> np.ndarray:
        u4 = X[:, DYNAMIC_FEATURE_NAMES.index("union_cov_frac_4")]
        ex = X[:, DYNAMIC_FEATURE_NAMES.index("excl_len_6")]
        ann = X[:, DYNAMIC_FEATURE_NAMES.index("ann")]
        return np.where(u4 > 0.85, -0.5, 0.3 * ann + 0.0002 * ex)

    # Even if chimera were picked first, backward pruning removes it once A and B are present!
    sel = greedy_select_with_backward_pruning([c_chi_c, c_a_c, c_b_c], _mock_scorer, tau_stop=0.0, tau_prune=0.0)
    assert len(sel) == 2
