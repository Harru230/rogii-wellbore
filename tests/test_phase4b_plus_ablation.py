"""Tests for `src/v2_extra_infer.py` and `scripts/kaggle_phase4b_plus_ablation.py`."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sys
import types

import cv2
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.kaggle_phase4b_plus_ablation import ARM_ORDER, run_phase4b_plus_ablation
from scripts.train_a100_convnext_v2 import flip_active_crops_v2_np
from src.v2_extra_infer import (
    MultiMapExtendedStripAccumulator,
    fuse_v2_dual_tangents_vtta,
    unflip_v2_dual_tangents_vflip,
)


def test_vflip_dual_tangent_equivariance() -> None:
    H, W = 96, 128
    rng = np.random.default_rng(123)
    ang_l = rng.uniform(-0.8, 0.2, size=(H, W))
    ang_r = rng.uniform(0.2, 0.8, size=(H, W))
    ul = np.stack([np.sin(ang_l), np.cos(ang_l)], axis=0).astype(np.float32)
    ur = np.stack([np.sin(ang_r), np.cos(ang_r)], axis=0).astype(np.float32)

    tg = np.zeros((1, 10, H, W), dtype=np.float32)
    tg[0, 6:8] = ul
    tg[0, 8:10] = ur
    x = np.zeros((1, H, W, 4), dtype=np.uint8)
    zm = np.ones((1, 3, H, W), dtype=np.uint8)
    hw = np.array([[H, W]], dtype=np.int16)

    _, tg_vf, _ = flip_active_crops_v2_np(x, tg, zm, hw, do_vflip=True, do_hflip=False)

    # Scale raw logits by random positive factors to test normalization invariance too.
    scale_vf = tg_vf[0, 6:10].copy()
    scale_vf[0:2] *= 2.5
    scale_vf[2:4] *= 0.4

    ul_rec, ur_rec = unflip_v2_dual_tangents_vflip(scale_vf)
    assert np.max(np.abs(ul_rec - ul)) < 1e-6
    assert np.max(np.abs(ur_rec - ur)) < 1e-6

    fused = fuse_v2_dual_tangents_vtta(tg[0, 6:10] * 1.7, scale_vf)
    assert np.max(np.abs(fused[0:2] - ul)) < 1e-6
    assert np.max(np.abs(fused[2:4] - ur)) < 1e-6


def test_extended_strip_accumulator_blending_and_unit_norm() -> None:
    H, W = 720, 900
    acc = MultiMapExtendedStripAccumulator(H=H, W=W, n_prob_maps=6, n_vec_pairs=2, ov=64, th=400, ramp_px=64, max_batch_tiles=2)

    u1 = np.array([0.6, 0.8], dtype=np.float32)
    u2 = np.array([-0.5, np.sqrt(0.75)], dtype=np.float32)
    tiles = [
        (0, 0, 464, 512, False, True, False, True),
        (0, 384, 464, 516, False, True, True, False),
        (336, 0, 384, 512, True, False, False, True),
        (336, 384, 384, 516, True, False, True, False),
    ]
    for y0, x0, hh, ww, tr, br, lr, rr in tiles:
        prob_logits = np.full((6, hh, ww), 2.0, dtype=np.float32)
        prob_logits[3] = -2.0
        vec_4hw = np.zeros((4, hh, ww), dtype=np.float32)
        vec_4hw[0] = u1[0]
        vec_4hw[1] = u1[1]
        vec_4hw[2] = u2[0]
        vec_4hw[3] = u2[1]
        acc.add_tile(y0, x0, prob_logits, vec_4hw, tr, br, lr, rr)
        if y0 > 0:
            acc.flush_up_to(y0 - 64)

    probs, tan_i8 = acc.finish()
    assert probs.shape == (6, H, W)
    assert probs.dtype == np.uint8
    assert tan_i8.shape == (4, H, W)
    assert tan_i8.dtype == np.int8

    # sigmoid(2.0) ~ 0.8808 -> ~225; sigmoid(-2.0) ~ 0.1192 -> ~30
    assert abs(int(probs[0, 350, 450]) - 225) <= 2
    assert abs(int(probs[3, 350, 450]) - 30) <= 2

    u1_rec = tan_i8[0:2, 350, 450].astype(np.float32) / 127.0
    u2_rec = tan_i8[2:4, 350, 450].astype(np.float32) / 127.0
    assert np.allclose(u1_rec, u1, atol=0.02)
    assert np.allclose(u2_rec, u2, atol=0.02)
    assert abs(float(np.hypot(u1_rec[0], u1_rec[1])) - 1.0) < 0.02
    assert abs(float(np.hypot(u2_rec[0], u2_rec[1])) - 1.0) < 0.02


class _TensorDuck:
    def __init__(self, arr: np.ndarray):
        self.arr = np.asarray(arr)

    @property
    def shape(self):
        return self.arr.shape

    def to(self, *args, **kwargs):
        return self

    def permute(self, *dims):
        return _TensorDuck(np.transpose(self.arr, dims))

    def float(self):
        return _TensorDuck(self.arr.astype(np.float32))

    def cpu(self):
        return self

    def numpy(self):
        return self.arr

    def __mul__(self, other):
        return _TensorDuck(self.arr * (other.arr if isinstance(other, _TensorDuck) else other))

    def __getitem__(self, item):
        return _TensorDuck(self.arr[item])


class _TinyV1Mock:
    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self

    def __call__(self, x):
        arr = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
        lum = arr[:, :3].mean(axis=1, keepdims=True)
        out = np.zeros((arr.shape[0], 4, arr.shape[2], arr.shape[3]), dtype=np.float32)
        out[:, 0:1] = (0.7 - lum) * 6.0
        return _TensorDuck(out)


class _TinyV2Mock:
    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self

    def __call__(self, x):
        arr = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
        lum = arr[:, :3].mean(axis=1, keepdims=True)
        B, _, H, W = arr.shape
        out = np.zeros((B, 10, H, W), dtype=np.float32)
        c_logit = (0.7 - lum[:, 0]) * 6.0
        out[:, 0] = c_logit
        out[:, 1] = c_logit
        out[:, 4] = 3.0
        out[:, 6] = 0.0
        out[:, 7] = 1.0
        out[:, 8] = 0.1
        out[:, 9] = 0.995
        return _TensorDuck(out)


def _install_mock_torch_if_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
        fake_torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(benchmark=False))
        fake_torch.from_numpy = lambda arr: _TensorDuck(arr)
        fake_torch.inference_mode = lambda: contextlib.nullcontext()
        fake_torch.autocast = lambda *a, **kw: contextlib.nullcontext()
        monkeypatch.setitem(sys.modules, "torch", fake_torch)


def _make_synthetic_well(img_path: Path, H: int = 1600, W: int = 400, seed: int = 0) -> tuple[str, str]:
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    ys = np.linspace(40.0, float(H - 40), 120)
    curves = []
    for x_off in (120.0, 260.0):
        xs = x_off + 18.0 * np.sin(ys / 120.0 + seed * 0.2) + rng.normal(0.0, 0.3, size=len(ys))
        pts = [[float(x), float(y)] for x, y in zip(xs, ys)]
        curves.append(pts)
        arr = np.rint(np.column_stack([xs, ys])).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [arr], isClosed=False, color=(20, 20, 20), thickness=3)
    cv2.imwrite(str(img_path), img)
    zone = [[0.0, 0.0, float(W), float(H)]]
    return json.dumps(curves), json.dumps(zone)


def test_run_phase4b_plus_ablation_synthetic_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mock_torch_if_missing(monkeypatch)
    data_root = tmp_path / "data"
    b11_dir = data_root / "train_images_b11"
    b12_dir = data_root / "train_images_b12"
    b11_dir.mkdir(parents=True)
    b12_dir.mkdir(parents=True)

    b11_rows = []
    for i in range(6):
        wid = f"b11_w{i:02d}"
        c_j, z_j = _make_synthetic_well(b11_dir / f"{wid}.tif", seed=10 + i)
        b11_rows.append({"id": wid, "curves": c_j, "zone": z_j})
    pd.DataFrame(b11_rows).to_csv(data_root / "train_curves_b11.csv", index=False)

    b12_rows = []
    for i in range(4):
        wid = f"b12_w{i:02d}"
        c_j, z_j = _make_synthetic_well(b12_dir / f"{wid}.tif", seed=50 + i)
        b12_rows.append({"id": wid, "curves": c_j, "zone": z_j})
    pd.DataFrame(b12_rows).to_csv(data_root / "train_curves_b12.csv", index=False)

    out_dir = tmp_path / "out"
    summary = run_phase4b_plus_ablation(
        out_dir=out_dir,
        data_root=data_root,
        m1_override=_TinyV1Mock(),
        m2_override=_TinyV2Mock(),
        cpu_workers=1,
        max_inflight=1,
        tile_batch=1,
        n_b11_limit=6,
        b12_limit=4,
        skip_sha_check=True,
    )

    assert summary["edge_feature_dims"] == {"base": 39, "plus": 45}
    assert summary["r2_feature_dims"] == {"base": 40, "plus": 46}
    assert summary["n_b11_train"] == 6
    assert summary["n_b12_dev_eval"] == 4
    for arm in ARM_ORDER:
        assert arm in summary["b11_oof"]
        assert "dual" in summary["b11_oof"][arm]
        assert "union" in summary["b11_oof"][arm]
    assert "dev280" in summary["cohorts"]
    assert "deltas_vs_base" in summary["cohorts"]["dev280"]
    assert (out_dir / "phase4b_plus_summary.json").is_file()
    assert (out_dir / "phase4b_plus_report.txt").is_file()
    assert (out_dir / "phase4b_plus_models.pkl").is_file()
    assert (out_dir / "claude_diagnostics_summary.json").is_file()
    assert (out_dir / "claude_diagnostics_report.txt").is_file()
    assert (out_dir / "progress_heartbeat.json").is_file()
    assert not (out_dir / "_ckpt_b11_step2_3.pkl").exists()
    assert not (out_dir / "_ckpt_dev280_results.pkl").exists()
    assert "b11_chimera_oracle" in summary["claude_diagnostics"]
    assert "ARM_0_base:union" in summary["claude_diagnostics"]["dev280_union"]


def test_vectorized_edge_enum_and_gt_label_parity() -> None:
    import math
    from scipy.spatial import cKDTree
    from src.phase4_linker_ranker import (
        EDGE_FEATURE_NAMES,
        _normalize_parsed_gt,
        _sample_v2_dual_tangents,
        enumerate_candidate_edges,
        extract_atomic_reeb_graph,
        label_candidate_edges_gt,
    )
    from src.curve_pq import TAU, _sample_curve

    H, W = 500, 300
    rng = np.random.default_rng(7)
    img = np.full((H, W, 3), 245, dtype=np.uint8)
    prob = np.zeros((H, W), dtype=np.uint8)
    valley = np.zeros((H, W), dtype=np.uint8)
    jump = (rng.uniform(0, 255, size=(H, W))).astype(np.uint8)
    tan_i8 = rng.integers(-100, 100, size=(4, H, W), dtype=np.int8)

    ys = np.linspace(20.0, 480.0, 40)
    curves = []
    for x0 in (90.0, 200.0):
        xs = x0 + 25.0 * np.sin(ys / 60.0)
        pts = np.column_stack([xs, ys])
        curves.append(pts.tolist())
        arr = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [arr], False, (30, 30, 30), thickness=3)
        cv2.polylines(prob, [arr], False, 230, thickness=3)
    # Create an intentional gap in the middle so type-1 gap edges are enumerated
    prob[235:255, :] = 0
    gt_c = json.dumps(curves)
    fg = prob >= 120
    graph = extract_atomic_reeb_graph(fg, image=img, prob_u8=prob, ens_prob_u8=prob, valley_u8=valley, min_arc_len=12.0)
    ce, X_vec = enumerate_candidate_edges(
        graph, image=img, prob_u8=prob, valley_u8=valley, jump_u8=jump, tan_i8=tan_i8, use_v2_extra=True
    )
    assert len(ce) > 0
    assert X_vec.shape == (len(ce), 45)

    # Scalar reference check on all 45 features for every candidate edge
    arcs = graph["arcs"]
    t_samp = np.linspace(0.06, 0.94, 16)
    n_base = len(EDGE_FEATURE_NAMES)
    tan_scale = 1.0 / 127.0
    for e_idx, (i, j, etype) in enumerate(ce):
        ai, aj = arcs[i], arcs[j]
        dy = aj["y_top"] - ai["y_bot"]
        dy_e = max(1.0, dy)
        dx_s = aj["x_top"] - ai["x_bot"]
        cd = math.hypot(dx_s, dy)
        xs = np.clip(np.rint(ai["x_bot"] + t_samp * dx_s).astype(np.int32), 0, W - 1)
        ys_b = np.clip(np.rint(ai["y_bot"] + t_samp * dy).astype(np.int32), 0, H - 1)
        p_b = prob[ys_b, xs].astype(np.float32) / 255.0
        assert abs(float(X_vec[e_idx, 26]) - float(p_b.mean())) < 1e-5
        assert abs(float(X_vec[e_idx, 27]) - float(p_b.min())) < 1e-5
        assert abs(float(X_vec[e_idx, 21]) - float(np.linalg.norm(ai["col_bot"] - aj["col_top"]))) < 1e-4
        assert abs(float(X_vec[e_idx, 22]) - float(np.linalg.norm(ai["lab_bot"] - aj["lab_top"]))) < 1e-4
        j_b = jump[ys_b, xs].astype(np.float32) / 255.0
        assert abs(float(X_vec[e_idx, n_base + 0]) - float(j_b.mean())) < 1e-5
        assert abs(float(X_vec[e_idx, n_base + 1]) - float(j_b.max())) < 1e-5
        if cd > 1e-3:
            dir_x, dir_y = dx_s / cd, dy / cd
            uli, uri = _sample_v2_dual_tangents(tan_i8, ai["x_bot"], ai["y_bot"], H, W, tan_scale)
            al_out = max(float(uli[0] * dir_x + uli[1] * dir_y), float(uri[0] * dir_x + uri[1] * dir_y))
            assert abs(float(X_vec[e_idx, n_base + 2]) - float(np.clip(al_out, -1.0, 1.0))) < 1e-5

    # Exact bit-for-bit parity on label_candidate_edges_gt vs unbatched reference
    y_batched = label_candidate_edges_gt(graph, ce, gt_c)
    gt_trees = [cKDTree(_sample_curve(arrs)[0], balanced_tree=False, compact_nodes=False) for arrs in _normalize_parsed_gt(gt_c)]
    cov_ref = np.zeros((len(arcs), len(gt_trees)), dtype=np.float32)
    for g_idx, gt_tree in enumerate(gt_trees):
        for a_idx, a in enumerate(arcs):
            dists, _ = gt_tree.query(_sample_curve([a["pts"]])[0], distance_upper_bound=TAU + 1e-6)
            cov_ref[a_idx, g_idx] = float(np.isfinite(dists).mean())
    covered = cov_ref >= 0.65
    topo_rank = graph["topo_rank"]
    gt_ranks = [sorted(topo_rank[a_idx] for a_idx in np.flatnonzero(covered[:, g_idx]).tolist() if arcs[a_idx]["arc"] >= 25.0) for g_idx in range(len(gt_trees))]
    y_ref = np.zeros(len(ce), dtype=np.int32)
    for e_idx, (i, j, _) in enumerate(ce):
        ri, rj = topo_rank[i], topo_rank[j]
        for g_idx in np.flatnonzero(covered[i] & covered[j]).tolist():
            lo = int(np.searchsorted(gt_ranks[g_idx], ri, side="right"))
            if not (lo < len(gt_ranks[g_idx]) and gt_ranks[g_idx][lo] < rj):
                y_ref[e_idx] = 1
                break
    assert np.array_equal(y_batched, y_ref)


def test_run_phase4b_plus_checkpoint_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mock_torch_if_missing(monkeypatch)
    data_root = tmp_path / "data"
    b11_dir = data_root / "train_images_b11"
    b12_dir = data_root / "train_images_b12"
    b11_dir.mkdir(parents=True)
    b12_dir.mkdir(parents=True)

    b11_rows = []
    for i in range(6):
        wid = f"b11_w{i:02d}"
        c_j, z_j = _make_synthetic_well(b11_dir / f"{wid}.tif", seed=10 + i)
        b11_rows.append({"id": wid, "curves": c_j, "zone": z_j})
    pd.DataFrame(b11_rows).to_csv(data_root / "train_curves_b11.csv", index=False)

    b12_rows = []
    for i in range(4):
        wid = f"b12_w{i:02d}"
        c_j, z_j = _make_synthetic_well(b12_dir / f"{wid}.tif", seed=50 + i)
        b12_rows.append({"id": wid, "curves": c_j, "zone": z_j})
    pd.DataFrame(b12_rows).to_csv(data_root / "train_curves_b12.csv", index=False)

    out_dir = tmp_path / "out_resume"
    s1 = run_phase4b_plus_ablation(
        out_dir=out_dir, data_root=data_root, m1_override=_TinyV1Mock(), m2_override=_TinyV2Mock(),
        cpu_workers=1, max_inflight=1, tile_batch=1, n_b11_limit=6, b12_limit=4, skip_sha_check=True,
    )
    assert s1["n_b12_dev_eval"] == 4
    assert not (out_dir / "_ckpt_b11_step2_3.pkl").exists()
    assert not (out_dir / "_ckpt_dev280_results.pkl").exists()
