"""CPU-only tests for `scripts/train_phase5_query_inst.py` (no torch required)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_phase5_query_inst import (
    _curve_y_counts,
    _select_overfit_samples,
    build_window_index,
    collect_wells,
)


def _well(wid: str, width: int, height: int, n_curves: int) -> dict:
    curves = []
    for k in range(n_curves):
        x0 = 30.0 + 40.0 * k
        pts = [[x0, float(y)] for y in range(0, height, 8)]
        curves.append(pts)
    return {
        "wid": wid,
        "batch": "b01",
        "path": f"/tmp/{wid}.tif",
        "curves": json.dumps(curves),
        "zone": json.dumps([[0.0, 0.0, float(width), float(height)]]),
        "width": int(width),
        "height": int(height),
    }


def test_collect_wells_rejects_b11_and_b12() -> None:
    for bad in ("b11", "b12", "b01,b11"):
        with pytest.raises(ValueError):
            collect_wells("/nonexistent", tuple(bad.split(",")))


def test_curve_y_counts_counts_curves_per_band() -> None:
    parsed = [
        [np.array([[10.0, 0.0], [10.0, 100.0]])],
        [np.array([[20.0, 500.0], [20.0, 900.0]])],
        [np.array([[30.0, 1500.0], [30.0, 1700.0]])],
    ]
    assert _curve_y_counts(parsed, 0, 1600) == 3  # third curve starts at y=1500 inside the window
    assert _curve_y_counts(parsed, 1600, 3200) == 1
    assert _curve_y_counts(parsed, 3200, 4800) == 0


def test_build_window_index_weights_and_cache(tmp_path: Path) -> None:
    wells = [_well("w1", 200, 3300, 2), _well("w2", 200, 1000, 5)]
    idx = build_window_index(wells, tmp_path)
    assert idx["n_windows"] == 4  # 3 windows on the tall well + 1 on the small one
    assert idx["n_wells"] == 2
    assert len(idx["weights"]) == idx["n_windows"]
    assert max(idx["n_curves"]) == 5
    assert all(w >= 1.0 for w in idx["weights"])

    cache = tmp_path / "phase5_window_index.json"
    assert cache.is_file()
    again = build_window_index(wells, tmp_path)
    assert again["n_windows"] == idx["n_windows"]

    subset = build_window_index(wells, tmp_path, max_wells=1)
    assert subset["n_windows"] == 3  # tall well only
    full_again = build_window_index(wells, tmp_path, max_wells=0)
    assert full_again["n_windows"] == 4


def test_select_overfit_samples_is_a_stratified_mix(tmp_path: Path) -> None:
    wells = [_well("w1", 200, 3300, 1), _well("w2", 200, 3300, 4), _well("w3", 200, 3300, 7)]
    idx = build_window_index(wells, tmp_path)
    picks = _select_overfit_samples(wells, idx, 6)
    assert len(picks) == 6
    # The gate must not be only the 24-34 curve extremes: round-robin covers
    # the 1-2 / 3-4 / >=5 buckets.
    assert {p[0]["wid"] for p in picks} == {"w1", "w2", "w3"}
    assert all(isinstance(p[1], int) and isinstance(p[2], int) for p in picks)
    # `stratif=False` keeps the old hardest-first order (smoke timing pass).
    hard = _select_overfit_samples(wells, idx, 3, stratify=False)
    assert all(p[0]["wid"] == "w3" for p in hard)


def test_select_train_pool_is_deterministic_and_unique() -> None:
    from scripts.train_phase5_query_inst import _select_train_pool

    idx = {"n_windows": 1000, "weights": [1.0] * 1000}
    a = _select_train_pool(idx, 120, seed=7)
    b = _select_train_pool(idx, 120, seed=7)
    assert a == b
    assert len(a) == 120
    assert len(set(a)) == 120
    assert _select_train_pool(idx, 2000, seed=7).__len__() == 1000


def test_oracle_decode_pq_recovers_synthetic_gt() -> None:
    from src.window_query_segmenter import (
        ScoringWindow,
        build_window_instance_targets,
        rasterize_parts,
    )
    from scripts.train_phase5_query_inst import oracle_decode_pq

    h, w = 240, 200
    y = np.arange(10, h - 10, dtype=np.float64)
    curve = np.column_stack([40.0 + 0.4 * y, y])
    win = ScoringWindow(index=0, y_score0=0, y_score1=h, y_ctx0=0, y_ctx1=h)
    zone = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
    tgt = build_window_instance_targets([[curve]], zone, win, w)
    ridge = rasterize_parts([curve], h, w, stride=1, radius=1.2).astype(np.float32)
    well = {
        "wid": "synthetic",
        "width": w,
        "zone": json.dumps(zone.tolist()),
        "curves": json.dumps([curve.tolist()]),
    }
    pq, n_pred = oracle_decode_pq(tgt, ridge, win, well)
    assert n_pred == 1
    assert pq is not None and pq > 0.95


def test_effective_grad_accum_collapses_gate_modes() -> None:
    from scripts.train_phase5_query_inst import effective_grad_accum

    # A 300-step overfit run with grad_accum=8 did only 37 optimizer updates and
    # `dice` never moved. Gates must update on every step; train keeps 8.
    assert effective_grad_accum("overfit", 8) == 1
    assert effective_grad_accum("smoke", 8) == 1
    assert effective_grad_accum("train", 8) == 8
    assert effective_grad_accum("train", 0) == 1


def test_default_alloc_conf_disables_expandable_segments_on_wsl(monkeypatch) -> None:
    from scripts import train_phase5_query_inst as mod

    monkeypatch.setattr(mod.platform, "release", lambda: "5.15.90.1-microsoft-standard-WSL2")
    assert mod.default_alloc_conf() == "expandable_segments:False"
    monkeypatch.setattr(mod.platform, "release", lambda: "6.8.0-45-generic")
    assert mod.default_alloc_conf() == "expandable_segments:True"


def test_apply_alloc_conf_drops_inherited_expandable_on_wsl(monkeypatch) -> None:
    from scripts import train_phase5_query_inst as mod

    monkeypatch.setattr(mod.platform, "release", lambda: "5.15.90.1-microsoft-standard-WSL2")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:512")
    conf = mod.apply_alloc_conf()
    assert "expandable_segments:True" not in conf
    assert conf.endswith("expandable_segments:False")
    assert "max_split_size_mb:512" in conf
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == conf


def test_v2_disk_cache_roundtrip(tmp_path: Path) -> None:
    from scripts.train_phase5_query_inst import V2DiskCache

    cache = V2DiskCache(tmp_path / "c", budget_gb=1.0)
    maps = np.arange(3 * 8 * 10, dtype=np.uint8).reshape(3, 8, 10)
    rgb = np.full((8, 10, 3), 7, dtype=np.uint8)
    cache.put("w1_0_8_10", maps, rgb)
    got = cache.get("w1_0_8_10")
    assert got is not None
    assert np.array_equal(got[0], maps)
    assert np.array_equal(got[1], rgb)
    assert cache.get("missing") is None


def test_v2_disk_cache_evicts_oldest(tmp_path: Path) -> None:
    from scripts.train_phase5_query_inst import V2DiskCache

    cache = V2DiskCache(tmp_path / "c", budget_gb=1.0)
    maps = np.zeros((48, 48, 3), dtype=np.uint8)
    rgb = np.zeros((48, 48, 3), dtype=np.uint8)
    cache.put("a", maps, rgb)
    os.utime(cache._path("a"), (1, 1))
    cache.budget = cache.bytes  # room for exactly one file
    cache.put("b", maps, rgb)
    assert not cache._path("a").exists()
    assert cache._path("b").is_file()


def test_v2_disk_cache_zero_budget_disables_storage(tmp_path: Path) -> None:
    from scripts.train_phase5_query_inst import V2DiskCache

    cache = V2DiskCache(tmp_path / "c", budget_gb=0.0)
    maps = np.zeros((4, 4, 3), dtype=np.uint8)
    cache.put("a", maps, maps)
    assert cache.get("a") is None
    assert not list((tmp_path / "c").glob("*.npz"))


def test_bucket_hw_collapses_window_shapes() -> None:
    from scripts.train_phase5_query_inst import _bucket_hw

    assert _bucket_hw(1728, 3500) == (1728, 3584)
    assert _bucket_hw(1664, 3501) == (1728, 3584)
    assert _bucket_hw(464, 256) == (576, 256)
    for h, w in ((1, 1), (1600, 3584), (1729, 3585), (1728, 1024)):
        bh, bw = _bucket_hw(h, w)
        assert bh >= h and bw >= w
        assert bh % 32 == 0 and bw % 32 == 0


def test_build_window_index_invalidated_by_batches_or_well_ids(tmp_path: Path) -> None:
    wells = [_well("w1", 200, 1000, 2), _well("w2", 200, 1000, 2)]
    a = build_window_index(wells, tmp_path, batches=("b01",))
    assert a["batches"] == ["b01"]
    other = [_well("x1", 200, 1000, 2), _well("x2", 200, 1000, 2)]
    b = build_window_index(other, tmp_path, batches=("b01",))
    assert b["well_ids"] == a["well_ids"] and b["well_ids_sha"] != a["well_ids_sha"]
    c = build_window_index(other, tmp_path, batches=("b02",))
    assert c["batches"] == ["b02"]


def test_v2_disk_cache_overwrite_does_not_double_count_and_hit_refreshes_mtime(tmp_path: Path) -> None:
    from scripts.train_phase5_query_inst import V2DiskCache

    cache = V2DiskCache(tmp_path / "c", budget_gb=1.0)
    maps = np.zeros((3, 16, 16), dtype=np.uint8)
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    cache.put("a", maps, rgb)
    first = cache.bytes
    cache.put("a", maps, rgb)
    assert cache.bytes == first == cache._path("a").stat().st_size
    os.utime(cache._path("a"), (1, 1))
    assert cache.get("a") is not None
    assert cache._path("a").stat().st_mtime > 1_000_000


def test_read_rgb_crop_matches_pillow_and_falls_back(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    import scripts.train_phase5_query_inst as T

    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, size=(300, 64, 3), dtype=np.uint8)
    p = tmp_path / "t.tif"
    Image.fromarray(arr).save(p)
    want = arr[40:140]
    assert np.array_equal(T._read_rgb_crop(str(p), 40, 140, 64), want)

    # missing tifffile/zarr must silently use the Pillow path
    monkeypatch.setitem(sys.modules, "tifffile", None)
    assert np.array_equal(T._read_rgb_crop(str(p), 40, 140, 64), want)

    # non-RGB layout (gray) also falls back and is converted to RGB
    monkeypatch.undo()
    g = tmp_path / "g.tif"
    Image.fromarray(arr[:, :, 0]).save(g)
    got = T._read_rgb_crop(str(g), 10, 20, 64)
    assert got.shape == (10, 64, 3) and np.array_equal(got[:, :, 0], arr[10:20, :, 0])


def test_evaluate_windows_with_cached_input_never_decodes_tiff(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    import scripts.train_phase5_query_inst as T

    def boom(*a, **k):  # pragma: no cover - must not be reached
        raise AssertionError("TIFF/v2 path used for a cached window")

    monkeypatch.setattr(T, "_window_arrays", boom)
    monkeypatch.setattr(T, "_read_rgb_crop", boom)
    # Width 200 keeps both synthetic curves inside the well's zone (x=30, 70);
    # at width 64 the second one is clipped and only one GT curve survives.
    well = _well("w1", 200, 400, 2)
    x7 = np.zeros((7, 400, 200), dtype=np.float16)

    class Net(torch.nn.Module):
        def forward(self, x):
            b, _, h, w = x.shape
            return {
                "mask_logits": torch.full((b, 2, h // 4, w // 4), -9.0),
                "objectness_logits": torch.full((b, 2), -9.0),
            }

    out = T.evaluate_windows(Net(), "cpu", [(well, 0, 400, x7)], v2_model=None, v2_cache_dir=None)
    assert len(out) == 1 and out[0]["n_selected_masks"] == 0 and out[0]["n_gt_curves"] == 2


def test_train_augment_hflip_and_rgb_perm_preserve_rel_x_and_v2_channels() -> None:
    import scripts.train_phase5_query_inst as T
    from src.window_query_segmenter import ScoringWindow, build_window_instance_targets

    assert T.DEFAULT_EMA_DECAY == pytest.approx(0.995)
    rng = np.random.default_rng(123)
    x7 = np.zeros((7, 16, 32), dtype=np.float32)
    x7[0] = 0.1
    x7[1] = 0.5
    x7[2] = 0.9
    x7[3] = np.linspace(0.0, 1.0, 32, dtype=np.float32)[None, :]
    x7[4:] = 0.3
    before_rest = x7[3:].copy()
    T.augment_rgb_channels(x7, rng, p=1.0)
    assert np.array_equal(x7[3:], before_rest)
    assert sorted(float(x7[c, 0, 0]) for c in range(3)) == pytest.approx([0.1, 0.5, 0.9])

    # Horizontal mirror maps curve x=40 in width=200 to x=159 and flips target mask cleanly.
    w, h = 200, 240
    curve = [[np.column_stack([np.full(180, 40.0), np.arange(20, 200, dtype=np.float64)])]]
    zone = np.array([[0.0, 0.0, float(w - 1), float(h - 1)]], dtype=np.float64)
    win = ScoringWindow(index=0, y_score0=0, y_score1=h, y_ctx0=0, y_ctx1=h)
    orig_tgt = build_window_instance_targets(curve, zone, win, w)
    f_curves, f_zone = T._flip_curves_and_zone_h(curve, zone, w)
    flip_tgt = build_window_instance_targets(f_curves, f_zone, win, w)
    assert orig_tgt["n_curves"] == 1 and flip_tgt["n_curves"] == 1
    orig_x = float(np.nonzero(orig_tgt["masks"][0])[1].mean()) * 4.0
    flip_x = float(np.nonzero(flip_tgt["masks"][0])[1].mean()) * 4.0
    assert abs(orig_x - 40.0) <= 4.0 and abs(flip_x - 159.0) <= 4.0
