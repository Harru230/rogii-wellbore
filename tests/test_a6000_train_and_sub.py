"""Unit tests for A6000 full resnet34d training pipeline & Phase 1 single-buffer submission accumulator."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
A6000_PATH = ROOT / "scripts" / "train_a6000_resnet34d_full.py"
COLAB_PATH = ROOT / "scripts" / "colab_run_a100_resnet34d.py"
NB_PATH = ROOT / "notebooks" / "rogii_a100_colab_full.ipynb"
SUB_PATH = ROOT / "scripts" / "kaggle_sub_v1_phase1.py"
P1_PATH = ROOT / "scripts" / "kaggle_phase1_b12_ablation.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scripts_parse_cleanly():
    import json

    for path in (A6000_PATH, COLAB_PATH, SUB_PATH):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 4


def test_split_b12_cohorts_exact_disjoint_partition():
    mod = _load_module("train_a6000_resnet34d_full", A6000_PATH)
    sol_full = pd.DataFrame({"id": [f"w_{i:03d}" for i in range(415)], "curves": ["[]"] * 415})
    seen80, fresh200, dev280, holdout135 = mod.split_b12_cohorts(sol_full, seed=2026)

    assert len(seen80) == 80
    assert len(fresh200) == 200
    assert len(dev280) == 280
    assert len(holdout135) == 135

    s_ids = set(seen80["id"])
    f_ids = set(fresh200["id"])
    d_ids = set(dev280["id"])
    h_ids = set(holdout135["id"])

    assert s_ids.isdisjoint(f_ids)
    assert d_ids == (s_ids | f_ids)
    assert d_ids.isdisjoint(h_ids)
    assert (d_ids | h_ids) == set(sol_full["id"])

    ref_seen80 = sol_full.sample(80, random_state=2026)
    ref_fresh200 = sol_full[~sol_full["id"].isin(set(ref_seen80["id"]))].sample(200, random_state=2026)
    assert list(seen80["id"]) == list(ref_seen80["id"])
    assert list(fresh200["id"]) == list(ref_fresh200["id"])


def test_validate_train_batches_blocks_b11_and_b12():
    mod = _load_module("train_a6000_resnet34d_full", A6000_PATH)
    ok = mod.validate_train_batches([f"b{i:02d}" for i in range(1, 11)])
    assert len(ok) == 10 and ok[0] == "b01" and ok[-1] == "b10"

    with pytest.raises(ValueError, match="b11"):
        mod.validate_train_batches(["b01", "b11"])
    with pytest.raises(ValueError, match="b12"):
        mod.validate_train_batches(["b01", "b12"])


def test_resnet34d_uses_batchnorm_and_distinct_epoch_orders():
    mod = _load_module("train_a6000_resnet34d_full", A6000_PATH)
    src = A6000_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_resnet34d_unet")
    fn_src = ast.get_source_segment(src, fn_node)
    assert fn_src is not None
    assert "BatchNorm2d" in fn_src
    assert "GroupNorm" not in fn_src

    sig = inspect.signature(mod.build_crop_targets_f16)
    assert sig.parameters["sigma_c"].default == 1.5

    orders = mod.build_epoch_orders(100, 6, seed=2026)
    assert orders.shape == (6, 100)
    ref = np.arange(100)
    for ep in range(6):
        assert np.array_equal(np.sort(orders[ep]), ref)
        for ep2 in range(ep + 1, 6):
            assert not np.array_equal(orders[ep], orders[ep2])


def test_atomic_checkpoint_and_resume_schedule_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load_module("train_a6000_resnet34d_full", A6000_PATH)

    if "torch" not in sys.modules:
        def _fake_save(obj, f):
            with open(f, "wb") as fp:
                pickle.dump(obj, fp)

        def _fake_load(f):
            with open(f, "rb") as fp:
                return pickle.load(fp)

        fake_torch = types.SimpleNamespace(save=_fake_save, load=_fake_load)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

    n_wells, ep_n, epochs, chunk, cpw = 50, 50, 6, 16, 6
    total_steps, steps_per_ep = mod.compute_total_optimizer_steps(
        n_wells, ep_n, epochs, chunk, cpw, micro_batch=4, grad_accum=1, n_gpus=1
    )
    assert total_steps == epochs * steps_per_ep

    orders = mod.build_epoch_orders(n_wells, epochs, seed=2026)
    rng_a = np.random.default_rng(2026)

    # Uninterrupted reference across 2 epochs, recording chunk well-order & RNG draw at each chunk
    ref_trace = []
    sched_steps = 0
    for ep in range(2):
        order_w = orders[ep, :ep_n]
        chunk_starts = list(range(0, len(order_w), chunk))
        for ch_idx, c0 in enumerate(chunk_starts):
            w_slice = order_w[c0:c0 + chunk].tolist()
            draw = float(rng_a.random())
            n_crops = len(w_slice) * cpw
            sched_steps += (n_crops + 3) // 4
            ref_trace.append((ep, ch_idx, w_slice, draw, sched_steps))

    # Interrupted & saved atomically after ep=1, ch_idx=1 (so resume starts at ep=1, next_chunk=2)
    rng_b = np.random.default_rng(2026)
    resumed_trace = []
    sched_b = 0
    ckpt_p = tmp_path / "last.pt"
    for ep in range(2):
        order_w = orders[ep, :ep_n]
        chunk_starts = list(range(0, len(order_w), chunk))
        for ch_idx, c0 in enumerate(chunk_starts):
            w_slice = order_w[c0:c0 + chunk].tolist()
            draw = float(rng_b.random())
            n_crops = len(w_slice) * cpw
            sched_b += (n_crops + 3) // 4
            resumed_trace.append((ep, ch_idx, w_slice, draw, sched_b))
            if ep == 1 and ch_idx == 1:
                mod.atomic_torch_save(
                    {
                        "epoch": ep,
                        "next_chunk": ch_idx + 1,
                        "sched_steps": sched_b,
                        "total_steps": total_steps,
                        "order_epochs": orders,
                        "np_rng_state": rng_b.bit_generator.state,
                    },
                    ckpt_p,
                )
                break
        if ckpt_p.is_file():
            break

    assert ckpt_p.is_file()
    assert not Path(f"{ckpt_p}.tmp").exists()

    with open(ckpt_p, "rb") as fp:
        ckpt = pickle.load(fp) if "fake_torch" in locals() else sys.modules["torch"].load(ckpt_p, map_location="cpu", weights_only=False)
    assert ckpt["total_steps"] == total_steps
    rng_c = np.random.default_rng()
    rng_c.bit_generator.state = ckpt["np_rng_state"]
    sched_c = int(ckpt["sched_steps"])
    start_ep = int(ckpt["epoch"])
    start_ch = int(ckpt["next_chunk"])
    for ep in range(start_ep, 2):
        order_w = ckpt["order_epochs"][ep, :ep_n]
        chunk_starts = list(range(0, len(order_w), chunk))
        ch0 = start_ch if ep == start_ep else 0
        for ch_idx in range(ch0, len(chunk_starts)):
            c0 = chunk_starts[ch_idx]
            w_slice = order_w[c0:c0 + chunk].tolist()
            draw = float(rng_c.random())
            n_crops = len(w_slice) * cpw
            sched_c += (n_crops + 3) // 4
            resumed_trace.append((ep, ch_idx, w_slice, draw, sched_c))

    assert resumed_trace == ref_trace


def test_single_strip_accumulator_bit_exact_with_phase1_blend2x():
    sub_mod = _load_module("kaggle_sub_v1_phase1", SUB_PATH)
    p1_mod = _load_module("kaggle_phase1_b12_ablation", P1_PATH)

    H, W = 1600, 2200
    ov, th, tw = 64, 640, 1664
    rng = np.random.default_rng(42)
    yy, xx = np.meshgrid(np.linspace(-2.0, 2.0, H), np.linspace(-2.0, 2.0, W), indexing="ij")
    full_l1 = (np.sin(3.0 * yy) + 0.7 * np.cos(2.0 * xx) + 0.15 * rng.normal(size=(H, W))).astype(np.float64)
    full_l2 = (0.8 * full_l1 + 0.3 * np.cos(yy - xx)).astype(np.float64)

    acc_dual = p1_mod.BlendStripAccumulator(H, W, ov=ov, th=th, ramp_px=2 * ov)
    acc_single = sub_mod.BlendStripAccumulatorSingle(H, W, ov=ov, th=th, ramp_px=2 * ov)

    ys = list(range(0, H, th))
    xs = list(range(0, W, tw))
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            y0, x0 = max(0, y - ov), max(0, x - ov)
            y1, x1 = min(H, y + th + ov), min(W, x + tw + ov)
            t1 = full_l1[y0:y1, x0:x1]
            t2 = full_l2[y0:y1, x0:x1]
            tr, br, lr, rr = (yi > 0), (yi + 1 < len(ys)), (xi > 0), (xi + 1 < len(xs))
            acc_dual.add_tile(y0, x0, t1, t2, tr, br, lr, rr)
            acc_single.add_tile(y0, x0, t2, tr, br, lr, rr)
        y_flush = y + th - ov if yi + 1 < len(ys) else H
        acc_dual.flush_up_to(y_flush)
        acc_single.flush_up_to(y_flush)

    _, got_p1_blend2x = acc_dual.finish()
    got_single = acc_single.finish()
    assert np.array_equal(got_single, got_p1_blend2x)


def test_parse_args_and_smoke_flags(monkeypatch: pytest.MonkeyPatch):
    mod = _load_module("train_a6000_resnet34d_full", A6000_PATH)
    monkeypatch.setattr(sys, "argv", ["train_a6000_resnet34d_full.py"])
    args_def = mod.parse_args()
    assert args_def.stop_after_chunks == 0
    assert args_def.eval_limit == 0
    assert args_def.epochs == 6
    assert args_def.wells_per_epoch == 0

    monkeypatch.setattr(
        sys,
        "argv",
        ["train_a6000_resnet34d_full.py", "--stop-after-chunks", "3", "--eval-limit", "2"],
    )
    args_smoke = mod.parse_args()
    assert args_smoke.stop_after_chunks == 3
    assert args_smoke.eval_limit == 2


def test_compute_nested_split_ids_eval_limit_and_full_stratified():
    mod = _load_module("train_a6000_resnet34d_full", A6000_PATH)
    # Smoke mode (--eval-limit 2) must yield non-empty disjoint halves
    ha2, hb2 = mod.compute_nested_split_ids(["w0", "w1"], [], [], eval_limit=2)
    assert ha2 == {"w0"} and hb2 == {"w1"}

    # Full dev280 mode preserves 40/100 stratified split (140 -> 140)
    seen = [f"s_{i:02d}" for i in range(80)]
    fresh = [f"f_{i:03d}" for i in range(200)]
    ordered = seen + fresh
    ha_full, hb_full = mod.compute_nested_split_ids(ordered, seen, fresh, eval_limit=0)
    assert len(ha_full) == 140 and len(hb_full) == 140
    assert ha_full.isdisjoint(hb_full)
    assert (ha_full | hb_full) == set(ordered)


def test_compute_ema_vs_raw_max_diff():
    mod = _load_module("train_a6000_resnet34d_full", A6000_PATH)
    w_a = {"conv.weight": np.array([[1.0, 2.0]], dtype=np.float32), "bn.num_batches_tracked": np.array(10, dtype=np.int64)}
    w_b = {"conv.weight": np.array([[1.0, 2.0]], dtype=np.float32), "bn.num_batches_tracked": np.array(99, dtype=np.int64)}
    assert mod.compute_ema_vs_raw_max_diff(w_a, w_b) == 0.0

    w_c = {"conv.weight": np.array([[1.0, 2.25]], dtype=np.float32), "bn.num_batches_tracked": np.array(99, dtype=np.int64)}
    assert np.isclose(mod.compute_ema_vs_raw_max_diff(w_a, w_c), 0.25)


def test_atomic_save_rotates_last_prev_and_fallback_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load_module("train_a6000_resnet34d_full", A6000_PATH)
    if "torch" not in sys.modules:
        def _fake_save(obj, f):
            with open(f, "wb") as fp:
                pickle.dump(obj, fp)

        def _fake_load(f, map_location="cpu", weights_only=False):
            with open(f, "rb") as fp:
                return pickle.load(fp)

        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(save=_fake_save, load=_fake_load))

    last_p = tmp_path / "last.pt"
    prev_p = tmp_path / "last_prev.pt"
    ep2_p = tmp_path / "epoch_2.pt"

    mod.atomic_torch_save({"model": {"w": 1}, "raw_model": {"w": 1}, "tag": "step10"}, last_p)
    assert last_p.is_file() and not prev_p.exists()

    mod.atomic_torch_save({"model": {"w": 2}, "raw_model": {"w": 2}, "tag": "step20"}, last_p)
    assert last_p.is_file() and prev_p.is_file()

    _, ck_latest = mod.resolve_resume_checkpoint(tmp_path, auto_resume=True)
    assert ck_latest is not None and ck_latest["tag"] == "step20"

    # Corrupt last.pt -> auto_resume must fall back cleanly to last_prev.pt
    last_p.write_bytes(b"corrupted-partial-bytes")
    used_p, ck_prev = mod.resolve_resume_checkpoint(tmp_path, auto_resume=True)
    assert used_p == prev_p and ck_prev is not None and ck_prev["tag"] == "step10"

    # Corrupt last_prev.pt as well -> must fall back to highest epoch_*.pt
    prev_p.write_bytes(b"corrupted-too")
    mod.atomic_torch_save({"model": {"w": 3}, "raw_model": {"w": 3}, "tag": "ep1"}, tmp_path / "epoch_1.pt")
    mod.atomic_torch_save({"model": {"w": 4}, "raw_model": {"w": 4}, "tag": "ep2"}, ep2_p)
    used_ep, ck_ep = mod.resolve_resume_checkpoint(tmp_path, explicit_resume=str(last_p))
    assert used_ep == ep2_p and ck_ep is not None and ck_ep["tag"] == "ep2"


def test_colab_zip_member_filters():
    cmod = _load_module("colab_run_a100_resnet34d", COLAB_PATH)

    assert cmod.should_extract_train_member("train_curves_b01.csv") is True
    assert cmod.should_extract_train_member("train_curves_b10.csv") is True
    assert cmod.should_extract_train_member("train_curves_b12.csv") is True
    assert cmod.should_extract_train_member("train_images_b05/abc.tif") is True
    assert cmod.should_extract_train_member("nested/train_images_b12/xyz.tif") is True

    assert cmod.should_extract_train_member("train_images_b05/") is False
    assert cmod.should_extract_train_member("train_masks_b01/abc.png") is False
    assert cmod.should_extract_train_member("train_masks_b12/xyz.png") is False
    assert cmod.should_extract_train_member("train_curves_b11.csv") is False
    assert cmod.should_extract_train_member("train_images_b11/abc.tif") is False

    assert cmod.should_extract_test_member("metric.py") is True
    assert cmod.should_extract_test_member("metric_native.rs") is True
    assert cmod.should_extract_test_member("sample_submission.csv") is True
    assert cmod.should_extract_test_member("AGENTS.md") is True
    assert cmod.should_extract_test_member("test_images_01/003bf3a0.tif") is False
    assert cmod.should_extract_test_member("test_images_02/fff.tif") is False


def test_eval_spur_single_worker_on_synthetic_image(tmp_path: Path):
    import json
    import zlib
    from PIL import Image

    mod = _load_module("train_a6000_resnet34d_full", A6000_PATH)
    H, W = 128, 128
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    img[10:90, 60] = 20
    img_p = tmp_path / "w_synth.png"
    Image.fromarray(img).save(img_p)

    gt_curves = [[[60.0, 10.0], [60.0, 89.0]]]
    pred_curves = [[[60.0, 10.0], [60.0, 89.0]], [[20.0, 10.0], [40.0, 50.0], [20.0, 89.0]]]
    zone = [[0.0, 0.0, float(W), float(H)]]
    curves_z = zlib.compress(pickle.dumps(pred_curves, protocol=pickle.HIGHEST_PROTOCOL), level=1)

    wid, out = mod._eval_spur_single_worker(
        ("w_synth", str(img_p), json.dumps(gt_curves), json.dumps(zone), curves_z)
    )
    assert wid == "w_synth"
    assert out["n_windows"] == 1
    assert out["n_gt_win"] == 1
    assert out["n_pred_win"] == 2
    assert out["n_matched_win"] == 1
    assert out["bg_noise"] == 1


