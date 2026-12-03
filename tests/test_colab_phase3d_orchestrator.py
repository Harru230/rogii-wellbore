from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

import scripts.colab_run_phase3d_eval_and_submit as orch
import scripts.kaggle_sub_phase3d_v1v2_c4b as sub3d


def _make_summary(overrides: dict[str, dict] | None = None) -> dict:
    base = {
        "D0_v1_c4b_ref": {"nested_pq": 0.7110, "fixed_074": 0.7110, "full_conf": 0.74},
        "D1_v2_c15_c4b": {"nested_pq": 0.7200, "fixed_074": 0.7200, "full_conf": 0.74},
        "D2_v2_c10_c4b": {"nested_pq": 0.7180, "fixed_074": 0.7180, "full_conf": 0.74},
        "D3_ens_c15_c4b": {"nested_pq": 0.7310, "fixed_074": 0.7310, "full_conf": 0.74},
        "D4_ens_mix_c4b": {"nested_pq": 0.7330, "fixed_074": 0.7330, "full_conf": 0.74},
        "D5_ens_c15_vsep": {"nested_pq": 0.7345, "fixed_074": 0.7345, "full_conf": 0.74},
        "D6_ens_c15_vsep_iz": {"nested_pq": 0.7360, "fixed_074": 0.7360, "full_conf": 0.74},
        "D7_ens_mix_vsep_iz": {"nested_pq": 0.7380, "fixed_074": 0.7380, "full_conf": 0.74},
        "D8_ens_mix_full_slot": {"nested_pq": 0.7395, "fixed_074": 0.7395, "full_conf": 0.78},
    }
    if overrides:
        for k, v in overrides.items():
            base[k].update(v)
    return {"stages": base}


def test_selective_zip_filters():
    assert orch.should_extract_train_b12_member("train_curves_b12.csv") is True
    assert orch.should_extract_train_b12_member("train_images_b12/w001.tif") is True
    assert orch.should_extract_train_b12_member("train_curves_b11.csv") is False
    assert orch.should_extract_train_b12_member("train_images_b01/w001.tif") is False
    assert orch.should_extract_train_b12_member("train_masks_b12/w001.png") is False
    assert orch.should_extract_train_b12_member("__MACOSX/train_images_b12/w001.tif") is False

    assert orch.should_extract_test_full_member("metric.py") is True
    assert orch.should_extract_test_full_member("metric_native.rs") is True
    assert orch.should_extract_test_full_member("sample_submission.csv") is True
    assert orch.should_extract_test_full_member("test_images_01/t001.tif") is True
    assert orch.should_extract_test_full_member("test_images_02/t251.tif") is True
    assert orch.should_extract_test_full_member("__MACOSX/test_images_01/t001.tif") is False


def test_choose_worker_profile():
    assert orch.choose_worker_profile(53.0, 12) == (6, 8, 6)
    assert orch.choose_worker_profile(53.0, 6) == (4, 6, 6)
    assert orch.choose_worker_profile(28.0, 8) == (3, 4, 6)
    assert orch.choose_worker_profile(12.7, 2) == (2, 3, 4)


def test_select_winning_submission_config_d8_and_upgrades():
    win_d8 = orch.select_winning_submission_config(_make_summary(), enforce_gates=True)
    assert win_d8["best_stage"] == "D8_ens_mix_full_slot"
    assert win_d8["blend_mode"] == "ens_mix"
    assert win_d8["sel_conf"] == 0.78
    assert win_d8["enable_slot_pack"] == 1
    assert win_d8["upgraded_slot_pack"] is False
    assert win_d8["should_submit"] is True

    win_d6_up = orch.select_winning_submission_config(
        _make_summary({"D6_ens_c15_vsep_iz": {"nested_pq": 0.7420, "full_conf": 0.78}}),
        enforce_gates=True,
    )
    assert win_d6_up["best_stage"] == "D6_ens_c15_vsep_iz"
    assert win_d6_up["blend_mode"] == "ens_c15"
    assert win_d6_up["enable_slot_pack"] == 1
    assert win_d6_up["upgraded_slot_pack"] is True

    win_d5_no_up = orch.select_winning_submission_config(
        _make_summary({
            "D5_ens_c15_vsep": {"nested_pq": 0.7430},
            "D8_ens_mix_full_slot": {"nested_pq": 0.7370},
        }),
        enforce_gates=True,
    )
    assert win_d5_no_up["best_stage"] == "D5_ens_c15_vsep"
    assert win_d5_no_up["enable_slot_pack"] == 0
    assert win_d5_no_up["upgraded_slot_pack"] is False


def test_select_winning_submission_config_gate_failure():
    with pytest.raises(AssertionError, match="drifted"):
        orch.select_winning_submission_config(
            _make_summary({"D0_v1_c4b_ref": {"nested_pq": 0.6800}}),
            enforce_gates=True,
        )


def test_choose_gpu_tile_batch():
    assert orch.choose_gpu_tile_batch(22.5, 6) == 12
    assert orch.choose_gpu_tile_batch(40.0, 6) == 12
    assert orch.choose_gpu_tile_batch(15.0, 6) == 8
    assert orch.choose_gpu_tile_batch(8.0, 4) == 4


def test_cross_row_strip_accumulator_exact_parity():
    rng = np.random.default_rng(2026)
    for H, W in ((2100, 900), (2500, 2400)):
        logits_full = rng.normal(0.0, 2.0, size=(2, H, W)).astype(np.float32)
        ys = list(range(0, H, sub3d.CORE_H))
        xs = list(range(0, W, sub3d.CORE_W))

        acc_ref = sub3d.MultiMapStripAccumulator(H, W, n_maps=2, ov=sub3d.OVERLAP, th=sub3d.CORE_H, max_batch_tiles=1)
        for yi, y in enumerate(ys):
            for xi, x in enumerate(xs):
                y0, x0 = max(0, y - sub3d.OVERLAP), max(0, x - sub3d.OVERLAP)
                y1, x1 = min(H, y + sub3d.CORE_H + sub3d.OVERLAP), min(W, x + sub3d.CORE_W + sub3d.OVERLAP)
                acc_ref.add_tile(
                    y0, x0, logits_full[:, y0:y1, x0:x1],
                    top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)),
                    left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                )
            acc_ref.flush_up_to(y + sub3d.CORE_H - sub3d.OVERLAP if yi + 1 < len(ys) else H)
        probs_single = acc_ref.finish()

        batch_sz = 8
        all_tiles = [(yi, y, xi, x) for yi, y in enumerate(ys) for xi, x in enumerate(xs)]
        acc_bat = sub3d.MultiMapStripAccumulator(H, W, n_maps=2, ov=sub3d.OVERLAP, th=sub3d.CORE_H, max_batch_tiles=batch_sz)
        for b0 in range(0, len(all_tiles), batch_sz):
            sel = all_tiles[b0:b0 + batch_sz]
            for yi, y, xi, x in sel:
                y0, x0 = max(0, y - sub3d.OVERLAP), max(0, x - sub3d.OVERLAP)
                y1, x1 = min(H, y + sub3d.CORE_H + sub3d.OVERLAP), min(W, x + sub3d.CORE_W + sub3d.OVERLAP)
                acc_bat.add_tile(
                    y0, x0, logits_full[:, y0:y1, x0:x1],
                    top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)),
                    left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                )
            nxt = b0 + len(sel)
            acc_bat.flush_up_to(max(0, all_tiles[nxt][1] - sub3d.OVERLAP) if nxt < len(all_tiles) else H)
        probs_batched = acc_bat.finish()

        assert np.array_equal(probs_batched, probs_single)


def test_d2_v2_c10_checkpoint_signature_preserved(tmp_path):
    cfg = {
        "blend_mode": "v2_c10",
        "sel_hi": 0.6,
        "sel_lo": 0.36,
        "sel_conf": 0.68,
        "use_valley_sep": False,
        "valley_alpha": 0.0,
        "use_in_zone": False,
        "min_in_zone": 0.0,
        "enable_slot_pack": True,
        "linear_rank": True,
    }
    v2_sha = "c4987bd4a4724be1ce90a9128e1e5078ba3ddcde275e1e8bad468e0ad51bcf20"
    sig = sub3d.compute_sub_config_signature(cfg, "unused", v2_sha)
    expected_payload = json.dumps({**cfg, "v1_sha": "unused", "v2_sha": v2_sha[:16]}, sort_keys=True, separators=(",", ":"))
    expected_sig = hashlib.sha256(expected_payload.encode("utf-8")).hexdigest()[:16]
    assert sig == expected_sig
    ckpt = tmp_path / "test_ckpt.jsonl"
    sub3d.append_sub_checkpoint_rows(ckpt, [("w1", "[[[1,2],[3,4]]]", 1)], sig)
    pred_map, counts = sub3d.load_sub_checkpoint(ckpt, sig)
    assert pred_map == {"w1": "[[[1,2],[3,4]]]"}
    assert counts == {"w1": 1}
