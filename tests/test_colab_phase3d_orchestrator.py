from __future__ import annotations

import pytest

import scripts.colab_run_phase3d_eval_and_submit as orch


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
