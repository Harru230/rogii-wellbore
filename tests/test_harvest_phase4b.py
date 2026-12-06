"""Unit tests for Phase 4b result harvesting and DECISION_RULES.md logic."""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import harvest_phase4b as hp4b  # noqa: E402


def _make_summary(
    delta_vs_d4: float,
    p_vs_d4: float,
    jump_mean: float = 0.72,
    no_jump_mean: float = 0.74,
    selected_1se: str = "P4B_3_c10_rank2r",
) -> dict:
    d4_pq = 0.7300
    sel_pq = d4_pq + delta_vs_d4
    return {
        "selected_1se_stage": selected_1se,
        "repro": {"git_commit": "1d6ca8e00000"},
        "b11_oof_stats": {
            "P4B_2_mcf_k2": {"complexity_rank": 1, "pq": 0.7100, "marginal_se": 0.015, "diff_to_best": 0.025, "paired_se_vs_best": 0.008, "within_1se_paired": False},
            "P4B_3_c10_rank2r": {"complexity_rank": 2, "pq": 0.7330, "marginal_se": 0.014, "diff_to_best": 0.002, "paired_se_vs_best": 0.004, "within_1se_paired": True},
            "P4B_4_c4b_dual_rank2r": {"complexity_rank": 3, "pq": 0.7340, "marginal_se": 0.014, "diff_to_best": 0.001, "paired_se_vs_best": 0.003, "within_1se_paired": True},
            "P4B_5_full_union_rank2r": {"complexity_rank": 4, "pq": 0.7350, "marginal_se": 0.014, "diff_to_best": 0.000, "paired_se_vs_best": 0.000, "within_1se_paired": True},
        },
        "cohorts": {
            "dev280": {
                "P4B_1_d4_ens_ref": {"pq": d4_pq, "se": 0.0145, "ci": [0.7017, 0.7588], "pairs": 3.18, "missed": 1.36, "spur": 1.47},
                selected_1se: {
                    "pq": sel_pq, "se": 0.0140, "ci": [sel_pq - 0.028, sel_pq + 0.028],
                    "pairs": 3.25, "missed": 1.25, "spur": 0.45,
                    "delta_vs_d4": {"delta": delta_vs_d4, "se": 0.0030, "ci": [delta_vs_d4 - 0.006, delta_vs_d4 + 0.006], "p": p_vs_d4},
                },
            },
        },
        "jump_window_diagnostics": {
            "P4B_1_d4_ens_ref": {"n_jump_windows": 40, "n_no_jump_windows": 500, "jump_win_mean_pq": 0.70, "no_jump_win_mean_pq": 0.73, "jump_gt_recall": 0.68},
            "P4B_5_full_union_rank2r": {"n_jump_windows": 40, "n_no_jump_windows": 500, "jump_win_mean_pq": jump_mean, "no_jump_win_mean_pq": no_jump_mean, "jump_gt_recall": 0.71},
        },
    }


def test_decision_branches_and_override() -> None:
    dec_a = hp4b.evaluate_decision_rules(_make_summary(0.0150, 0.9990))
    assert dec_a["branch"] == "Branch A"
    assert dec_a["submit_gate_passed"] is True
    assert dec_a["jump_override_triggered"] is False

    dec_b = hp4b.evaluate_decision_rules(_make_summary(0.0060, 0.9850))
    assert dec_b["branch"] == "Branch B"
    assert dec_b["submit_gate_passed"] is True

    dec_c_low_delta = hp4b.evaluate_decision_rules(_make_summary(0.0020, 0.9900))
    assert dec_c_low_delta["branch"] == "Branch C"
    assert dec_c_low_delta["submit_gate_passed"] is False

    dec_c_low_p = hp4b.evaluate_decision_rules(_make_summary(0.0050, 0.9100))
    assert dec_c_low_p["branch"] == "Branch C"
    assert dec_c_low_p["submit_gate_passed"] is False

    dec_ov = hp4b.evaluate_decision_rules(_make_summary(0.0120, 0.9950, jump_mean=0.68, no_jump_mean=0.74))
    assert dec_ov["jump_override_triggered"] is True
    assert "OVERRIDE" in dec_ov["next_action_summary"]

    dec_no_ov = hp4b.evaluate_decision_rules(_make_summary(0.0120, 0.9950, jump_mean=0.70, no_jump_mean=0.74))
    assert dec_no_ov["jump_override_triggered"] is False


def test_markdown_formatting_and_pending_cli(tmp_path: Path) -> None:
    summary = _make_summary(0.0125, 0.9995)
    dec = hp4b.evaluate_decision_rules(summary)
    md = hp4b.format_experiments_markdown(summary, None, None, None, dec)
    assert "[b12-dev280-nested]" in md
    assert "train_curves_b12.csv" in md
    assert "curve_pq" in md
    assert "P4B_3_c10_rank2r" in md

    pending_dir = tmp_path / "pending"
    pending_dir.mkdir()
    (pending_dir / "phase4b_live_tail.txt").write_text("[b11_5maps] 50/180 wells\n", encoding="utf-8")
    assert hp4b.main(["--results-dir", str(pending_dir)]) == 2

    ready_dir = tmp_path / "ready"
    ready_dir.mkdir()
    (ready_dir / "phase4b_dev280_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    claude_out = tmp_path / "claude.md"
    exp_out = tmp_path / "exp.md"
    assert hp4b.main([
        "--results-dir", str(ready_dir),
        "--write-claude-md", str(claude_out),
        "--write-exp-snippet", str(exp_out),
    ]) == 0
    assert "Branch A" in claude_out.read_text(encoding="utf-8")
    assert "[b12-dev280-nested]" in exp_out.read_text(encoding="utf-8")
