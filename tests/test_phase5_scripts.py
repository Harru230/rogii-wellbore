"""CPU smoke tests for the Phase 5 script layer (fusion mock, self-train mix, parity, submission)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase4_linker_ranker import R2_FEATURE_NAMES, R2_FEATURE_NAMES_PLUS, WindowRanker2Round
from src.phase5_streams import FUSION_FEATURE_NAMES


def test_extra_features_are_appended_and_backward_compatible(tmp_path: Path) -> None:
    from scripts.train_phase5_fusion_ranker import make_mock_records

    records = make_mock_records(4, seed=7)
    ranker = WindowRanker2Round(seed=1, use_dup_clusters=True, extra_feature_names=FUSION_FEATURE_NAMES)
    oof = ranker.fit_oof(records, n_splits=2)
    assert len(oof) == sum(len(r["cands"]) for r in records)
    X2 = WindowRanker2Round.build_r2_features_from_r1_oof(
        records, oof, use_dup_clusters=True, extra_feature_names=FUSION_FEATURE_NAMES
    )
    assert X2.shape[1] == len(R2_FEATURE_NAMES_PLUS) + len(FUSION_FEATURE_NAMES)
    # Phase 4b contract unchanged.
    X2_base = WindowRanker2Round.build_r2_features_from_r1_oof(records, oof, use_dup_clusters=True)
    assert X2_base.shape[1] == len(R2_FEATURE_NAMES_PLUS)
    assert not hasattr(WindowRanker2Round(seed=1), "extra_feature_names") or (
        WindowRanker2Round(seed=1).extra_feature_names == ()
    )


def test_fusion_mock_runs_full_protocol(tmp_path: Path) -> None:
    from scripts.train_phase5_fusion_ranker import run_mock

    rep = run_mock(tmp_path)
    assert rep["n_b11"] == 48 and rep["n_b12"] == 30
    assert rep["n_r2_features"] == len(R2_FEATURE_NAMES) + 6 + len(FUSION_FEATURE_NAMES)
    assert (tmp_path / "phase5_fusion_mock_report.json").is_file()
    assert 0.0 <= rep["fusion_pq"] <= 1.0
    assert rep["nested"]["folds"]


def test_selftrain_mock_selects_window_and_mixes_30pct(tmp_path: Path) -> None:
    from scripts.phase5_selftrain import replay_mix, run_mock

    rep = run_mock(tmp_path)
    assert rep["n_kept"] >= 1
    assert (tmp_path / "pseudo_manifest.json").is_file()
    mix = replay_mix(list(range(30)), list(range(100, 110)), pseudo_fraction=0.30)
    share = sum(1 for x in mix if x >= 100) / len(mix)
    assert 0.15 <= share <= 0.40, share


def test_parity_mock_is_exact(tmp_path: Path) -> None:
    from scripts.audit_phase5_eval_sub_parity import run_mock

    rep = run_mock(4)
    assert rep["passed"] is True
    assert rep["max_abs_pq_diff"] == 0.0
    assert rep["n_agree"] == rep["n_wells"] == 4


def test_submission_smoke_resume_and_format_limits(tmp_path: Path) -> None:
    from scripts.kaggle_sub_phase5 import _smoke_synthetic

    rep = _smoke_synthetic(tmp_path)
    assert rep["passed"] is True
    assert rep["limits"]["ok"] is True
    assert rep["limits"]["n_empty"] == 0
    assert rep["n_new"] == 5 and rep["resumed"] == 5
    # A second run must resume, not duplicate rows.
    rep2 = _smoke_synthetic(tmp_path)
    assert rep2["n_new"] == 0 and rep2["resumed"] == 5
    with open(tmp_path / "partial_submission.jsonl") as f:
        assert len([ln for ln in f if ln.strip()]) == 5


def test_eval_curve_json_round_trip_is_stable() -> None:
    from src.phase5_infer import curves_to_json

    curves = [[[1.4, 2.6], [3.6, 4.4]]]
    once = json.loads(curves_to_json(curves))
    twice = json.loads(curves_to_json(once))
    assert once == twice == [[[1, 3], [4, 4]]]
    arr = np.asarray(twice[0])
    assert arr.shape == (2, 2) and arr[0, 0] == 1


def test_selftrain_select_pseudo_windows_handles_none_separated_curves(tmp_path: Path) -> None:
    from PIL import Image
    from scripts.phase5_selftrain import select_pseudo_windows
    from src.phase5_infer import ridge_predictor

    h, w = 400, 200
    yy, xx = np.mgrid[0:h, 0:w]
    # Two vertical parts separated by a y-gap (rows 150..240 empty) -> decode emits a None separator.
    centre = 80.0 + 25.0 * np.sin(yy / 40.0)
    ridge = np.exp(-((xx - centre) ** 2) / (2.0 * 1.4**2)).astype(np.float32)
    ridge[150:240, :] = 0.0
    img = np.full((h, w, 3), 250, dtype=np.uint8)
    img[:, :, 0] = np.clip(255.0 - 150.0 * ridge, 0, 255).astype(np.uint8)
    img_p = tmp_path / "gapped.png"
    Image.fromarray(img).save(img_p)
    well = {
        "wid": "gapped",
        "path": str(img_p),
        "height": h,
        "width": w,
        "zone": json.dumps([[0.0, 0.0, float(w), float(h)]]),
        "curves": "[]",
    }

    def map_fn(rgb, rel_u8):
        out = np.zeros((3, rgb.shape[0], rgb.shape[1]), dtype=np.float32)
        out[0] = ridge[: rgb.shape[0], : rgb.shape[1]]
        return out

    rep = select_pseudo_windows(
        [well],
        ridge_predictor(stride=4, channel=4, thr=0.45),
        map_fn,
        out_dir=tmp_path / "pseudo",
        min_r2=0.80,
        max_entropy=0.50,
    )
    assert rep["n_kept"] == 1


def test_standalone_eval_decision_rules_and_mock(tmp_path: Path) -> None:
    from scripts.eval_phase5_standalone import DEFAULT_MANIFEST, run_mock, standalone_decision

    assert standalone_decision(0.73) == "CONTINUE"
    assert standalone_decision(0.85) == "CONTINUE"
    assert standalone_decision(0.7299) == "AUX_STREAM_ONLY"
    assert standalone_decision(0.65) == "AUX_STREAM_ONLY"
    assert standalone_decision(0.6499) == "CONSIDER_STOP"

    manifest = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    assert 40 <= manifest["n_windows"] <= 100
    assert len(manifest["windows"]) == manifest["n_windows"]
    assert len(set(manifest["held_out_b11_wells"])) == manifest["n_wells"]

    out_p = tmp_path / "mock_eval.json"
    rep = run_mock(out_p)
    assert out_p.is_file()
    assert rep["checkpoints"][0]["summary"]["spurious_per_window"] == 1.0
    assert rep["checkpoints"][1]["summary"]["spurious_per_window"] == 0.0
    assert rep["checkpoints"][1]["summary"]["decision"] == "CONTINUE"


def test_fusion_cache_atomic_meta_legacy_and_determinism(tmp_path: Path) -> None:
    from scripts.train_phase5_fusion_ranker import (
        _atomic_pickle_dump,
        _compare_well_determinism,
        _load_excluded_b11_wells,
        _load_valid_b11_cache,
    )

    meta = {
        "schema_version": 2,
        "git_commit": "abc123",
        "phase5_weights_sha256": "p5sha",
        "v1_weights_sha256": "v1sha",
        "v2_weights_sha256": "v2sha",
        "window_h": 1600,
        "tta_vflip": False,
        "min_query_len": 60.0,
    }
    base_payload = {
        "wid": "w001",
        "img_w": 1200,
        "curves": "[]",
        "zone": "[]",
        "q_tracks": [{"query_p_obj": 0.91}],
        "graph": {},
        "cand_edges": [(0, 1)],
        "c10_tracks": [],
        "ens_tracks": [],
        "X_edge": np.ones((1, 4), dtype=np.float32),
        "meta": dict(meta),
    }
    p = tmp_path / "w001.pkl"
    _atomic_pickle_dump(p, base_payload)
    obj, status = _load_valid_b11_cache(p, "w001", meta)
    assert obj is not None and status == "ok"

    # Mismatched weight hash must invalidate cache
    bad_meta = dict(meta, phase5_weights_sha256="other")
    obj2, status2 = _load_valid_b11_cache(p, "w001", bad_meta)
    assert obj2 is None and status2.startswith("meta_mismatch:")

    # Legacy cache without meta is accepted only when allow_legacy=True
    legacy = {k: v for k, v in base_payload.items() if k not in ("meta", "X_edge")}
    lp = tmp_path / "w002.pkl"
    legacy["wid"] = "w002"
    _atomic_pickle_dump(lp, legacy)
    lobj, lstatus = _load_valid_b11_cache(lp, "w002", meta, allow_legacy=True)
    assert lobj is not None and lstatus == "legacy_ok"
    lobj_no, lstatus_no = _load_valid_b11_cache(lp, "w002", meta, allow_legacy=False)
    assert lobj_no is None and lstatus_no == "legacy_disallowed"

    # Determinism comparison
    cmp_ok = _compare_well_determinism(base_payload, dict(base_payload))
    assert cmp_ok["ok"] is True
    changed = dict(base_payload, q_tracks=[{"query_p_obj": 0.50}])
    cmp_bad = _compare_well_determinism(base_payload, changed)
    assert cmp_bad["ok"] is False and cmp_bad["diffs"]

    # Exclude manifest loader
    ex_p = tmp_path / "ex.json"
    ex_p.write_text(json.dumps({"held_out_b11_wells": ["a", "b"]}), encoding="utf-8")
    assert _load_excluded_b11_wells(str(ex_p)) == {"a", "b"}
