"""Unit tests for Phase 2c slot recycling, exact window forensics parity, and window-level dedup/cont."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import curve_pq

ROOT = Path(__file__).resolve().parents[1]
P2C_PATH = ROOT / "scripts" / "kaggle_phase2c_png_oracle_audit.py"
SYN_CSV = ROOT / "work" / "synthetic_b12.csv"


def _load_p2c():
    spec = importlib.util.spec_from_file_location("kaggle_phase2c_png_oracle_audit", P2C_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase2c_parses_cleanly():
    ast.parse(P2C_PATH.read_text(encoding="utf-8"), filename=str(P2C_PATH))


def test_slot_recycling_exact_on_synthetic_b12_and_horizontal_boundary():
    mod = _load_p2c()
    df = pd.read_csv(SYN_CSV, dtype={"id": str})
    packed_rows = []
    for r in df.itertuples(index=False):
        gt_c = json.loads(r.curves)
        c_slot, n_sl = mod.slice_and_pack_window_slots(gt_c, perm_seed=2026, round_decimals=2)
        assert 1 <= n_sl <= 300
        packed_rows.append({"id": r.id, "curves": json.dumps(c_slot, separators=(",", ":"))})
    sub_packed = pd.DataFrame(packed_rows)
    s_py = curve_pq.score(df, sub_packed, use_native=False)
    s_rs = curve_pq.score(df, sub_packed, use_native=True)
    assert abs(s_py - 1.0) < 1e-5
    assert abs(s_rs - 1.0) < 1e-5

    # Horizontal 800px jump sitting literally on y=1600.0 boundary must not bleed across windows
    c_horiz = [[[50, 1400], [50, 1600], [850, 1600], [850, 1800]]]
    c_packed, n_sl = mod.slice_and_pack_window_slots(c_horiz, perm_seed=7, round_decimals=2)
    assert n_sl == 1
    df_h = pd.DataFrame({
        "id": ["h0"],
        "curves": [json.dumps(c_horiz)],
        "zone": [json.dumps([[0, 1300, 1000, 1900]])],
        "Usage": ["Public"],
    })
    sub_h = pd.DataFrame({"id": ["h0"], "curves": [json.dumps(c_packed)]})
    assert abs(curve_pq.score(df_h, sub_h, use_native=False) - 1.0) < 1e-4


def test_window_dedup_and_continuation_improves_synthetic_pq():
    mod = _load_p2c()
    img = np.full((1600, 400, 3), 255, dtype=np.uint8)
    img[100:1501, 100:103] = (20, 40, 200)
    img[100:1501, 250:253] = (200, 40, 20)

    gt = [
        [[100, 100], [100, 1500]],
        [[250, 100], [250, 1500]],
    ]
    # pred has: full curve 0 + duplicate ghost fragment at x=101 + split curve 1 (60px gap at y=770..830)
    pred = [
        [[100, 100], [100, 1500]],
        [[101, 300], [101, 550]],  # dup_of_matched_gt -> must be dropped/merged by P3
        [[250, 100], [250, 770]],  # top half of curve 1
        [[250, 830], [250, 1500]], # bot half of curve 1 -> must reunite across None by P4
    ]
    zone = [[0, 0, 400, 1600]]
    df = pd.DataFrame({"id": ["w0"], "curves": [json.dumps(gt)], "zone": [json.dumps(zone)], "Usage": ["Public"]})

    pq_raw = curve_pq.score(df, pd.DataFrame({"id": ["w0"], "curves": [json.dumps(pred)]}), use_native=False)
    p3a = mod.window_dedup_and_cont(pred, image=img, enable_dedup=True, merge_same_color_dup=False, enable_cont=False)
    pq_p3a = curve_pq.score(df, pd.DataFrame({"id": ["w0"], "curves": [json.dumps(p3a)]}), use_native=False)
    p4 = mod.window_dedup_and_cont(pred, image=img, enable_dedup=True, merge_same_color_dup=True, enable_cont=True)
    pq_p4 = curve_pq.score(df, pd.DataFrame({"id": ["w0"], "curves": [json.dumps(p4)]}), use_native=False)

    assert len(p3a) == 3  # duplicate dropped
    assert len(p4) == 2   # fragments merged
    assert pq_p3a > pq_raw
    assert pq_p4 > 0.99


def test_forensics_parity_and_missed_buckets():
    mod = _load_p2c()
    zone = np.array([[0.0, 400.0, 500.0, 3400.0]], dtype=np.float64)
    # Curve 0 matched; Curve 1 (1400px) split into two 400px pieces (each rec~0.29 => F~0.45 < 0.5, union rec~0.57 => F~0.73) -> 2_frag_linkable;
    # Curve 2 missing completely -> 6_offset_or_other
    gt = [
        [[80, 450], [80, 3150]],
        [[180, 1650], [180, 3050]],
        [[300, 1650], [300, 2400]],
    ]
    pred = [
        [[80, 450], [80, 3150]],
        [[180, 1650], [180, 2050]],
        [[180, 2650], [180, 3050]],
    ]
    res = mod.analyze_well_windows_exact(gt, pred, zone, fg_mask=None)
    df = pd.DataFrame({"id": ["w0"], "curves": [json.dumps(gt)], "zone": [json.dumps(zone.tolist())], "Usage": ["Public"]})
    sub = pd.DataFrame({"id": ["w0"], "curves": [json.dumps(pred)]})
    off_pq = curve_pq.score(df, sub, use_native=False)

    assert abs(res["well_pq"] - off_pq) < 1e-6
    assert res["missed_cnt"]["2_frag_linkable"] == 1
    assert res["missed_cnt"]["6_offset_or_other"] == 1
    assert res["spur_cnt"]["frag_of_unmatched_gt"] == 2
