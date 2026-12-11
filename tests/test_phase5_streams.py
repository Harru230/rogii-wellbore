"""CPU tests for the Phase 5 four-stream fusion helpers (`src/phase5_streams.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase5_streams import (
    FUSION_FEATURE_NAMES,
    QUERY_SOURCE_TAG,
    add_fusion_features,
    build_infer_window_records,
    build_query_tracks,
    curve_list_to_parts,
    split_streams,
    union_tracks,
)


def _maps(h: int = 640, w: int = 320):
    ridge = np.zeros((h, w), dtype=np.uint8)
    ridge[20:620, 80:104] = 220
    return {
        "v2_c10": ridge,
        "ens_mix": ridge,
        "valley_u8": ridge,
        "in_zone_u8": np.full((h, w), 255, dtype=np.uint8),
        "mult2_u8": np.full((h, w), 128, dtype=np.uint8),
    }


def _image(h: int = 640, w: int = 320) -> np.ndarray:
    img = np.full((h, w, 3), 250, dtype=np.uint8)
    img[20:620, 80:104] = 20
    return img


def test_curve_list_to_parts_splits_on_none() -> None:
    curves = [[[0, 0], [0, 10], None, [5, 10], [5, 20]], [[1, 1], [1, 2]]]
    parts = curve_list_to_parts(curves)
    assert len(parts) == 2
    assert [len(p) for p in parts[0]] == [2, 2]
    assert parts[0][1][0, 0] == 5.0


def test_build_query_tracks_sets_source_tag_and_objectness() -> None:
    maps = _maps()
    curves = [[[80.0, 20.0], [80.0, 620.0]], [[140.0, 20.0], [140.0, 620.0]]]
    tracks = build_query_tracks(
        curves,
        _image(),
        c10_u8=maps["v2_c10"],
        ens_u8=maps["ens_mix"],
        in_zone_u8=maps["in_zone_u8"],
        mult2_u8=maps["mult2_u8"],
        obj_scores=[0.91, 0.77],
    )
    assert len(tracks) == 2
    assert all(t["source_tag"] == QUERY_SOURCE_TAG for t in tracks)
    assert [t["query_p_obj"] for t in tracks] == [0.91, 0.77]
    # A too-short curve is dropped by the frozen converter, and its p_obj is
    # not glued to the next curve.
    short = [[[80.0, 20.0], [80.0, 30.0]], [[80.0, 20.0], [80.0, 620.0]]]
    only = build_query_tracks(
        short, _image(), c10_u8=maps["v2_c10"], ens_u8=maps["ens_mix"],
        in_zone_u8=maps["in_zone_u8"], mult2_u8=maps["mult2_u8"], obj_scores=[0.2, 0.99],
    )
    assert len(only) == 1 and only[0]["query_p_obj"] == 0.99


def test_add_fusion_features_marks_agreeing_streams() -> None:
    pts = np.asarray([[10.0, y] for y in range(20, 620, 4)])
    cands = [
        {"source_tag": "c4b_c10", "pts_sampled": pts, "query_p_obj": 0.0},
        {"source_tag": "query_instance", "pts_sampled": pts + 0.5, "query_p_obj": 0.93},
        {"source_tag": "mcf_k2", "pts_sampled": pts + 0.8, "query_p_obj": 0.0},
        {"source_tag": "c4b_ens", "pts_sampled": pts + 60.0, "query_p_obj": 0.0},
    ]
    add_fusion_features([{"cands": cands}])
    for c in cands:
        assert c["fusion_features"].shape == (len(FUSION_FEATURE_NAMES),)
    q = cands[1]["fusion_features"]
    assert q[0] == 0.93  # query_p_obj
    assert q[1] > 0.95  # near-perfect coverage vs c4b_c10
    assert q[2] >= 3.0  # query + mcf + c4b share the line; ens does not
    assert cands[0]["fusion_features"][0] == 0.0  # non-query streams carry no obj
    assert cands[3]["fusion_features"][2] < q[2]


def test_build_infer_window_records_has_no_gt_and_trees() -> None:
    maps = _maps()
    curves = [[[80.0, 20.0], [80.0, 620.0]], [[150.0, 20.0], [150.0, 620.0]]]
    tracks = build_query_tracks(
        curves, _image(), c10_u8=maps["v2_c10"], ens_u8=maps["ens_mix"],
        in_zone_u8=maps["in_zone_u8"], mult2_u8=maps["mult2_u8"],
    )
    recs = build_infer_window_records(tracks, 320, "mock")
    assert recs and all(r["n_gt"] == 0 for r in recs)
    assert all("fusion_features" in c for r in recs for c in r["cands"])


def test_make_full_well_map_fn_slices_and_scales() -> None:
    from src.phase5_streams import make_full_well_map_fn

    maps = _maps(h=200, w=64)
    maps["v2_c10"][:] = 0
    maps["v2_c10"][:100] = 10
    maps["v2_c10"][100:] = 220
    fn = make_full_well_map_fn(maps, [0, 100])
    rgb = np.zeros((100, 64, 3), dtype=np.uint8)
    rel = np.zeros((64,), dtype=np.uint8)
    first = fn(rgb, rel)
    second = fn(rgb, rel)
    assert first.shape == (3, 100, 64)
    assert first.dtype == np.float32
    assert np.isclose(first[0].max(), 10 / 255.0, atol=1e-6)
    assert np.isclose(second[0].max(), 220 / 255.0, atol=1e-6)
    # Extra calls clamp to the last offset instead of raising.
    assert fn(rgb, rel).shape == (3, 100, 64)


def test_union_and_split_streams_round_trip() -> None:
    a = [{"source_tag": "query_instance"}]
    b = [{"source_tag": "mcf_k2"}, {"source_tag": "c4b_c10"}]
    tracks = union_tracks(a, b)
    parts = split_streams(tracks)
    assert [len(parts[k]) for k in ("query_instance", "mcf_k2", "c4b_c10", "c4b_ens")] == [1, 1, 1, 0]
