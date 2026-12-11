"""Four-stream fusion for Phase 5 (`QueryInstanceTracks + MCF_k2 + C4b_c10 + C4b_ens`).

The frozen Phase 4b ranker consumes tracks and emits the 26 R1 / 40 (+6) R2
features. Phase 5 adds one new stream (per-window query instance masks) and
three fusion features that the ranker could not see before:

    query_p_obj             mask objectness of the query that produced the track
    query_mask_iou_with_c4b  symmetric 2-px coverage vs the best `c4b_c10` track
    n_agreeing_streams       distinct source tags overlapping this candidate

`add_fusion_features` computes the last two per window (interval/KD-tree
coverage, no GT), so training and inference share exactly one implementation.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
from scipy.spatial import cKDTree

from src.phase4_linker_ranker import (
    SOURCE_TAG_TO_CODE,
    s5_chains_to_candidate_tracks,
)

QUERY_SOURCE_TAG = "query_instance"
FUSION_FEATURE_NAMES: tuple[str, ...] = (
    "query_p_obj",
    "query_mask_iou_with_c4b",
    "n_agreeing_streams",
)
ALL_STREAM_TAGS: tuple[str, ...] = (
    QUERY_SOURCE_TAG,
    "mcf_k2",
    "c4b_c10",
    "c4b_ens",
)
# Keep Phase 4b codes and give the query stream its own distinct code.
SOURCE_TAG_TO_CODE.setdefault(QUERY_SOURCE_TAG, 5.0)


def curve_list_to_parts(curves: Sequence[Sequence[Any]]) -> list[list[np.ndarray]]:
    """`[[x,y] | None, ...]` per curve -> list of `(n,2)` parts."""
    out: list[list[np.ndarray]] = []
    for curve in curves:
        parts: list[np.ndarray] = []
        buf: list[Any] = []
        for item in curve:
            if item is None:
                if len(buf) >= 2:
                    parts.append(np.asarray(buf, dtype=np.float64))
                buf = []
            else:
                buf.append(item)
        if len(buf) >= 2:
            parts.append(np.asarray(buf, dtype=np.float64))
        if parts:
            out.append(parts)
    return out


def _chain_from_parts(parts: Sequence[np.ndarray], *, obj: float = 1.0) -> dict[str, Any]:
    arc = 0.0
    for p in parts:
        a = np.asarray(p, dtype=np.float64)
        if len(a) >= 2:
            arc += float(np.hypot(*np.diff(a, axis=0).T).sum())
    return {
        "parts": [np.asarray(p, dtype=np.float64) for p in parts if len(np.asarray(p)) >= 2],
        "arc": float(arc),
        "orig_mean_conf": float(np.clip(obj, 0.0, 1.0)),
        "mean_in_zone": 1.0,
        "mean_mult2": 0.0,
        "arc_ids": [],
    }


def build_query_tracks(
    curves: Sequence[Sequence[Any]],
    image: np.ndarray,
    *,
    c10_u8: np.ndarray,
    ens_u8: np.ndarray,
    in_zone_u8: np.ndarray,
    mult2_u8: np.ndarray,
    obj_scores: Sequence[float] | None = None,
    min_track_len: float = 60.0,
) -> list[dict[str, Any]]:
    """Decoded query curves -> ranker tracks with `source_tag == 'query_instance'`.

    Each curve is converted alone so `obj_scores[i]` stays attached to the
    right track even when the frozen converter drops a too-short chain.
    """
    parsed = curve_list_to_parts(curves)
    if obj_scores is None:
        obj_scores = [1.0] * len(parsed)
    if len(obj_scores) != len(parsed):
        raise ValueError(f"obj_scores length {len(obj_scores)} != curves {len(parsed)}")
    tracks: list[dict[str, Any]] = []
    for parts, obj in zip(parsed, obj_scores):
        chains = [_chain_from_parts(parts, obj=float(obj))]
        one = s5_chains_to_candidate_tracks(
            chains,
            image=image,
            prob_u8=c10_u8,
            ens_prob_u8=ens_u8,
            in_zone_u8=in_zone_u8,
            mult2_u8=mult2_u8,
            has_inzone=True,
            min_track_len=float(min_track_len),
            source_tag=QUERY_SOURCE_TAG,
        )
        for tr in one:
            tr["source_tag"] = QUERY_SOURCE_TAG
            tr["query_p_obj"] = float(obj)
        tracks.extend(one)
    return tracks


def _coverage(a: np.ndarray, b: np.ndarray, tau: float) -> tuple[float, float]:
    """Bidirectional fraction of points within `tau` pixels (symmetric coverage)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return 0.0, 0.0
    tree_a = cKDTree(a)
    tree_b = cKDTree(b)
    d_ab, _ = tree_b.query(a, distance_upper_bound=float(tau))
    d_ba, _ = tree_a.query(b, distance_upper_bound=float(tau))
    return float(np.isfinite(d_ab).mean()), float(np.isfinite(d_ba).mean())


def add_fusion_features(
    records: Sequence[dict[str, Any]],
    *,
    tau: float = 2.0,
    agree_iou: float = 0.55,
) -> None:
    """Attach `fusion_features` (in `FUSION_FEATURE_NAMES` order) to every candidate.

    `records` is either `win_records` from `build_window_training_data_for_well`
    or any list of `{"cands": [...]}` window records. Mutates in place.
    """
    for wr in records:
        cands = list(wr.get("cands", []))
        if not cands:
            continue
        tags = [str(c.get("source_tag") or "mcf_k2") for c in cands]
        pts = [np.asarray(c.get("pts_sampled", np.zeros((0, 2))), dtype=np.float64) for c in cands]
        c4_idx = [i for i, t in enumerate(tags) if t == "c4b_c10"]
        n = len(cands)
        iou_mat = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            iou_mat[i, i] = 1.0
            for j in range(i + 1, n):
                ca, cb = _coverage(pts[i], pts[j], tau)
                v = float(min(ca, cb))
                iou_mat[i, j] = iou_mat[j, i] = v
        for i, cand in enumerate(cands):
            p_obj = float(cand.get("query_p_obj", 0.0)) if tags[i] == QUERY_SOURCE_TAG else 0.0
            q_iou = float(max((iou_mat[i, j] for j in c4_idx), default=0.0))
            agree = {
                tags[j]
                for j in range(n)
                if j != i and float(iou_mat[i, j]) >= float(agree_iou)
            }
            agree.add(tags[i])
            cand["fusion_features"] = np.asarray(
                [p_obj, q_iou, float(len(agree))], dtype=np.float32
            )


def make_full_well_map_fn(
    maps: dict[str, np.ndarray],
    y_offsets: Sequence[int],
    *,
    scale: float = 1.0 / 255.0,
):
    """Window `map_fn` backed by already-computed full-well `p4b` maps.

    The `phase4b` pipeline already ran both probability nets for the c4b
    streams. Reusing those uint8 maps avoids a second full v2 pass; Phase 5
    expects `[c10, valley, mult2]` in `[0, 1]`, hence the `1/255` scale.
    """
    offsets = [int(y) for y in y_offsets]
    state = {"i": 0}

    def _maps(rgb: np.ndarray, rel_u8: np.ndarray) -> np.ndarray:
        y0 = offsets[min(state["i"], len(offsets) - 1)] if offsets else 0
        state["i"] += 1
        hh = int(rgb.shape[0])
        ww = int(rel_u8.reshape(-1).shape[0])
        # Slice before float conversion: a full-well float32 triple is ~840 MB.
        out = np.empty((3, hh, ww), dtype=np.float32)
        out[0] = np.asarray(maps["v2_c10"])[y0 : y0 + hh, :ww]
        out[1] = np.asarray(maps["valley_u8"])[y0 : y0 + hh, :ww]
        out[2] = np.asarray(maps["mult2_u8"])[y0 : y0 + hh, :ww]
        out *= float(scale)
        return out

    return _maps


def union_tracks(*streams: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Concatenate streams in a fixed order; identity is carried by `source_tag`."""
    out: list[dict[str, Any]] = []
    for stream in streams:
        out.extend(list(stream))
    return out


def build_infer_window_records(
    tracks: Sequence[dict[str, Any]],
    img_w: int,
    well_id: str,
    *,
    min_win_arc: float = 50.0,
) -> list[dict[str, Any]]:
    """GT-free window records for the ranker at inference time.

    `build_window_training_data_for_well` needs GT to know which windows are
    active; at inference we already know the traces, so candidates come
    straight from `extract_window_candidates` and `n_gt` stays 0 (unused by
    `predict_pack_with_ranker`).
    """
    from src.phase4_linker_ranker import extract_window_candidates

    win_cands = extract_window_candidates(list(tracks), img_w=int(img_w), min_win_arc=float(min_win_arc))
    records = [
        {"well_id": str(well_id), "k": int(k), "n_gt": 0, "cands": cands}
        for k, cands in sorted(win_cands.items())
        if cands
    ]
    add_fusion_features(records)
    return records


def split_streams(tracks: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group tracks by their four stream tags (useful for per-stream audits)."""
    out: dict[str, list[dict[str, Any]]] = {t: [] for t in ALL_STREAM_TAGS}
    for tr in tracks:
        tag = str(tr.get("source_tag") or "")
        out.setdefault(tag, []).append(tr)
    return out
