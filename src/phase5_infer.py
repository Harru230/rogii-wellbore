"""Phase 5 whole-well inference core (`1600 px` scoring windows, optional V-flip TTA).

This module owns everything that can run without PyTorch:

* cut the well into metric windows (`plan_scoring_windows`, `1600*k`),
* crop the `+/- CONTEXT_PX` context, assemble the `7`-channel input,
* call an injected mask predictor (torch adapter lives in the CLI script),
* average masks over vertical-flip TTA,
* decode each window's masks to full-resolution curves and clip them to the
  *scored* band so overlapping context never duplicates a row,
* globalise to full-image `y`, then pack for the submission writer.

The injected interfaces keep the pipeline CPU/mock-testable:

    predictor(x7: float32[7,h,w]) -> {"mask_prob": float32[Q,h4,w4], "obj": float32[Q]}
    v2_map_fn(rgb: uint8[h,w,3], rel_x_u8: uint8[w]) -> float32[3,h,w]

`infer_well` is pure numpy except for the `cv2` calls already used by the
decoder in `src.window_query_segmenter`.
"""
from __future__ import annotations

import json
import math
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from src.window_query_segmenter import (
    CONTEXT_PX,
    INPUT_CHANNEL_NAMES,
    MASK_STRIDE,
    ScoringWindow,
    build_phase5_input,
    decode_masks_to_curves,
    globalize_parts,
    plan_scoring_windows,
    rel_x_values,
)

MaskPredictor = Callable[[np.ndarray], dict[str, Any]]
MapFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
GX_LUT_SCALE = 255.0


def pad_to_stride(x7: np.ndarray, stride: int = 32) -> tuple[np.ndarray, tuple[int, int]]:
    """Zero-pad `(7,h,w)` so ConvNeXt's `floor(h/4)` matches the GT `ceil(h/4)`."""
    c, h, w = x7.shape
    ph = int(math.ceil(h / stride)) * stride
    pw = int(math.ceil(w / stride)) * stride
    if (ph, pw) == (h, w):
        return np.ascontiguousarray(x7), (h, w)
    out = np.zeros((c, ph, pw), dtype=np.float32)
    out[:, :h, :w] = x7
    return out, (h, w)


def fuse_predictions(preds: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Average independent sigmoid masks and objectness over TTA passes."""
    if not preds:
        raise ValueError("fuse_predictions needs at least one prediction")
    probs = [np.asarray(p["mask_prob"], dtype=np.float32) for p in preds]
    objs = [np.asarray(p["obj"], dtype=np.float32).reshape(-1) for p in preds]
    shape = probs[0].shape
    if any(p.shape != shape for p in probs):
        raise ValueError(f"TTA mask shapes differ: {[p.shape for p in probs]}")
    return {
        "mask_prob": np.mean(probs, axis=0),
        "obj": np.mean(objs, axis=0),
        "n_passes": len(preds),
    }


def predict_window(
    predictor: MaskPredictor,
    x7: np.ndarray,
    *,
    tta_vflip: bool = False,
) -> dict[str, Any]:
    """Run one (or two) forward passes; the V-flip pass is flipped back before averaging."""
    preds = [predictor(x7)]
    if tta_vflip:
        flipped = np.ascontiguousarray(x7[:, ::-1, :])
        p = predictor(flipped)
        preds.append(
            {
                "mask_prob": np.asarray(p["mask_prob"])[:, ::-1, :],
                "obj": np.asarray(p["obj"]),
            }
        )
    return fuse_predictions(preds)


def numpy_select_masks(
    pred: dict[str, Any],
    *,
    obj_thr: float = 0.5,
    mask_thr: float = 0.45,
    min_area: int = 12,
    crop_hw: tuple[int, int] | None = None,
    return_indices: bool = False,
) -> list[Any]:
    """Torch-free twin of `select_query_masks` (same thresholds and crop semantics)."""
    prob = np.asarray(pred["mask_prob"], dtype=np.float32)
    obj = np.asarray(pred["obj"], dtype=np.float32).reshape(-1)
    if prob.ndim != 3:
        raise ValueError(f"mask_prob must be (Q,h,w), got {prob.shape}")
    h_keep, w_keep = prob.shape[1], prob.shape[2]
    if crop_hw is not None:
        h_keep = min(h_keep, int(math.ceil(int(crop_hw[0]) / MASK_STRIDE)))
        w_keep = min(w_keep, int(math.ceil(int(crop_hw[1]) / MASK_STRIDE)))
    out: list[np.ndarray] = []
    kept: list[int] = []
    for qi in range(prob.shape[0]):
        if qi < len(obj) and float(obj[qi]) < float(obj_thr):
            continue
        m = prob[qi, :h_keep, :w_keep] > float(mask_thr)
        if int(m.sum()) < int(min_area):
            continue
        out.append(m)
        kept.append(qi)
    return kept if return_indices else out


def clip_parts_to_band(parts: Sequence[np.ndarray], y_lo: float, y_hi: float) -> list[np.ndarray]:
    """Liang-Barsky-style y clip of polylines; keeps subpixel boundary points.

    Every scored row belongs to exactly one metric window even though the model
    sees `+/- CONTEXT_PX` of real context. Clipping the decoded pieces before
    globalising guarantees that the same-looking curve traced in the context of
    two neighbouring windows cannot be emitted twice.
    """
    if y_hi <= y_lo + 1e-6:
        return []
    out: list[list[list[float]]] = []
    for arr in parts:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim != 2 or len(a) < 2:
            continue
        for i in range(len(a) - 1):
            x0, y0 = float(a[i, 0]), float(a[i, 1])
            x1, y1 = float(a[i + 1, 0]), float(a[i + 1, 1])
            dy = y1 - y0
            if abs(dy) <= 1e-9:
                if y_lo - 1e-6 <= y0 <= y_hi + 1e-6:
                    q0 = [x0, min(y_hi, max(y_lo, y0))]
                    q1 = [x1, min(y_hi, max(y_lo, y1))]
                    if math.hypot(q1[0] - q0[0], q1[1] - q0[1]) > 1e-9:
                        if out and math.hypot(out[-1][-1][0] - q0[0], out[-1][-1][1] - q0[1]) < 1e-6:
                            out[-1].append(q1)
                        else:
                            out.append([q0, q1])
                continue
            ta, tb = (y_lo - y0) / dy, (y_hi - y0) / dy
            t0, t1 = max(0.0, min(ta, tb)), min(1.0, max(ta, tb))
            if t1 <= t0 + 1e-12:
                continue
            q0 = [x0 + t0 * (x1 - x0), y0 + t0 * dy]
            q1 = [x0 + t1 * (x1 - x0), y0 + t1 * dy]
            if math.hypot(q1[0] - q0[0], q1[1] - q0[1]) <= 1e-9:
                continue
            if out and math.hypot(out[-1][-1][0] - q0[0], out[-1][-1][1] - q0[1]) < 1e-6:
                out[-1].append(q1)
            else:
                out.append([q0, q1])
    return [np.asarray(p, dtype=np.float64) for p in out if len(p) >= 2]


def _split_curve_parts(curve: Sequence[Any]) -> list[np.ndarray]:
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
    return parts


def curve_parts(curve: Sequence[Any]) -> list[np.ndarray]:
    """Public separator-aware conversion; `None` only ever separates real parts."""
    return _split_curve_parts(curve)


def _seam_match_cost(
    a_parts: Sequence[np.ndarray],
    b_parts: Sequence[np.ndarray],
    *,
    seam_y: float,
    tau: float,
    max_dy: float,
) -> tuple[float, bool, bool] | None:
    """Cost of continuing chain `a` with piece `b` across a window seam.

    Returns `(dx, reverse_a, reverse_b)` or `None`. Both chain ends are
    considered because the row tracer does not fix an orientation. Only
    endpoints within `max_dy` rows of the seam and `tau` columns are eligible,
    which keeps shared-stem siblings from being glued to each other.
    """
    if not a_parts or not b_parts:
        return None
    a_arr = [np.asarray(p, dtype=np.float64) for p in (a_parts[0], a_parts[-1])]
    b_arr = [np.asarray(p, dtype=np.float64) for p in (b_parts[0], b_parts[-1])]
    best: tuple[float, bool, bool] | None = None
    for rev_a in (False, True):
        a_pt = a_arr[-1][-1] if not rev_a else a_arr[0][0]
        if abs(float(a_pt[1]) - float(seam_y)) > float(max_dy):
            continue
        for rev_b in (False, True):
            b_pt = b_arr[0][0] if not rev_b else b_arr[-1][-1]
            if abs(float(b_pt[1]) - float(seam_y)) > float(max_dy):
                continue
            dx = abs(float(b_pt[0]) - float(a_pt[0]))
            if dx <= float(tau) and (best is None or dx < best[0]):
                best = (dx, rev_a, rev_b)
    return best


def _reverse_chain(ch: dict[str, Any]) -> None:
    """Flip a chain's window and part order in place (tracer orientation is arbitrary).

    The chain occupies contiguous windows `[k0..k1]`, so a geometric reversal
    maps `k -> k0 + k1 - k`; keeping the keys fixed would put the top piece in
    the bottom window and break the next seam match.
    """
    pieces = ch["pieces"]
    if not pieces:
        return
    ks = sorted(pieces.keys())
    k0, k1 = ks[0], ks[-1]
    rev: dict[int, list[np.ndarray]] = {}
    for k in ks:
        rev[k0 + k1 - k] = [np.asarray(p, dtype=np.float64)[::-1] for p in reversed(pieces[k])]
    ch["pieces"] = rev
    last_k = max(rev.keys())
    ch["last_parts"] = rev[last_k]


def stitch_window_chains(
    pieces_by_window: dict[int, list[list[np.ndarray]]],
    *,
    window_h: float,
    tau: float = 8.0,
    max_dy: float = 4.0,
    objs_by_window: dict[int, list[float]] | None = None,
) -> list[dict[str, Any]]:
    """Chain per-window pieces into stable instance chains across `1600` seams.

    Query identity is local to a window, so the same physical curve is painted
    by different queries in window `k` and `k+1`. Without stitching the metric
    sees two half-curves and counts one as a duplicate. Pieces are matched only
    across the seam (endpoint within `max_dy` rows, `tau` columns), one-to-one,
    so shared stems with several branches keep their own identities. A piece
    may also be reversed by the tracer; the chain stores its canonical order.
    """
    chains: list[dict[str, Any]] = []
    prev: list[dict[str, Any]] = []
    for k in sorted(pieces_by_window.keys()):
        pieces = [p for p in pieces_by_window[k] if p]
        active: list[dict[str, Any]] = []
        used: set[int] = set()
        seam_y = float(k) * float(window_h) if k > 0 else None
        candidates: list[tuple[float, int, int, bool, bool]] = []
        if seam_y is not None and prev:
            for ci, ch in enumerate(prev):
                for pi, piece in enumerate(pieces):
                    cost = _seam_match_cost(ch["last_parts"], piece, seam_y=seam_y, tau=tau, max_dy=max_dy)
                    if cost is not None:
                        candidates.append((cost[0], ci, pi, cost[1], cost[2]))
        candidates.sort(key=lambda t: (t[0], t[1], t[2]))
        matched_chains: dict[int, int] = {}
        for _, ci, pi, rev_a, rev_b in candidates:
            if ci in matched_chains or pi in used:
                continue
            matched_chains[ci] = pi
            used.add(pi)
            ch = prev[ci]
            if rev_a:
                _reverse_chain(ch)
            piece = list(reversed(pieces[pi])) if rev_b else pieces[pi]
            ch["pieces"][k] = piece
            ch["last_parts"] = piece
            if objs_by_window is not None:
                ch.setdefault("objs", []).append(float(objs_by_window.get(k, [1.0] * len(pieces))[pi]))
            active.append(ch)
        for pi, piece in enumerate(pieces):
            if pi in used:
                continue
            ch = {"pieces": {k: piece}, "last_parts": piece, "objs": []}
            if objs_by_window is not None:
                ch["objs"].append(float(objs_by_window.get(k, [1.0] * len(pieces))[pi]))
            chains.append(ch)
            active.append(ch)
        # Chains that did not continue still exist but cannot match later seams.
        prev = active
    return chains


def chains_to_window_pieces(
    chains: Sequence[dict[str, Any]],
    n_windows: int,
) -> dict[int, list[list[np.ndarray]]]:
    """Identity-preserving `win_pieces` map for `pack_window_pieces_to_slots`.

    Every window gets one slot per chain (an empty list when that instance is
    absent), so slot `j` always means the same physical curve across windows.
    """
    out: dict[int, list[list[np.ndarray]]] = {}
    for k in range(int(n_windows)):
        out[k] = [list(ch["pieces"].get(k, [])) for ch in chains]
    return out


def chains_to_curves(
    chains: Sequence[dict[str, Any]],
    *,
    return_objs: bool = False,
):
    """Flatten chains to submission curves (`None` only between real parts).

    With `return_objs=True` also returns one objectness per emitted curve (a
    chain that yields no points is dropped, so the two lists stay aligned).
    """
    curves: list[list[Any]] = []
    objs: list[float] = []
    for ch in chains:
        row: list[Any] = []
        prev_pt: np.ndarray | None = None
        for k in sorted(ch["pieces"].keys()):
            for part in ch["pieces"][k]:
                a = np.asarray(part, dtype=np.float64)
                if len(a) < 2:
                    continue
                if row and prev_pt is not None:
                    gap = np.abs(a[0] - prev_pt)
                    if not (gap[0] <= 8.0 and gap[1] <= 4.0):
                        row.append(None)
                row.extend([float(x), float(y)] for x, y in a)
                prev_pt = a[-1]
        if row:
            curves.append(row)
            if return_objs:
                objs.append(float(np.mean(ch.get("objs", [1.0]))))
    return (curves, objs) if return_objs else curves


def infer_well(
    image: np.ndarray,
    zone: Any,
    predictor: MaskPredictor,
    map_fn: MapFn,
    *,
    window_h: int = 1600,
    context: int = CONTEXT_PX,
    tta_vflip: bool = False,
    obj_thr: float = 0.5,
    mask_thr: float = 0.45,
    min_area: int = 12,
    min_len: float = 50.0,
    return_diagnostics: bool = False,
    return_chains: bool = False,
):
    """Trace every metric window of one well and return stitched full-image curves.

    Curves are clipped to the scored band before `globalize_parts` (the seam row
    belongs to the later window only), then chained across `1600*k` seams, so
    the output is a clean union with neither duplicated context nor split
    instances.
    """
    img = np.asarray(image)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"image must be (H,W,3+), got {img.shape}")
    h, w = int(img.shape[0]), int(img.shape[1])
    windows = plan_scoring_windows(h, zone, window_h=window_h, context=context)
    rel_u8 = np.rint(rel_x_values(w) * GX_LUT_SCALE).astype(np.uint8)
    pieces_by_window: dict[int, list[list[np.ndarray]]] = {}
    objs_by_window: dict[int, list[float]] = {}
    diag_windows: list[dict[str, Any]] = []
    for wi, win in enumerate(windows):
        rgb = np.ascontiguousarray(img[win.y_ctx0 : win.y_ctx1, :, :3].astype(np.uint8))
        maps = np.asarray(map_fn(rgb, rel_u8), dtype=np.float32)
        if maps.shape[1:] != (win.height, w):
            raise ValueError(f"v2 maps {maps.shape} != window {(win.height, w)}")
        x7 = build_phase5_input(rgb, rel_u8, maps)
        pred = predict_window(predictor, x7, tta_vflip=tta_vflip)
        kept_q = numpy_select_masks(
            pred,
            obj_thr=obj_thr,
            mask_thr=mask_thr,
            min_area=min_area,
            crop_hw=(win.height, w),
            return_indices=True,
        )
        masks = numpy_select_masks(
            pred,
            obj_thr=obj_thr,
            mask_thr=mask_thr,
            min_area=min_area,
            crop_hw=(win.height, w),
        )
        q_obj = np.asarray(pred.get("obj", np.ones(len(masks))), dtype=np.float32).reshape(-1)
        local: list[list[Any]] = []
        curve_objs: list[float] = []
        for m, qi in zip(masks, kept_q):
            one = decode_masks_to_curves(
                [m],
                maps[0],
                mask_stride=MASK_STRIDE,
                mask_thr=mask_thr,
                min_len=min_len,
            )
            if not one:
                continue
            local.append(one[0])
            curve_objs.append(float(q_obj[qi]) if qi < len(q_obj) else 1.0)
        kept = 0
        band0 = float(win.score_offset)
        band1 = float(win.score_offset + (win.y_score1 - win.y_score0))
        is_last = wi + 1 == len(windows)
        if not is_last:
            band1 -= 1e-3  # seam row belongs to the next scored band only
        win_pieces: list[list[np.ndarray]] = []
        win_objs: list[float] = []
        for curve, obj_v in zip(local, curve_objs):
            parts = clip_parts_to_band(curve_parts(curve), band0, band1)
            parts = [p for p in parts if len(p) >= 2]
            if not parts:
                continue
            glob = globalize_parts(parts, win.y_ctx0)
            win_pieces.append(glob)
            win_objs.append(float(obj_v))
            kept += 1
        if win_pieces:
            pieces_by_window[win.index] = win_pieces
            objs_by_window[win.index] = win_objs
        diag_windows.append(
            {
                "index": win.index,
                "y_score0": win.y_score0,
                "y_score1": win.y_score1,
                "n_queries": int(np.asarray(pred["mask_prob"]).shape[0]),
                "n_masks": len(masks),
                "n_curves": kept,
                "n_passes": int(pred.get("n_passes", 1)),
            }
        )
    chains = stitch_window_chains(
        pieces_by_window,
        window_h=float(window_h),
        tau=8.0,
        max_dy=4.0,
        objs_by_window=objs_by_window,
    )
    curves, curve_objs = chains_to_curves(chains, return_objs=True)
    diag = {
        "height": h,
        "width": w,
        "n_windows": len(windows),
        "n_curves": len(curves),
        "n_chains": len(chains),
        "curve_objs": curve_objs,
        "tta_vflip": bool(tta_vflip),
        "windows": diag_windows,
    }
    if return_chains and return_diagnostics:
        return curves, chains, diag
    if return_chains:
        return curves, chains
    if return_diagnostics:
        return curves, diag
    return curves


def pack_chains_to_slots(chains: Sequence[dict[str, Any]], n_windows: int, *, window_h: int = 1600):
    """Identity-preserving submission packing built on the repo's slot packer."""
    from src.reeb_v9_fast import pack_window_pieces_to_slots

    win_pieces = chains_to_window_pieces(chains, n_windows)
    return pack_window_pieces_to_slots(win_pieces, round_decimals=0)


# --- Mock helpers (used by tests and the CLI `--mock` smoke) ----------------


def ridge_predictor(*, stride: int = MASK_STRIDE, channel: int = 4, thr: float = 0.5) -> MaskPredictor:
    """Deterministic predictor that returns the frozen `v2_c10` channel as one query.

    Useful for CPU/mock end-to-end tests: it is exactly flip-equivariant, so a
    V-flip TTA pass must not change the result.
    """

    def _predict(x7: np.ndarray) -> dict[str, Any]:
        ridge = np.asarray(x7[channel], dtype=np.float32)
        s = max(1, int(stride))
        h4 = max(1, int(math.ceil(ridge.shape[0] / s)))
        w4 = max(1, int(math.ceil(ridge.shape[1] / s)))
        # max-pool, not area-average: a 1-px ridge would otherwise vanish at
        # stride 4 and the mock would not represent a real decoder mask.
        padded = np.zeros((h4 * s, w4 * s), dtype=np.float32)
        padded[: ridge.shape[0], : ridge.shape[1]] = ridge
        small = padded.reshape(h4, s, w4, s).max(axis=(1, 3))
        mask = (small > float(thr)).astype(np.float32)
        return {"mask_prob": mask[None], "obj": np.ones(1, dtype=np.float32)}

    return _predict


def constant_map_fn(
    ridge: np.ndarray,
    *,
    width: int,
    y_offsets: Sequence[int] | None = None,
) -> MapFn:
    """Return a `v2_c10` ridge for every window plus neutral valley/mult2 maps.

    `y_offsets` must list each window's `y_ctx0` in call order; the mock then
    slices the same global ridge the real per-crop `compute_frozen_v2_maps`
    would have produced. Without it, every window sees the top of `ridge`.
    """
    r = np.asarray(ridge, dtype=np.float32)
    state = {"i": 0}

    def _maps(rgb: np.ndarray, rel_u8: np.ndarray) -> np.ndarray:
        hh = int(rgb.shape[0])
        ww = int(rel_u8.reshape(-1).shape[0])
        if y_offsets is not None:
            y0 = int(y_offsets[min(state["i"], len(y_offsets) - 1)])
        else:
            y0 = 0
        state["i"] += 1
        if r.shape[0] < y0 + hh or r.shape[1] < ww:
            raise ValueError(f"mock ridge {r.shape} smaller than window {(hh, ww)} at y0={y0}")
        out = np.zeros((3, hh, ww), dtype=np.float32)
        out[0] = r[y0 : y0 + hh, :ww]
        return out

    return _maps


def curves_to_json(curves: Sequence[Sequence[Any]], *, round_decimals: int | None = 0) -> str:
    """Compact submission JSON (`[[x,y] | None, ...]`) without leaving numpy types."""
    out: list[list[Any]] = []
    for curve in curves:
        row: list[Any] = []
        for item in curve:
            if item is None:
                row.append(None)
                continue
            x, y = float(item[0]), float(item[1])
            if round_decimals is None:
                row.append([x, y])
            else:
                row.append([int(round(x)), int(round(y))])
        if any(pt is not None for pt in row):
            out.append(row)
    return json.dumps(out, separators=(",", ":"))
