"""Phase 5 — Per-Window Query Instance Curve Segmenter (`1600 px` scoring windows).

Why this module exists
----------------------
`Phase 4a.2` showed the pixel/Reeb/MCF pipeline caps out at `0.8835` even on
perfect GT PNG masks: any bottom-up connected-component bottleneck merges
shared stems and crossings *before* the graph is built. `Curve-PQ` on the
other hand scores every global window `[1600*k, 1600*(k+1)]` completely
independently (`I1`, `I3`, `I5` in `STRATEGY_SYNTHESIS.md`). Phase 5 therefore
works directly in metric units:

* input  = one `1600`-row window with `+/- CONTEXT_PX` context, `7` channels
  `[R, G, B, rel_x] + frozen [v2_c10, v2_valley, v2_mult2]`,
* output = `N_QUERIES` independent instance masks (one sigmoid per query,
  never a softmax across queries) so two or more queries may legitimately
  paint the same shared stem (`I4`) and keep their own branch identity,
* decode = per-query mask -> polyline parts -> subpixel snap onto the `v2_c10`
  ridge -> `None`-separated parts packed per query.

Coordinate contract
-------------------
Windows are cut as `[y_ctx0, y_ctx1)` rows of the full-resolution image and
always keep the full image width `W`, so `x_global == x_local` and
`y_global == y_local + y_ctx0`. `globalize_parts` is the only place that adds
the offset, which makes the back-mapping exact for the submission writer.

This module is import-safe without PyTorch: every torch symbol is imported
inside the function that needs it, so the numpy half (windowing, targets,
tracing, snapping, scoring, overfit gate) runs and is tested on CPU-only hosts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from src.curve_pq import score_well

# --- Metric constants (must match `src/curve_pq.py`) -------------------------
WINDOW_H = 1600
STEP = 1.0
TAU = 4.0
MIN_LEN = 50.0

# --- Phase 5 constants ------------------------------------------------------
CONTEXT_PX = 64
N_QUERIES = 36
MASK_STRIDE = 4
DEFAULT_ATTN_STRIDES: tuple[int, ...] = (32,)
# Stride-16 memory is the fine-detail level (32x32 px per token at stride 32 vs
# 16x16 px); stride 32 keeps global context. Multi-scale = both levels, which
# removes the "stride-32 only" ceiling on close crossings and shared stems.
MULTISCALE_ATTN_STRIDES: tuple[int, ...] = (16, 32)
GT_MASK_RADIUS = 2.5
INPUT_CHANNEL_NAMES: tuple[str, ...] = (
    "r",
    "g",
    "b",
    "rel_x",
    "v2_c10",
    "v2_valley",
    "v2_mult2",
)
V2_FROZEN_CHANNELS: tuple[int, int, int] = (0, 2, 3)  # logits -> c10, valley, mult2
# Index (in `INPUT_CHANNEL_NAMES`) of the frozen v2 maps inside the 7ch input.
V2_INPUT_CHANNELS: tuple[int, int, int] = (4, 5, 6)
# Mask2Former samples a fixed set of points per matched mask so the loss does
# not depend on the decoder grid size. Curve bands are ~0.1 % of the grid, so a
# plain uniform sample would be ~99.9 % background; we stratify half the points
# onto GT foreground cells, which makes a plain mean a class-balanced estimate.
MASK_LOSS_NUM_POINTS = 12544
MASK_LOSS_FG_RATIO = 0.5


@dataclass(frozen=True)
class ScoringWindow:
    """One metric window; `y_score*` is scored, `y_ctx*` is fed to the model."""

    index: int
    y_score0: int
    y_score1: int
    y_ctx0: int
    y_ctx1: int

    @property
    def height(self) -> int:
        return self.y_ctx1 - self.y_ctx0

    @property
    def score_offset(self) -> int:
        return self.y_score0 - self.y_ctx0


# --- Windowing & coordinate mapping ----------------------------------------

def _as_zone_rects(zone: Any) -> np.ndarray:
    z = np.asarray(zone, dtype=np.float64)
    if z.ndim == 1:
        z = z.reshape(1, -1)
    if z.ndim != 2 or z.shape[1] != 4:
        raise ValueError(f"zone must be [x0, y0, x1, y1] rects, got shape {z.shape}")
    return z


def plan_scoring_windows(
    height: int,
    zone: Any,
    window_h: int = WINDOW_H,
    context: int = CONTEXT_PX,
) -> list[ScoringWindow]:
    """Metric windows touching the plot zone, cut exactly at `1600*k` (`I3`)."""
    h = int(height)
    if h <= 0:
        return []
    rects = _as_zone_rects(zone)
    y_lo, y_hi = float(rects[:, 1].min()), float(rects[:, 3].max())
    out: list[ScoringWindow] = []
    for k, ya in enumerate(range(0, h, int(window_h))):
        yb = min(h, ya + int(window_h))
        if yb <= ya:
            break
        if y_hi <= ya or y_lo >= yb:
            continue
        out.append(
            ScoringWindow(
                index=len(out),
                y_score0=int(ya),
                y_score1=int(yb),
                y_ctx0=int(max(0, ya - int(context))),
                y_ctx1=int(min(h, yb + int(context))),
            )
        )
    return out


def rel_x_values(width: int, dtype: np.dtype | type = np.float32) -> np.ndarray:
    """Normalized track x in `[0, 1]` (same convention as the `v2` 4th channel)."""
    w = int(width)
    if w <= 1:
        return np.zeros(max(1, w), dtype=dtype)
    return np.linspace(0.0, 1.0, w, dtype=dtype)


def globalize_parts(parts: Sequence[np.ndarray], y_offset: int) -> list[np.ndarray]:
    """Local window polylines -> full-image coordinates (exact, no rescaling)."""
    out: list[np.ndarray] = []
    for p in parts:
        a = np.asarray(p, dtype=np.float64)
        if a.size == 0:
            continue
        b = a.copy()
        b[:, 1] += float(y_offset)
        out.append(b)
    return out


# --- GT instance targets ---------------------------------------------------

def zone_mask(
    zone: Any,
    win: ScoringWindow,
    width: int,
    stride: int = MASK_STRIDE,
) -> np.ndarray:
    """Boolean plot-zone mask at decoder resolution for one window."""
    h4 = max(1, int(math.ceil(win.height / stride)))
    w4 = max(1, int(math.ceil(int(width) / stride)))
    out = np.zeros((h4, w4), dtype=bool)
    rects = _as_zone_rects(zone)
    for x0, y0, x1, y1 in rects:
        ya, yb = max(float(y0), win.y_ctx0), min(float(y1), win.y_ctx1)
        if yb <= ya:
            continue
        c0 = max(0, int(math.floor(x0 / stride)))
        c1 = min(w4, int(math.ceil(x1 / stride)) + 1)
        r0 = max(0, int(math.floor((ya - win.y_ctx0) / stride)))
        r1 = min(h4, int(math.ceil((yb - win.y_ctx0) / stride)) + 1)
        if c1 > c0 and r1 > r0:
            out[r0:r1, c0:c1] = True
    return out


def rasterize_parts(
    parts: Sequence[np.ndarray],
    height: int,
    width: int,
    stride: int = MASK_STRIDE,
    radius: float = GT_MASK_RADIUS,
) -> np.ndarray:
    """Rasterize a curve (list of parts) into a boolean band mask at `1/stride`."""
    h4 = max(1, int(math.ceil(height / stride)))
    w4 = max(1, int(math.ceil(width / stride)))
    acc = np.zeros((h4, w4), dtype=np.uint8)
    if radius > 0 and stride > 0:
        thick = max(1, int(round(2.0 * float(radius) / float(stride))))
    else:
        thick = 1
    for p in parts:
        a = np.asarray(p, dtype=np.float64)
        if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] != 2:
            continue
        pts = np.empty_like(a)
        pts[:, 0] = a[:, 0] / float(stride)
        pts[:, 1] = (a[:, 1]) / float(stride)
        if not np.isfinite(pts).all():
            continue
        if len(pts) == 1:
            cv2.circle(acc, (int(round(pts[0, 0])), int(round(pts[0, 1]))), max(0, thick // 2), 1, -1)
            continue
        cv2.polylines(
            acc,
            [np.round(pts).astype(np.int32)],
            isClosed=False,
            color=1,
            thickness=thick,
            lineType=cv2.LINE_8,
        )
    return acc.astype(bool)


def build_window_instance_targets(
    parsed_curves: Sequence[Sequence[np.ndarray]],
    zone: Any,
    win: ScoringWindow,
    width: int,
    stride: int = MASK_STRIDE,
    radius: float = GT_MASK_RADIUS,
) -> dict[str, Any]:
    """GT instance masks (`K, h/stride, w/stride`) + objectness + overlap + valid.

    `parsed_curves` uses the repo convention (`src/train_a100_convnext_v2.split_parts`):
    a list of curves, each curve a list of `(n, 2)` polyline parts.
    """
    valid = zone_mask(zone, win, width, stride=stride)
    band0 = int(max(0, math.floor((win.y_score0 - win.y_ctx0) / stride)))
    band1 = int(max(band0 + 1, math.ceil((win.y_score1 - win.y_ctx0) / stride)))
    rects = _as_zone_rects(zone)
    masks: list[np.ndarray] = []
    for curve_parts in parsed_curves:
        local = []
        for p in curve_parts:
            a = np.asarray(p, dtype=np.float64)
            if a.ndim == 2 and a.shape[0] >= 2:
                local.append(a - np.array([0.0, float(win.y_ctx0)]))
        if not local:
            continue
        mask = rasterize_parts(local, win.height, width, stride=stride, radius=radius)
        if not mask.any():
            continue
        # curve must touch the scored band *and* the plot zone
        if not mask[band0:min(band1, mask.shape[0])].any():
            continue
        ys, xs = np.nonzero(mask)
        gx = xs.astype(np.float64) * stride
        gy = ys.astype(np.float64) * stride + win.y_ctx0
        in_zone = np.zeros(len(gx), dtype=bool)
        for x0, y0, x1, y1 in rects:
            in_zone |= (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)
        if not in_zone.any():
            continue
        masks.append(mask)
    if masks:
        stack = np.stack(masks, axis=0).astype(np.float16)
    else:
        stack = np.zeros((0, max(1, int(math.ceil(win.height / stride))), max(1, int(math.ceil(width / stride)))), dtype=np.float16)
    overlap = np.zeros(stack.shape[1:], dtype=bool)
    if len(masks) >= 2:
        counts = np.zeros(stack.shape[1:], dtype=np.uint8)
        kern = np.ones((3, 3), dtype=np.uint8)
        for m in masks:
            counts += cv2.dilate(m.astype(np.uint8), kern, iterations=1)
        overlap = counts >= 2
    if masks:
        grown = cv2.dilate(stack.max(axis=0).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1)
    else:
        grown = np.zeros(stack.shape[1:], dtype=np.uint8)
    return {
        "masks": stack,
        "objectness": np.ones(len(masks), dtype=np.float32),
        "overlap": overlap.astype(np.float16),
        "valid": (valid | grown.astype(bool)).astype(np.float16),
        "n_curves": int(len(masks)),
        "score_band": (band0, min(band1, stack.shape[1])),
    }


# --- Mask -> polylines -----------------------------------------------------

def _row_runs(row: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(row)
    if idx.size == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[splits + 1]))
    ends = np.concatenate((idx[splits], [idx[-1]]))
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _clamp_to_run(x: float, s: int, e: int) -> float:
    return float(min(max(x, s), e))


def _trace_single_instance(
    m: np.ndarray,
    *,
    max_row_gap: int,
    max_dx: float,
    wide_run_px: int,
    min_points: int,
) -> list[np.ndarray]:
    """Trace ONE curve instance: each connected path is a single row-ordered polyline.

    * narrow run -> its centre `0.5 * (s + e)` (never clamped to the previous x,
      so a slanted band is followed on its centreline);
    * narrow run that is a local x-extremum (previous and next row both lie on
      the same side) -> the outer end of the run, so a sharp spike keeps its apex;
    * wide run (`>= wide_run_px`, a near-horizontal jump, spike or wrap seam) ->
      the two points `(entry, y) -> (far_end, y)` so the straight transition stays
      inside one part (`I1`, no `None`); consecutive rows of the same thick seam
      are merged into one segment.

    Runs are matched greedily (nearest first) to the live paths; a run farther
    than `max_dx` from every live path opens a new path, so an instance with
    several disjoint pieces still yields one part per piece.
    """
    rows = [int(y) for y in np.flatnonzero(m.any(axis=1))]
    runs_by_row = {y: _row_runs(m[y]) for y in rows}
    wide = int(wide_run_px)
    parts: list[np.ndarray] = []
    live: list[dict[str, Any]] = []

    def dist_to(x: float, run: tuple[int, int]) -> float:
        return 0.0 if run[0] <= x <= run[1] else min(abs(x - run[0]), abs(x - run[1]))

    def close(t: dict[str, Any]) -> None:
        # A part holding a seam is always kept: it carries the I1 transition.
        if len(t["pts"]) >= int(min_points) or (t["seam_seen"] and len(t["pts"]) >= 2):
            parts.append(np.asarray(t["pts"], dtype=np.float64))

    def emit(t: dict[str, Any], run: tuple[int, int], y: int, nxt_ref: float | None) -> None:
        s, e = run
        width = e - s + 1
        centre = 0.5 * (s + e)
        cur_x = t["x"]
        if width >= wide:
            seam = t["seam"]
            if (
                seam is not None
                and y - int(seam["y"]) <= 1
                and min(e, seam["e"]) - max(s, seam["s"]) + 1 >= 0.8 * min(width, seam["e"] - seam["s"] + 1)
            ):
                # Next row of the same thick seam: stretch the far end and centre
                # the two seam points on the merged rows. A 3-px horizontal line
                # covers mask rows 79/80/81; keeping the first row would place the
                # whole jump at full-res y=316 instead of its centre y=320, i.e.
                # exactly on the TAU=4 boundary of the metric.
                if seam["far_is_e"] and e > seam["e"]:
                    t["pts"][-1] = (float(e), t["pts"][-1][1])
                    t["x"] = float(e)
                    seam["e"] = e
                elif not seam["far_is_e"] and s < seam["s"]:
                    t["pts"][-1] = (float(s), t["pts"][-1][1])
                    t["x"] = float(s)
                    seam["s"] = s
                mid_y = 0.5 * (float(seam["y0"]) + float(y))
                t["pts"][-2] = (t["pts"][-2][0], mid_y)
                t["pts"][-1] = (t["pts"][-1][0], mid_y)
                seam["y"] = y
                t["y"] = y
                return
            if cur_x is None:
                far_is_e = nxt_ref is None or abs(nxt_ref - e) <= abs(nxt_ref - s)
                entry = float(s if far_is_e else e)
            elif s <= cur_x <= e:
                far_is_e = nxt_ref is None or abs(nxt_ref - e) <= abs(nxt_ref - s)
                entry = float(cur_x)
            else:
                far_is_e = abs(cur_x - s) <= abs(cur_x - e)
                entry = float(s if far_is_e else e)
            far = float(e if far_is_e else s)
            t["pts"].append((entry, float(y)))
            t["pts"].append((far, float(y)))
            t["x"] = far
            t["seam"] = {"y": y, "y0": y, "s": s, "e": e, "far_is_e": far_is_e}
            t["seam_seen"] = True
        else:
            x = centre
            if width >= 2 and cur_x is not None and nxt_ref is not None:
                if cur_x < centre - 0.75 and nxt_ref < centre - 0.75:
                    x = float(e)
                elif cur_x > centre + 0.75 and nxt_ref > centre + 0.75:
                    x = float(s)
            t["pts"].append((float(x), float(y)))
            t["x"] = float(x)
            t["seam"] = None
        t["y"] = y

    for k, y in enumerate(rows):
        still: list[dict[str, Any]] = []
        for t in live:
            if y - int(t["y"]) > int(max_row_gap):
                close(t)
            else:
                still.append(t)
        live = still
        nxt_runs = runs_by_row[rows[k + 1]] if k + 1 < len(rows) and rows[k + 1] - y <= int(max_row_gap) else []
        remaining = list(runs_by_row[y])
        while remaining:
            best: tuple[float, int, int] | None = None
            for ri, run in enumerate(remaining):
                for ti, t in enumerate(live):
                    d = 0.0 if t["x"] is None else dist_to(float(t["x"]), run)
                    if d <= float(max_dx) and (best is None or d < best[0]):
                        best = (d, ri, ti)
            if best is None:
                run = remaining.pop(0)
                t = {"pts": [], "x": None, "y": y, "seam": None, "seam_seen": False}
                live.append(t)
            else:
                run = remaining.pop(best[1])
                t = live[best[2]]
            nxt_ref: float | None = None
            if nxt_runs:
                centre = 0.5 * (run[0] + run[1])
                nr = min(nxt_runs, key=lambda r: dist_to(centre, r))
                nxt_ref = _clamp_to_run(centre, nr[0], nr[1])
            emit(t, run, y, nxt_ref)
    for t in live:
        close(t)
    return parts


def trace_mask_polylines(
    mask: np.ndarray,
    *,
    max_row_gap: int = 4,
    max_dx: float = 220.0,
    wide_run_px: int = 48,
    min_points: int = 6,
    single_instance: bool = True,
) -> list[np.ndarray]:
    """Binary mask -> polyline parts.

    `single_instance=True` (decoder default): the mask is ONE query instance, so
    it is traced as a single row-ordered path (`_trace_single_instance`).
    `single_instance=False` keeps the legacy multi-track tracker for a mask that
    paints several crossing curves at once.
    """
    m = np.asarray(mask).astype(bool)
    if m.ndim != 2 or not m.any():
        return []
    if not single_instance:
        return _trace_multi_track(
            m, max_row_gap=max_row_gap, max_dx=max_dx, wide_run_px=wide_run_px, min_points=min_points
        )
    parts = _trace_single_instance(
        m, max_row_gap=max_row_gap, max_dx=max_dx, wide_run_px=wide_run_px, min_points=min_points
    )
    return _join_adjacent_parts(parts, max_dy=4.0, max_dx=24.0)


def _trace_multi_track(
    mask: np.ndarray,
    *,
    max_row_gap: int = 4,
    max_dx: float = 220.0,
    wide_run_px: int = 48,
    min_points: int = 6,
) -> list[np.ndarray]:
    """Legacy multi-track row-run tracing for masks that hold several curves.

    Handles crossings: a wide merged run may be claimed by several tracks at
    once (their x is clamped into the run), so identity survives a junction.
    Wide runs (a near-horizontal jump) are additionally emitted as their own
    straight part, which keeps the `I1` transition segment in the prediction.
    """
    m = np.asarray(mask).astype(bool)
    if m.ndim != 2 or not m.any():
        return []
    h, w = m.shape
    tracks: list[dict[str, Any]] = []  # {"pts": [(x, y), ...], "x": float, "y": int}
    horizontal: list[np.ndarray] = []
    rows = np.flatnonzero(m.any(axis=1))

    for y in rows:
        y = int(y)
        runs = _row_runs(m[y])
        if not runs:
            continue
        for s, e in runs:
            if (e - s + 1) >= int(wide_run_px):
                horizontal.append(np.array([[float(s), float(y)], [float(e), float(y)]], dtype=np.float64))
        narrow = [(s, e) for s, e in runs if (e - s + 1) < int(wide_run_px)]
        live = [t for t in tracks if y - int(t["y"]) <= int(max_row_gap)]
        if not narrow:
            # keep live tracks straight through a pure-jump row
            for t in live:
                t["pts"].append((float(t["x"]), float(y)))
                t["y"] = y
            continue

        if not live:
            for s, e in narrow:
                tracks.append({"pts": [(0.5 * (s + e), float(y))], "x": 0.5 * (s + e), "y": y})
            continue

        cost = np.full((len(live), len(narrow)), 1e6, dtype=np.float64)
        for i, t in enumerate(live):
            for j, (s, e) in enumerate(narrow):
                if s <= t["x"] <= e:
                    d = 0.0
                else:
                    d = min(abs(t["x"] - s), abs(t["x"] - e))
                if d <= float(max_dx):
                    cost[i, j] = d
        rows_i, cols_j = _assign(cost, forbid=1e6)
        used: set[int] = set()
        matched_i: set[int] = set()
        for i, j in zip(rows_i, cols_j):
            s, e = narrow[j]
            x = float(min(max(live[i]["x"], s), e))
            live[i]["pts"].append((x, float(y)))
            live[i]["x"] = x
            live[i]["y"] = y
            used.add(int(j))
            matched_i.add(int(i))
        # merged crossing run: any other live track inside it keeps its identity too
        for j, (s, e) in enumerate(narrow):
            if (e - s + 1) < 6:
                continue
            for i, t in enumerate(live):
                if i in matched_i:
                    continue
                if s <= t["x"] <= e:
                    t["pts"].append((float(t["x"]), float(y)))
                    t["y"] = y
                    matched_i.add(i)
        for j, (s, e) in enumerate(narrow):
            if j not in used:
                tracks.append({"pts": [(0.5 * (s + e), float(y))], "x": 0.5 * (s + e), "y": y})

    parts = [np.asarray(t["pts"], dtype=np.float64) for t in tracks if len(t["pts"]) >= int(min_points)]
    parts.extend(_merge_horizontal_segments(horizontal))
    # A rasterised seam is ~2-3 rows thick, so allow a 4-row endpoint gap; the
    # 24-px x-gate still prevents unrelated parallel curves from being joined.
    return _join_adjacent_parts(parts, max_dy=4.0, max_dx=24.0)


def _merge_horizontal_segments(
    segments: list[np.ndarray],
    *,
    max_dy: float = 2.0,
) -> list[np.ndarray]:
    """Collapse the per-row wide-run seams of one jump into a single centreline.

    A thick near-horizontal transition paints several adjacent wide rows; left
    unmerged they become a zig-zag whose two endpoints both sit on the same
    side, so the seam can never be stitched to the two stubs and the decoded
    curve would need a `None` (`I1` violation). Grouping rows `<= max_dy`
    apart and averaging their extents yields one straight seam whose left and
    right endpoints are close to the stubs above/below.
    """
    if not segments:
        return []
    ordered = sorted(segments, key=lambda a: (float(a[0, 1]), float(a[0, 0])))
    groups: list[dict[str, Any]] = []
    for seg in ordered:
        a = np.asarray(seg, dtype=np.float64)
        if a.shape != (2, 2):
            continue
        y = float(a[0, 1])
        if groups and abs(y - float(groups[-1]["y1"])) <= float(max_dy):
            groups[-1]["segs"].append(a)
            groups[-1]["y1"] = y
        else:
            groups.append({"y1": y, "segs": [a]})
    out: list[np.ndarray] = []
    for g in groups:
        arrs = g["segs"]
        xs = np.concatenate([a[:, 0] for a in arrs])
        ys = np.concatenate([a[:, 1] for a in arrs])
        y_mid = float(np.median(ys))
        out.append(np.array([[float(xs.min()), y_mid], [float(xs.max()), y_mid]], dtype=np.float64))
    return out


def _assign(cost: np.ndarray, forbid: float) -> tuple[list[int], list[int]]:
    from scipy.optimize import linear_sum_assignment

    c = np.asarray(cost, dtype=np.float64)
    c = np.where(np.isfinite(c) & (c < forbid), c, 1e9)
    r, col = linear_sum_assignment(c)
    keep = c[r, col] < 1e8
    return [int(x) for x in r[keep]], [int(x) for x in col[keep]]


def _join_adjacent_parts(
    parts: list[np.ndarray],
    *,
    max_dy: float = 2.0,
    max_dx: float = 24.0,
    max_rounds: int = 64,
) -> list[np.ndarray]:
    """Concatenate truly adjacent parts (a wide jump seam and its stubs, `I1`).

    Only endpoint-continuous pairs are joined: a real wrap-around seam emitted
    by the wide-run branch sits `<= max_dy` rows and `<= max_dx` columns from
    each stub, so the joined curve keeps the straight transition segment and
    never inserts a `None` into it. Unrelated curves that merely end far apart
    in x (an `X` crossing) are never joined.
    """
    out = [np.asarray(p, dtype=np.float64) for p in parts if len(np.asarray(p)) >= 1]
    for _ in range(int(max_rounds)):
        best: tuple[float, float, int, int, bool, bool] | None = None
        for i, a in enumerate(out):
            for j, b in enumerate(out):
                if i == j or len(a) < 1 or len(b) < 1:
                    continue
                for rev_a in (False, True):
                    for rev_b in (False, True):
                        ea = a[-1] if not rev_a else a[0]
                        sb = b[0] if not rev_b else b[-1]
                        dy = abs(float(sb[1] - ea[1]))
                        dx = abs(float(sb[0] - ea[0]))
                        if dy > float(max_dy) or dx > float(max_dx):
                            continue
                        cand = (dy, dx, i, j, rev_a, rev_b)
                        if best is None or cand[:2] < best[:2]:
                            best = cand
        if best is None:
            break
        _, _, i, j, rev_a, rev_b = best
        a = out[i] if not rev_a else out[i][::-1]
        b = out[j] if not rev_b else out[j][::-1]
        merged = np.concatenate([a, b], axis=0)
        out = [out[k] for k in range(len(out)) if k not in (i, j)] + [merged]
    return out




def snap_parts_to_ridge(
    parts: Sequence[np.ndarray],
    ridge: np.ndarray,
    tau: float = TAU,
    min_prob: float = 0.20,
) -> list[np.ndarray]:
    """Pull every polyline point onto the local subpixel maximum of `ridge`.

    Vectorized per part: one `(n_rows, 2*tau+1)` gather on the ridge, then a
    parabolic refinement in x and y. `x` stays inside the visible track, so the
    global back-mapping (`x_global == x_local`) is preserved.
    """
    r = np.asarray(ridge, dtype=np.float32)
    if r.ndim != 2:
        raise ValueError("ridge must be a 2D probability map")
    h, w = r.shape
    k = int(max(1, math.floor(float(tau))))
    offs = np.arange(-k, k + 1, dtype=np.int64)
    out: list[np.ndarray] = []
    for p in parts:
        a = np.asarray(p, dtype=np.float64)
        if a.ndim != 2 or a.shape[0] == 0:
            continue
        b = a.copy()
        rows = np.clip(np.rint(b[:, 1]).astype(np.int64), 0, h - 1)
        cols = np.rint(b[:, 0]).astype(np.int64)
        idx = np.clip(cols[:, None] + offs[None, :], 0, w - 1)
        vals = r[rows[:, None], idx]
        best = np.argmax(vals, axis=1)
        peak = vals[np.arange(len(best)), best]
        jj = idx[np.arange(len(best)), best]
        dx = np.zeros(len(best), dtype=np.float64)
        inner = (jj > 0) & (jj < w - 1)
        if inner.any():
            c = jj[inner]
            lm = r[rows[inner], c - 1].astype(np.float64)
            cm = r[rows[inner], c].astype(np.float64)
            rm = r[rows[inner], c + 1].astype(np.float64)
            denom = lm - 2.0 * cm + rm
            ok = denom < -1e-9
            dxv = np.zeros_like(denom)
            dxv[ok] = 0.5 * (lm[ok] - rm[ok]) / denom[ok]
            dx[inner] = np.clip(dxv, -0.5, 0.5)
        dy = np.zeros(len(best), dtype=np.float64)
        inner_y = (rows > 0) & (rows < h - 1)
        if inner_y.any():
            ry = rows[inner_y]
            cx = jj[inner_y]
            um = r[ry - 1, cx].astype(np.float64)
            cm = r[ry, cx].astype(np.float64)
            dm = r[ry + 1, cx].astype(np.float64)
            denom = um - 2.0 * cm + dm
            ok = denom < -1e-9
            dyv = np.zeros_like(denom)
            dyv[ok] = 0.5 * (um[ok] - dm[ok]) / denom[ok]
            dy[inner_y] = np.clip(dyv, -0.5, 0.5)
        keep = peak > float(min_prob)
        b[:, 0] = np.where(keep, jj + dx, b[:, 0])
        b[:, 1] = np.where(keep, rows + dy, b[:, 1])
        out.append(b)
    return out


def polyline_length(parts: Sequence[np.ndarray]) -> float:
    total = 0.0
    for p in parts:
        a = np.asarray(p, dtype=np.float64)
        if len(a) >= 2:
            total += float(np.hypot(*np.diff(a, axis=0).T).sum())
    return total


def parts_to_curve(
    parts: Sequence[np.ndarray],
    *,
    min_len: float = MIN_LEN,
    round_decimals: int | None = None,
) -> list[Any] | None:
    """One prediction curve = its parts separated by `None` (no cross-gap link)."""
    kept = [np.asarray(p, dtype=np.float64) for p in parts if len(np.asarray(p)) >= 2]
    if not kept or polyline_length(kept) < float(min_len):
        return None
    curve: list[Any] = []
    for idx, p in enumerate(kept):
        if idx:
            curve.append(None)
        if round_decimals is not None:
            for x, y in p:
                curve.append([int(round(float(x))), int(round(float(y)))])
        else:
            for x, y in p:
                curve.append([float(x), float(y)])
    return curve


def decode_masks_to_curves(
    masks: Iterable[np.ndarray],
    ridge: np.ndarray,
    *,
    mask_stride: int = MASK_STRIDE,
    mask_thr: float = 0.45,
    tau: float = TAU,
    min_len: float = MIN_LEN,
) -> list[list[Any]]:
    """Binary masks at `1/mask_stride` -> full-resolution curves for `score_well`.

    The query decoder runs at `stride 4`; tracing happens at that cheap
    resolution and every point is scaled by `mask_stride` before the subpixel
    snap onto the full-resolution `v2_c10` ridge, so the back-mapping to
    window/metric pixels stays exact.
    """
    s = float(max(1, int(mask_stride)))
    curves: list[list[Any]] = []
    for m in masks:
        arr = np.asarray(m)
        binary = arr if arr.dtype == bool else (arr > float(mask_thr))
        if not binary.any():
            continue
        parts = trace_mask_polylines(
            binary,
            max_dx=220.0 / s,
            wide_run_px=max(8, int(round(48.0 / s))),
            min_points=max(3, int(round(6.0 / s))),
        )
        if s != 1.0:
            parts = [np.asarray(p, dtype=np.float64) * s for p in parts]
        parts = snap_parts_to_ridge(parts, ridge, tau=tau)
        curve = parts_to_curve(parts, min_len=min_len)
        if curve is not None:
            curves.append(curve)
    return curves


# --- Window scoring & overfit gate -----------------------------------------

def _normalize_metric_curves(curves: Sequence[Any]) -> list[list[np.ndarray]]:
    """Accept both repo-internal (`list[list[array]]`) and submission (`list[list[x, y] | None]`) curves."""
    out: list[list[np.ndarray]] = []
    for c in curves:
        if isinstance(c, np.ndarray):
            out.append([np.asarray(c, dtype=np.float64)])
            continue
        items = list(c)
        if items and all(isinstance(x, np.ndarray) for x in items):
            out.append([np.asarray(x, dtype=np.float64) for x in items])
            continue
        parts: list[np.ndarray] = []
        buf: list[Any] = []
        for item in items:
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


def score_window_pq(
    gt_parts: Sequence[Any],
    pred_curves: Sequence[Any],
    height: int,
    width: int,
    zone: Any | None = None,
) -> float | None:
    """`Curve-PQ` of one window using the unmodified official metric."""
    if zone is None:
        z = np.array([[0.0, 0.0, float(width), float(height)]], dtype=np.float64)
    else:
        z = np.asarray(zone, dtype=np.float64).reshape(-1, 4)
    return score_well(_normalize_metric_curves(gt_parts), _normalize_metric_curves(pred_curves), z)



def local_zone_rects(zone: Any, win: ScoringWindow, width: int) -> np.ndarray:
    """Plot-zone rects clipped to the scored band of `win`, in window-local y."""
    band0 = float(win.y_score0)
    band1 = float(win.y_score1)
    out: list[list[float]] = []
    for x0, y0, x1, y1 in _as_zone_rects(zone):
        ya, yb = max(float(y0), band0), min(float(y1), band1)
        if yb <= ya:
            continue
        out.append(
            [
                float(max(0.0, min(float(width), x0))),
                ya - float(win.y_ctx0),
                float(max(0.0, min(float(width), x1))),
                yb - float(win.y_ctx0),
            ]
        )
    return np.asarray(out, dtype=np.float64) if out else np.zeros((0, 4), dtype=np.float64)


def localize_curves(parsed_curves: Sequence[Sequence[np.ndarray]], y_offset: int) -> list[list[np.ndarray]]:
    """GT curves in full-image coords -> window-local polylines (inverse of `globalize_parts`)."""
    out: list[list[np.ndarray]] = []
    for curve in parsed_curves:
        parts = []
        for p in curve:
            a = np.asarray(p, dtype=np.float64)
            if a.ndim == 2 and a.shape[0] >= 2:
                parts.append(a - np.array([0.0, float(y_offset)]))
        if parts:
            out.append(parts)
    return out



def overfit_gate_decision(
    pq_by_window: Sequence[float | None],
    *,
    threshold: float = 0.90,
    min_windows: int = 10,
) -> dict[str, Any]:
    """Overfit sanity gate: mean train PQ on the tiny subset must clear `threshold`."""
    vals = [float(v) for v in pq_by_window if v is not None and np.isfinite(v)]
    mean = float(np.mean(vals)) if vals else 0.0
    return {
        "n_windows": len(vals),
        "mean_pq": mean,
        "threshold": float(threshold),
        "min_windows": int(min_windows),
        "passed": bool(len(vals) >= int(min_windows) and mean >= float(threshold)),
    }


# --- Torch: frozen v2 channels, model, loss, decode -----------------------

def load_frozen_v2_model(v2_weights: str, device: Any = "cuda"):
    """Load the `v2 convnext_tiny` EMA net as a frozen probability-map extractor."""
    import torch
    from scripts.train_a100_convnext_v2 import build_convnext_v2_unet

    net = build_convnext_v2_unet(pretrained=False)
    ckpt = torch.load(v2_weights, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    net.load_state_dict(state)
    net = net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def compute_frozen_v2_maps(
    v2_model: Any,
    rgb_u8: np.ndarray,
    rel_x_u8: np.ndarray,
    device: Any,
    *,
    tile_h: int = 512,
    context: int = 64,
    amp_dtype: str = "bfloat16",
) -> np.ndarray:
    """Tiled, no-grad `v2` pass -> `[c10, valley, mult2]` float16 maps in `[0, 1]`.

    Each tile is computed with `context` rows of real context above/below and
    only its centre is written back, so every output row comes from exactly one
    forward pass (no blend bookkeeping, no doubled-height crops). Cached maps
    are only worth it for the smoke/overfit subsets; the full training run
    recomputes them on the fly (a `1664 x 3500` float16 map triple is ~35 MB,
    so a full cache would need several TB).
    """
    import torch

    img = np.asarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    gx = np.asarray(rel_x_u8, dtype=np.uint8).reshape(w)
    th = int(max(64, tile_h))
    ctx = int(max(0, min(context, th)))
    dtype = getattr(torch, amp_dtype) if amp_dtype else None
    use_amp = str(device).startswith("cuda") and dtype is not None
    out = np.zeros((3, h, w), dtype=np.float32)
    for y0 in range(0, h, th):
        y1 = min(h, y0 + th)
        cy0, cy1 = max(0, y0 - ctx), min(h, y1 + ctx)
        crop = img[cy0:cy1]
        ch, cw = crop.shape[:2]
        x4 = np.empty((1, ch, cw, 4), dtype=np.uint8)
        x4[0, :, :, :3] = crop
        x4[0, :, :, 3] = gx[:cw][None, :]
        t = torch.from_numpy(x4).to(device).permute(0, 3, 1, 2).float() * (1.0 / 255.0)
        with torch.inference_mode():
            with (torch.autocast("cuda", dtype=dtype) if use_amp else _nullctx()):
                logits = v2_model(t)[0]
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        lo = y0 - cy0
        hi = lo + (y1 - y0)
        for k, chidx in enumerate(V2_FROZEN_CHANNELS):
            out[k, y0:y1] = probs[chidx, lo:hi]
    return np.clip(out, 0.0, 1.0).astype(np.float16)


def _cos_ramp(n: int, top: bool, bot: bool, ramp: int) -> np.ndarray:
    """Cosine edge ramp retained for callers that still blend tiles manually."""
    w = np.ones(int(n), dtype=np.float32)
    if ramp <= 0:
        return w
    k = min(int(ramp), int(n))
    t = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, k)))
    if top:
        w[:k] *= 0.05 + 0.95 * t
    if bot:
        w[-k:] *= 0.05 + 0.95 * t[::-1]
    return w


class _nullctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> bool:
        return False


def build_phase5_input(
    rgb: np.ndarray,
    rel_x_u8: np.ndarray,
    v2_maps: np.ndarray,
) -> np.ndarray:
    """Assemble the `7 x H x W` float32 input in `[0, 1]` (documented channel order)."""
    img = np.asarray(rgb, dtype=np.float32) / 255.0
    h, w = img.shape[:2]
    rx = np.asarray(rel_x_u8, dtype=np.float32).reshape(1, w) / 255.0
    rx = np.repeat(rx, h, axis=0)
    maps = np.asarray(v2_maps, dtype=np.float32)
    if maps.shape[1:] != (h, w):
        raise ValueError(f"v2 maps shape {maps.shape} does not match rgb {(h, w)}")
    return np.concatenate([img.transpose(2, 0, 1), rx[None], maps], axis=0)


def augment_v2_channels(
    x7: np.ndarray,
    rng: np.random.Generator,
    *,
    scale_range: tuple[float, float] = (0.85, 1.15),
    shift: float = 0.02,
    noise_std: float = 0.02,
    channel_drop_p: float = 0.10,
    channels: Sequence[int] = V2_INPUT_CHANNELS,
) -> np.ndarray:
    """Train-only jitter of the three frozen `v2` channels, in place.

    `v2_c10 / valley / mult2` are computed by an in-sample model (`b01..b10`),
    so Phase 5 sees maps that are sharper and cleaner than at test time. Small
    per-channel scale/shift/noise plus channel dropout forces the model to keep
    using RGB and makes the `v2` stack less of a shortcut. Inference and the
    overfit gate never call this.
    """
    x = np.asarray(x7)
    if not np.issubdtype(x.dtype, np.floating):
        raise TypeError(f"augment_v2_channels expects a float input, got {x.dtype}")
    lo, hi = float(scale_range[0]), float(scale_range[1])
    for ch in channels:
        if ch >= x.shape[0]:
            continue
        band = x[ch]
        band *= float(rng.uniform(lo, hi))
        band += float(rng.uniform(-shift, shift))
        if noise_std > 0.0:
            band += rng.standard_normal(band.shape, dtype=band.dtype) * float(noise_std)
        if channel_drop_p > 0.0 and rng.random() < float(channel_drop_p):
            band.fill(0.0)
        np.clip(band, 0.0, 1.0, out=band)
    return x


def estimate_attention_tokens(
    height: int,
    width: int,
    strides: Sequence[int] = DEFAULT_ATTN_STRIDES,
) -> dict[str, Any]:
    """Token budget of the query decoder at the decoder-relevant resolutions.

    Pure numpy so the memory contract can be unit-tested without a GPU. The
    returned `per_stride` counts are `ceil(h/s) * ceil(w/s)`; `total` is the
    concatenated key/value length. A full `1728 x 3500` window is ~5.9k tokens
    at stride 32 (the old default) and ~29.6k at `(16, 32)`.
    """
    h = max(1, int(height))
    w = max(1, int(width))
    per = {int(s): int(math.ceil(h / s)) * int(math.ceil(w / s)) for s in strides}
    return {
        "per_stride": per,
        "total": int(sum(per.values())),
        "strides": tuple(int(s) for s in strides),
    }


def load_phase5_model(weights: str, device: Any = "cuda", *, eval_mode: bool = True):
    """Rebuild the exact Phase 5 architecture recorded in an EMA checkpoint.

    The checkpoint stores `backbone`, `n_queries` and `attn_strides`; older
    payloads without `attn_strides` fall back to the historical stride-32
    decoder. Model-only payloads (`{"model": state_dict}`) are accepted too.
    """
    import torch

    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state, meta = ckpt["model"], ckpt
    else:
        state, meta = ckpt, {}
    attn = meta.get("attn_strides", DEFAULT_ATTN_STRIDES) or DEFAULT_ATTN_STRIDES
    model = build_window_query_segmenter(
        backbone=str(meta.get("backbone", "convnext_base.fb_in1k")),
        n_queries=int(meta.get("n_queries", N_QUERIES)),
        attn_strides=tuple(int(s) for s in attn),
        pretrained=False,
    )
    model.load_state_dict(state)
    model = model.to(device)
    if eval_mode:
        model.eval()
    return model


def build_window_query_segmenter(
    *,
    backbone: str = "convnext_base.fb_in1k",
    in_chans: int = len(INPUT_CHANNEL_NAMES),
    n_queries: int = N_QUERIES,
    d_model: int = 256,
    n_heads: int = 8,
    n_layers: int = 2,
    decoder_ch: int = 128,
    pretrained: bool = True,
    grad_checkpointing: bool = False,
    attn_strides: Sequence[int] = DEFAULT_ATTN_STRIDES,
):
    """ConvNeXt backbone + FPN pixel decoder + Mask2Former-style query decoder.

    `attn_strides` selects which backbone levels feed the query cross-attention.
    `(32,)` is the global/most memory-cheap level, `(16, 32)` adds the fine
    level so two curves can stay separate through a tight crossing or a shared
    stem (the stride-32-only bottleneck). Tokens from every level are projected
    to `d_model`, tagged with a learned level embedding and concatenated; the
    decoder itself is unchanged, so inference stays a single Transformer.
    """
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as ckpt_fn

    strides_req = tuple(int(s) for s in attn_strides)
    if not strides_req or any(s <= 0 for s in strides_req):
        raise ValueError(f"attn_strides must be positive ints, got {attn_strides!r}")
    if len(set(strides_req)) != len(strides_req):
        raise ValueError(f"attn_strides must be unique, got {attn_strides!r}")

    class WindowQuerySegmenter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = timm.create_model(
                backbone,
                pretrained=bool(pretrained),
                features_only=True,
                out_indices=(0, 1, 2, 3),
                in_chans=int(in_chans),
            )
            chs = list(self.encoder.feature_info.channels())
            reds = list(self.encoder.feature_info.reduction())
            self.strides = tuple(int(r) for r in reds)
            missing = [s for s in strides_req if s not in self.strides]
            if missing:
                raise ValueError(
                    f"attn_strides {missing} not available in backbone {backbone!r} "
                    f"(available {self.strides})"
                )
            self.attn_strides = strides_req
            self.lat = nn.ModuleList([nn.Conv2d(chs[i], decoder_ch, 1) for i in (0, 1, 2)])
            self.smooth = nn.ModuleList([nn.Conv2d(decoder_ch, decoder_ch, 3, padding=1) for _ in (0, 1, 2)])
            # One projection per requested attention level + a learned per-level
            # embedding so the decoder can tell stride-16 detail tokens from
            # stride-32 global tokens after concatenation.
            self.mem_proj = nn.ModuleList(
                [nn.Conv2d(chs[self.strides.index(s)], d_model, 1) for s in strides_req]
            )
            self.level_emb = nn.Parameter(torch.zeros(len(strides_req), d_model))
            self.query = nn.Embedding(int(n_queries), d_model)
            self.dec = nn.TransformerDecoder(
                nn.TransformerDecoderLayer(d_model, int(n_heads), dim_feedforward=4 * d_model, dropout=0.0, batch_first=True, norm_first=True),
                num_layers=int(n_layers),
                norm=nn.LayerNorm(d_model),
            )
            self.obj_head = nn.Linear(d_model, 1)
            self.mask_embed = nn.Linear(d_model, decoder_ch)
            self.grad_ckpt = bool(grad_checkpointing)

        def _merge(self, feats: list[Any], idx: int, out: Any) -> Any:
            x = self.lat[idx](feats[idx])
            if out is not None:
                x = x + F.interpolate(out, size=x.shape[-2:], mode="nearest")
            return F.silu(self.smooth[idx](x), inplace=True)

        def forward(self, x: Any, return_features: bool = False) -> dict[str, Any]:
            rgb = x[:, :3]
            rest = x[:, 3:]
            mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            xn = torch.cat([(rgb - mean) / std, rest], dim=1)
            feats = list(self.encoder(xn))
            # FPN: stride 32 -> 16 -> 8 -> 4, only the levels Phase 5 consumes
            s16 = self._merge(feats, 2, None)
            s8 = self._merge(feats, 1, s16)
            s4 = self._merge(feats, 0, s8)
            q = self.query.weight.unsqueeze(0).expand(x.shape[0], -1, -1)
            toks = []
            for li, s in enumerate(self.attn_strides):
                f = feats[self.strides.index(s)]
                m = self.mem_proj[li](f).flatten(2).transpose(1, 2)
                m = m + _sincos_2d(f.shape[-2], f.shape[-1], m.shape[-1], m.dtype, m.device)
                m = m + self.level_emb[li].to(dtype=m.dtype).view(1, 1, -1)
                toks.append(m)
            mem = toks[0] if len(toks) == 1 else torch.cat(toks, dim=1)
            if self.grad_ckpt and self.training:
                q = ckpt_fn(lambda qq: self.dec(qq, mem), q, use_reentrant=False)
            else:
                q = self.dec(q, mem)
            emb = self.mask_embed(q)  # B,Q,C
            mask_logits = torch.einsum("bqd,bdhw->bqhw", emb, s4) / math.sqrt(float(s4.shape[1]))
            obj = self.obj_head(q).squeeze(-1)
            res = {"mask_logits": mask_logits, "objectness_logits": obj}
            if return_features:
                res["pixel_features"] = s4
                res["query_features"] = q
            return res

    return WindowQuerySegmenter()


def _sincos_2d(h: int, w: int, d: int, dtype: Any, device: Any) -> Any:
    import torch

    assert d % 4 == 0, "d_model must be divisible by 4 for 2D sine positions"
    gy, gx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32, device=device),
        torch.arange(w, dtype=torch.float32, device=device),
        indexing="ij",
    )
    omega = torch.arange(d // 4, dtype=torch.float32, device=device) / max(1, d // 4)
    omega = 1.0 / (10000.0 ** omega)
    ey = gy.reshape(1, h, w, 1) * omega.view(1, 1, 1, -1)
    ex = gx.reshape(1, h, w, 1) * omega.view(1, 1, 1, -1)
    pe = torch.cat([torch.sin(ey), torch.cos(ey), torch.sin(ex), torch.cos(ex)], dim=-1)
    return pe.reshape(1, h * w, d).to(dtype)


def hungarian_curve_matching(mask_prob: Any, gt_masks: Any, objectness_prob: Any) -> list[tuple[int, int]]:
    """Query -> GT assignment by Dice (masks) + objectness, never softmax."""
    import torch
    from scipy.optimize import linear_sum_assignment

    with torch.no_grad():
        p = mask_prob.flatten(2).float()
        g = gt_masks.flatten(2).float()
        inter = torch.einsum("bqh,bkh->bqk", p, g)
        sums_p = p.sum(-1).unsqueeze(-1)
        sums_g = g.sum(-1).unsqueeze(1)
        dice = (2.0 * inter + 1.0) / (sums_p + sums_g + 1.0)
        cost = (-dice + 0.5 * (1.0 - objectness_prob).unsqueeze(-1)).cpu().numpy()
    if cost.shape[0] != 1:
        raise ValueError("hungarian_curve_matching expects batch size 1")
    pairs: list[tuple[int, int]] = []
    for b in range(cost.shape[0]):
        k = int(g.shape[1])
        if k == 0:
            continue
        r, c = linear_sum_assignment(cost[b])
        for i, j in zip(r, c):
            if j < k:
                pairs.append((int(i), int(j)))
    return pairs


def _normalize_point_coords(rows: Any, cols: Any, height: int, width: int) -> Any:
    """Integer cell centres -> `grid_sample` coords in `[-1, 1]` (`align_corners=False`)."""
    import torch

    x = (cols.to(torch.float32) + 0.5) * (2.0 / float(width)) - 1.0
    y = (rows.to(torch.float32) + 0.5) * (2.0 / float(height)) - 1.0
    return torch.stack([x, y], dim=-1)


def _grid_sample_points(feature: Any, coords: Any) -> Any:
    """Bilinear gather at `coords`; `feature` `(P,1,H,W)`, `coords` `(P,N,2)` -> `(P,N)`."""
    import torch.nn.functional as F

    # output is (P, 1, 1, N): drop both singleton spatial axes, keep the points.
    return F.grid_sample(
        feature, coords[:, None, :, :], mode="bilinear", padding_mode="border", align_corners=False
    ).squeeze(1).squeeze(1)


def _stratified_point_coords(gt_pairs: Any, num_points: int, fg_ratio: float) -> Any:
    """Mask2Former point sample, stratified onto GT foreground for thin curves.

    A curve band is ~0.1 % of the decoder grid, so Mask2Former's uniform random
    sample would draw almost no positives and the BCE term would collapse to a
    background-only fit. Half of the points are therefore drawn from the GT
    foreground cells (with replacement) and half uniformly from the grid; a
    plain mean over the two equal strata is class balanced without a
    `pos_weight` in the hundreds.
    """
    import torch

    p, h, w = gt_pairs.shape
    n_fg = int(round(float(num_points) * float(fg_ratio)))
    n_bg = max(0, int(num_points) - n_fg)
    flat_fg = (gt_pairs > 0.5).reshape(p, -1).to(torch.float32)
    # `multinomial` needs a positive row sum; rows without GT (should not occur
    # for a matched pair) fall back to a uniform tiny floor.
    empty = (flat_fg.sum(dim=1) <= 0).to(torch.float32).unsqueeze(1) * 1e-6
    sel = torch.multinomial(flat_fg + empty, n_fg, replacement=True) if n_fg > 0 else None
    if sel is not None:
        fg_rows = torch.div(sel, w, rounding_mode="floor")
        fg_cols = sel % w
    rows = [fg_rows] if sel is not None else []
    cols = [fg_cols] if sel is not None else []
    if n_bg > 0:
        rows.append(torch.randint(0, h, (p, n_bg), device=gt_pairs.device))
        cols.append(torch.randint(0, w, (p, n_bg), device=gt_pairs.device))
    return _normalize_point_coords(torch.cat(rows, dim=1), torch.cat(cols, dim=1), h, w)


def window_query_loss(
    pred: dict[str, Any],
    gt_masks: Any,
    gt_obj: Any,
    overlap: Any,
    valid: Any,
    *,
    w_dice: float = 5.0,
    w_bce: float = 2.0,
    w_cls: float = 1.0,
    overlap_weight: float = 3.0,
    num_points: int = MASK_LOSS_NUM_POINTS,
    fg_ratio: float = MASK_LOSS_FG_RATIO,
    obj_alpha: float | None = None,
    obj_gamma: float = 2.0,
) -> tuple[Any, dict[str, float]]:
    """Mask2Former-style point-sampled BCE + Dice on matched queries.

    Replaces the previous whole-grid focal term with a dynamic `pos_weight` in
    the hundreds. On a real window a curve band is ~0.1 % of the grid, so
    `n_neg / n_pos` reached 454-1000 and the positive term dominated; the logits
    over-saturated and `mean_pq` stayed at 0.0.

    This follows the Mask2Former recipe for a single class with independent
    sigmoid queries (never a softmax across queries):

    * Hungarian match by Dice + objectness (unchanged),
    * sample `num_points` cells per matched pair, half from GT foreground and
      half uniformly (see `_stratified_point_coords`),
    * point-sampled sigmoid BCE and Dice, weighted by the `overlap` map so the
      shared stems keep their extra mass,
    * focal objectness on the same matched assignment.

    The objectness focal `alpha` defaults to the realised positive fraction,
    so it does not suppress the ~30 matched queries of a dense window.
    """
    import torch
    import torch.nn.functional as F

    logits = pred["mask_logits"]
    obj_logits = pred["objectness_logits"]
    b, q, hh, ww = logits.shape
    if b != 1:
        raise ValueError("window_query_loss expects batch size 1 (one 1600px window per step)")
    k = int(gt_masks.shape[1])
    if k > q:
        _warn_more_gt_than_queries(k, q)
    # fp32 masks/logits: bf16 sums over the matched pairs are not trustworthy.
    logits_f = logits.float()
    prob = torch.sigmoid(logits_f)
    valid_f = valid.float().reshape(b, hh, ww)
    overlap_f = overlap.float().reshape(b, hh, ww)
    mask_w = valid_f * (1.0 + float(overlap_weight) * overlap_f)  # (b, h, w)

    pairs = hungarian_curve_matching(prob, gt_masks, torch.sigmoid(obj_logits))
    matched = torch.zeros((b, q), dtype=torch.bool, device=logits.device)
    gi = torch.zeros((b, q), dtype=torch.long, device=logits.device)
    qi_list: list[int] = []
    kj_list: list[int] = []
    for qi, kj in pairs:
        matched[0, qi] = True
        gi[0, qi] = kj
        qi_list.append(int(qi))
        kj_list.append(int(kj))
    n_pairs = len(qi_list)

    bce_loss = logits_f.new_zeros(())
    dice_loss = logits_f.new_zeros(())
    dice_coef = 0.0
    if n_pairs:
        qi_t = torch.as_tensor(qi_list, dtype=torch.long, device=logits.device)
        kj_t = torch.as_tensor(kj_list, dtype=torch.long, device=logits.device)
        pred_pair = logits_f[0].index_select(0, qi_t).unsqueeze(1)  # (P,1,h,w)
        gt_pair = gt_masks[0].float().index_select(0, kj_t)  # (P,h,w)
        w_pair = mask_w[0].unsqueeze(0).expand(n_pairs, -1, -1)  # (P,h,w)
        coords = _stratified_point_coords(gt_pair, int(num_points), float(fg_ratio))
        pt_logits = _grid_sample_points(pred_pair, coords)
        pt_labels = _grid_sample_points(gt_pair.unsqueeze(1), coords)
        pt_w = _grid_sample_points(w_pair.unsqueeze(1), coords)
        bce = F.binary_cross_entropy_with_logits(pt_logits, pt_labels, reduction="none")
        bce_loss = ((bce * pt_w).sum(dim=1) / pt_w.sum(dim=1).clamp_min(1e-6)).mean()
        p = torch.sigmoid(pt_logits)
        inter = (p * pt_labels * pt_w).sum(dim=1)
        den = (p * pt_w).sum(dim=1) + (pt_labels * pt_w).sum(dim=1)
        dice = (2.0 * inter + 1.0) / (den + 1.0)
        dice_loss = (1.0 - dice).mean()
        dice_coef = float(dice.mean().detach().item())

    if k:
        tgt = torch.zeros((b, q), dtype=torch.float32, device=obj_logits.device)
        tgt[0, gi[0][matched[0]]] = 1.0
    else:
        tgt = torch.zeros((b, q), dtype=torch.float32, device=obj_logits.device)
    alpha = float(obj_alpha) if obj_alpha is not None else float(min(0.9, max(0.1, k / float(q))))
    cls_focal = _focal_bce(obj_logits, tgt, alpha=alpha, gamma=float(obj_gamma))

    total = float(w_dice) * dice_loss + float(w_bce) * bce_loss + float(w_cls) * cls_focal
    parts = {
        "loss": float(total.detach().item()),
        "dice": float(dice_loss.detach().item()),
        "dice_coef": dice_coef,
        "mask_bce": float(bce_loss.detach().item()),
        "obj_focal": float(cls_focal.detach().item()),
        "obj_alpha": float(alpha),
        "n_gt": float(k),
        "n_matched": float(n_pairs),
        "n_points": float(num_points) if n_pairs else 0.0,
    }
    return total, parts


_GT_OVER_QUERY_WARNED = False


def _warn_more_gt_than_queries(k: int, q: int) -> None:
    global _GT_OVER_QUERY_WARNED
    if _GT_OVER_QUERY_WARNED:
        return
    _GT_OVER_QUERY_WARNED = True
    print(
        f"[window_query_loss] WARNING {k} GT curves > {q} queries in one window; "
        "the extra GT cannot be matched. Raise --n-queries.",
        flush=True,
    )


def _focal_bce(logits: Any, target: Any, alpha: float = 0.25, gamma: float = 2.0) -> Any:
    import torch
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = torch.where(target > 0.5, p, 1.0 - p)
    return (alpha * (1.0 - pt).pow(gamma) * bce).mean()


def select_query_masks(
    pred: dict[str, Any],
    *,
    obj_thr: float = 0.5,
    mask_thr: float = 0.45,
    min_area: int = 12,
    crop_hw: tuple[int, int] | None = None,
) -> list[np.ndarray]:
    """`N` independent sigmoid masks -> boolean masks at `1/MASK_STRIDE` (no softmax, no NMS).

    `crop_hw = (h, w)` drops predictions inside the `x32` input padding so no
    phantom curve can enter the metric from a zero-padded border.
    """
    import torch

    logits = pred["mask_logits"]
    obj = torch.sigmoid(pred["objectness_logits"])
    out: list[np.ndarray] = []
    probs = torch.sigmoid(logits)[0].float().cpu().numpy()
    objs = obj[0].float().cpu().numpy()
    h_keep, w_keep = probs.shape[1], probs.shape[2]
    if crop_hw is not None:
        h_keep = min(h_keep, int(math.ceil(int(crop_hw[0]) / MASK_STRIDE)))
        w_keep = min(w_keep, int(math.ceil(int(crop_hw[1]) / MASK_STRIDE)))
    for qi in range(probs.shape[0]):
        if float(objs[qi]) < float(obj_thr):
            continue
        m = probs[qi, :h_keep, :w_keep] > float(mask_thr)
        if int(m.sum()) < int(min_area):
            continue
        out.append(m)
    return out
