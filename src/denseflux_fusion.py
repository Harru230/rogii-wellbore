"""DenseFlux + 16D Multi-Threshold & Twin Candidate Extraction + 6-Stream Fusion Features.

Bridges `DenseFluxEmbNet` (`src/dense_flux_emb.py`) into the existing `WindowRanker2Round`
(`src/phase4_linker_ranker.py`) alongside `P4B_5` streams (`mcf_k2`, `c4b_c10`, `c4b_ens`):

  * Single GPU forward pass per metric window (`window_h=1600, context=64`)
  * 3-threshold deduplicated candidate pooling:
      - `df_main`: primary operating point `(hi=0.55, lo=0.32, emb=0.42)`
      - `df_alt`:  novel curves (`bidir 2px IoU < 0.85` vs `df_main`) from
                   strict `(hi=0.62, lo=0.38, emb=0.48)` and recall `(hi=0.44, lo=0.24, emb=0.36)`;
                   matching curves increment `df_views_agree` on `df_main` instead of duplicating.
      - `df_twin`: coincident/shared-stem twin clones (`stem` + `full`) triggered by
                   `DenseFlux` `mult2_prob` when no sibling curve covers the shared stem.
  * Strict band clipping (`[y_score0, y_score1]`) before globalization so `+/-64px`
    context never duplicates a curve across adjacent scoring windows.
  * Shared `add_denseflux_fusion_features` used identically in `b11` training, `dev280`
    evaluation, and Kaggle submission inference (guarantees 100% train/eval/sub parity).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from src.click_to_trace import build_8ch_window_input, pad_to_multiple
from src.dense_flux_emb import decode_flux_emb_window
from src.phase4_linker_ranker import SOURCE_TAG_TO_CODE, s5_chains_to_candidate_tracks
from src.phase5_infer import clip_parts_to_band
from src.phase5_streams import _chain_from_parts, _coverage, curve_list_to_parts
from src.window_query_segmenter import (
    CONTEXT_PX,
    MIN_LEN,
    WINDOW_H,
    globalize_parts,
    parts_to_curve,
    plan_scoring_windows,
)

DF_MAIN_TAG = "df_main"
DF_ALT_TAG = "df_alt"
DF_TWIN_TAG = "df_twin"

DF2_MAIN_TAG = "df2_main"
DF2_ALT_TAG = "df2_alt"
DF2_TWIN_TAG = "df2_twin"

SOURCE_TAG_TO_CODE.setdefault(DF_MAIN_TAG, 5.0)
SOURCE_TAG_TO_CODE.setdefault(DF_ALT_TAG, 6.0)
SOURCE_TAG_TO_CODE.setdefault(DF_TWIN_TAG, 7.0)
SOURCE_TAG_TO_CODE.setdefault(DF2_MAIN_TAG, 8.0)
SOURCE_TAG_TO_CODE.setdefault(DF2_ALT_TAG, 9.0)
SOURCE_TAG_TO_CODE.setdefault(DF2_TWIN_TAG, 10.0)

DF_FUSION_FEATURE_NAMES: tuple[str, ...] = (
    "df_fg_mean",
    "df_fg_p10",
    "df_m2_mean",
    "df_m2_frac",
    "df_views_agree",
    "df_is_twin",
    "iou_with_df_main",
    "iou_with_c4b_c10",
    "n_agreeing_streams",
    "cand_source_code",
)

DF_STREAM_TAGS: tuple[str, ...] = (DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG)
P4B_STREAM_TAGS: tuple[str, ...] = ("mcf_k2", "c4b_c10", "c4b_ens")


def _sample_parts_dense(parts: Sequence[np.ndarray], step: float = 3.0) -> np.ndarray:
    pts_all = []
    for p in parts:
        a = np.asarray(p, dtype=np.float64)
        if a.ndim != 2 or len(a) < 2:
            continue
        seg = np.hypot(*np.diff(a, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(cum[-1])
        if total < 1e-6:
            continue
        n_s = max(2, int(math.ceil(total / step)) + 1)
        t = np.linspace(0.0, total, n_s)
        pts_all.append(np.column_stack([np.interp(t, cum, a[:, 0]), np.interp(t, cum, a[:, 1])]))
    return np.vstack(pts_all) if pts_all else np.zeros((0, 2), dtype=np.float64)


def _parts_arc(parts: Sequence[np.ndarray]) -> float:
    tot = 0.0
    for p in parts:
        if len(p) >= 2:
            tot += float(np.hypot(*np.diff(p, axis=0).T).sum())
    return tot


def _bidir_overlap(pts_a: np.ndarray, tree_a: cKDTree | None, pts_b: np.ndarray, tree_b: cKDTree | None, tau: float = 2.5) -> float:
    if len(pts_a) == 0 or len(pts_b) == 0 or tree_a is None or tree_b is None:
        return 0.0
    d_ab, _ = tree_b.query(pts_a, distance_upper_bound=tau)
    c_ab = float(np.isfinite(d_ab).mean())
    if c_ab < 0.5:
        return c_ab
    d_ba, _ = tree_a.query(pts_b, distance_upper_bound=tau)
    return min(c_ab, float(np.isfinite(d_ba).mean()))


def _curve_neural_meta(
    parts: Sequence[np.ndarray],
    fg_prob: np.ndarray,
    m2_prob: np.ndarray,
    *,
    stride: int = 2,
    views_agree: float = 1.0,
    is_twin: float = 0.0,
) -> dict[str, float]:
    pts = _sample_parts_dense(parts, step=3.0)
    if len(pts) == 0:
        return {
            "df_fg_mean": 0.0,
            "df_fg_p10": 0.0,
            "df_m2_mean": 0.0,
            "df_m2_frac": 0.0,
            "df_views_agree": float(views_agree),
            "df_is_twin": float(is_twin),
        }
    h2, w2 = fg_prob.shape
    ys = np.clip(np.rint(pts[:, 1] / float(stride)).astype(np.int32), 0, h2 - 1)
    xs = np.clip(np.rint(pts[:, 0] / float(stride)).astype(np.int32), 0, w2 - 1)
    fg_v = fg_prob[ys, xs]
    m2_v = m2_prob[ys, xs]
    return {
        "df_fg_mean": float(fg_v.mean()),
        "df_fg_p10": float(np.percentile(fg_v, 10)),
        "df_m2_mean": float(m2_v.mean()),
        "df_m2_frac": float((m2_v >= 0.40).mean()),
        "df_views_agree": float(views_agree),
        "df_is_twin": float(is_twin),
    }


def _generate_mult2_twins(
    main_parts_list: Sequence[list[np.ndarray]],
    main_sampled: Sequence[np.ndarray],
    main_trees: Sequence[cKDTree | None],
    m2_prob: np.ndarray,
    *,
    stride: int = 2,
    max_twins: int = 6,
) -> list[tuple[list[np.ndarray], float]]:
    """Generate deduplicated `stem` + `full` twin candidate curves along high-`mult2_prob` stems."""
    if not main_parts_list:
        return []
    h2, w2 = m2_prob.shape
    raw_twins: list[tuple[float, list[np.ndarray], np.ndarray]] = []

    for i, (parts, pts) in enumerate(zip(main_parts_list, main_sampled)):
        if len(pts) < 10:
            continue
        ys = np.clip(np.rint(pts[:, 1] / float(stride)).astype(np.int32), 0, h2 - 1)
        xs = np.clip(np.rint(pts[:, 0] / float(stride)).astype(np.int32), 0, w2 - 1)
        m2_vals = m2_prob[ys, xs]

        # 1) Full-curve coincident twin (m2 >= 0.35 on >= 25% of curve)
        hi_full = m2_vals >= 0.35
        frac_full = float(hi_full.mean())
        if frac_full >= 0.25:
            hi_pts = pts[hi_full]
            covered = False
            for j, tr in enumerate(main_trees):
                if j == i or tr is None:
                    continue
                d, _ = tr.query(hi_pts, distance_upper_bound=4.0)
                if float(np.isfinite(d).mean()) >= 0.70:
                    covered = True
                    break
            if not covered:
                raw_twins.append((float(m2_vals.mean()) * frac_full + 0.1, list(parts), pts))

        # 2) Stem-segment twin (m2 >= 0.40, contiguous arc >= 100px)
        hi_stem = (m2_vals >= 0.40).astype(np.uint8)
        if hi_stem.sum() >= 15:
            k_close = 7
            if len(hi_stem) >= k_close:
                ker = np.ones(k_close, dtype=np.uint8)
                hi_stem = (np.convolve(hi_stem, ker, mode="same") > 0).astype(np.uint8)
                hi_stem = (np.convolve(hi_stem, ker, mode="same") >= (k_close // 2 + 1)).astype(np.uint8)
            runs = []
            st = None
            for idx_p, v in enumerate(hi_stem):
                if v and st is None:
                    st = idx_p
                elif (not v) and st is not None:
                    runs.append((st, idx_p))
                    st = None
            if st is not None:
                runs.append((st, len(hi_stem)))

            stem_parts = []
            for r0, r1 in runs:
                seg = pts[r0:r1]
                if len(seg) < 4:
                    continue
                if float(np.hypot(*np.diff(seg, axis=0).T).sum()) >= 50.0:
                    stem_parts.append(seg)
            tot_arc = _parts_arc(stem_parts)
            if tot_arc >= 100.0:
                hi_pts = np.vstack(stem_parts)
                covered = False
                for j, tr in enumerate(main_trees):
                    if j == i or tr is None:
                        continue
                    d, _ = tr.query(hi_pts, distance_upper_bound=4.0)
                    if float(np.isfinite(d).mean()) >= 0.70:
                        covered = True
                        break
                if not covered:
                    # Only emit separate stem twin if substantially different from full curve
                    if frac_full < 0.75:
                        raw_twins.append((float(m2_vals[m2_vals >= 0.40].mean()) * (tot_arc / 1600.0), stem_parts, hi_pts))

    raw_twins.sort(key=lambda t: -t[0])
    kept: list[tuple[list[np.ndarray], float]] = []
    kept_pts: list[np.ndarray] = []
    kept_trees: list[cKDTree] = []
    for score, parts, pts in raw_twins:
        if len(pts) < 4:
            continue
        tr = cKDTree(pts)
        dup = False
        for kp, kt in zip(kept_pts, kept_trees):
            if _bidir_overlap(pts, tr, kp, kt, tau=2.5) >= 0.85:
                dup = True
                break
        if not dup:
            kept.append((parts, score))
            kept_pts.append(pts)
            kept_trees.append(tr)
            if len(kept) >= max_twins:
                break
    return kept


def _generate_mult2_twins_crowded(
    parts_list: Sequence[list[np.ndarray]],
    sampled: Sequence[np.ndarray],
    trees: Sequence[cKDTree | None],
    m2_prob: np.ndarray,
    *,
    stride: int = 2,
    max_twins: int = 12,
) -> list[tuple[list[np.ndarray], float]]:
    """Aggressive `mult2` Twin Cloner specifically for crowded windows (`>= 5` decoded main curves)."""
    if not parts_list:
        return []
    h2, w2 = m2_prob.shape
    raw_twins: list[tuple[float, list[np.ndarray], np.ndarray, bool]] = []

    for i, (parts, pts) in enumerate(zip(parts_list, sampled)):
        if len(pts) < 10:
            continue
        ys = np.clip(np.rint(pts[:, 1] / float(stride)).astype(np.int32), 0, h2 - 1)
        xs = np.clip(np.rint(pts[:, 0] / float(stride)).astype(np.int32), 0, w2 - 1)
        m2_vals = m2_prob[ys, xs]

        hi_full = m2_vals >= 0.28
        frac_full = float(hi_full.mean())
        if frac_full >= 0.18:
            hi_pts = pts[hi_full]
            n_cov = 0
            for j, tr in enumerate(trees):
                if j == i or tr is None:
                    continue
                d, _ = tr.query(hi_pts, distance_upper_bound=4.0)
                if float(np.isfinite(d).mean()) >= 0.82:
                    n_cov += 1
            if n_cov == 0:
                raw_twins.append((float(m2_vals.mean()) * frac_full + 0.15, list(parts), pts, False))
                if float((m2_vals >= 0.55).mean()) >= 0.35:
                    raw_twins.append((float(m2_vals.mean()) * frac_full + 0.05, list(parts), pts, True))
            elif n_cov == 1 and float((m2_vals >= 0.55).mean()) >= 0.35:
                raw_twins.append((float(m2_vals.mean()) * frac_full + 0.08, list(parts), pts, False))

        hi_stem = (m2_vals >= 0.34).astype(np.uint8)
        if hi_stem.sum() >= 12:
            k_close = 7
            if len(hi_stem) >= k_close:
                ker = np.ones(k_close, dtype=np.uint8)
                hi_stem = (np.convolve(hi_stem, ker, mode="same") > 0).astype(np.uint8)
                hi_stem = (np.convolve(hi_stem, ker, mode="same") >= (k_close // 2 + 1)).astype(np.uint8)
            runs = []
            st = None
            for idx_p, v in enumerate(hi_stem):
                if v and st is None:
                    st = idx_p
                elif (not v) and st is not None:
                    runs.append((st, idx_p))
                    st = None
            if st is not None:
                runs.append((st, len(hi_stem)))
            stem_parts = []
            for r0, r1 in runs:
                seg = pts[r0:r1]
                if len(seg) >= 4 and float(np.hypot(*np.diff(seg, axis=0).T).sum()) >= 50.0:
                    stem_parts.append(seg)
            tot_arc = _parts_arc(stem_parts)
            if tot_arc >= 75.0 and frac_full < 0.78:
                hi_pts = np.vstack(stem_parts)
                covered = False
                for j, tr in enumerate(trees):
                    if j == i or tr is None:
                        continue
                    d, _ = tr.query(hi_pts, distance_upper_bound=4.0)
                    if float(np.isfinite(d).mean()) >= 0.82:
                        covered = True
                        break
                if not covered:
                    raw_twins.append((float(m2_vals[m2_vals >= 0.34].mean()) * (tot_arc / 1600.0), stem_parts, hi_pts, False))

    raw_twins.sort(key=lambda t: -t[0])
    kept: list[tuple[list[np.ndarray], float]] = []
    kept_pts: list[np.ndarray] = []
    kept_trees: list[cKDTree] = []
    for score, parts, pts, allow_dup in raw_twins:
        if len(pts) < 4:
            continue
        tr = cKDTree(pts)
        if not allow_dup:
            dup = False
            for kp, kt in zip(kept_pts, kept_trees):
                if _bidir_overlap(pts, tr, kp, kt, tau=2.5) >= 0.85:
                    dup = True
                    break
            if dup:
                continue
        kept.append((parts, score))
        kept_pts.append(pts)
        kept_trees.append(tr)
        if len(kept) >= max_twins:
            break
    return kept


def extract_denseflux_window_pool(
    fg_prob: np.ndarray,
    flux_xy: np.ndarray,
    emb_16: np.ndarray,
    m2_prob: np.ndarray,
    v2_c10_full: np.ndarray,
    *,
    stride: int = 2,
    dedup_iou: float = 0.85,
    enable_multi_thr: bool = True,
    enable_twins: bool = True,
    bridge_mode: bool = False,
    extra_bridge_view: bool = False,
    crowded_twins: bool = False,
    tag_prefix: str = "df",
) -> list[dict[str, Any]]:
    """Decode one DenseFlux window into deduplicated `(parts, source_tag, df_meta)` candidates."""
    main_tag = f"{tag_prefix}_main"
    alt_tag = f"{tag_prefix}_alt"
    twin_tag = f"{tag_prefix}_twin"

    c_main = decode_flux_emb_window(
        fg_prob, flux_xy, emb_16, v2_c10_full, stride=stride, hi_thr=0.55, lo_thr=0.32, emb_link_thr=0.42,
        bridge_mode=bridge_mode,
    )
    main_parts = curve_list_to_parts(c_main)
    main_sampled = [_sample_parts_dense(ps, step=3.0) for ps in main_parts]
    main_trees = [cKDTree(s) if len(s) > 0 else None for s in main_sampled]
    agree_cnt = [1.0] * len(main_parts)

    alt_entries: list[tuple[list[np.ndarray], np.ndarray, cKDTree]] = []

    if enable_multi_thr:
        alt_cfgs: list[tuple[float, float, float, float, bool]] = [(0.44, 0.24, 0.36, 0.55, bridge_mode)]
        if extra_bridge_view:
            alt_cfgs.append((0.52, 0.30, 0.32, 0.48, True))
        for hi_t, lo_t, emb_t, cos_sp, b_m in alt_cfgs:
            c_alt = decode_flux_emb_window(
                fg_prob, flux_xy, emb_16, v2_c10_full, stride=stride, hi_thr=hi_t, lo_thr=lo_t, emb_link_thr=emb_t,
                cos_split_thr=cos_sp, bridge_mode=b_m,
            )
            for ps in curve_list_to_parts(c_alt):
                pts = _sample_parts_dense(ps, step=3.0)
                if len(pts) < 4:
                    continue
                tr = cKDTree(pts)
                best_i = -1
                best_ov = 0.0
                for i, (mp, mt) in enumerate(zip(main_sampled, main_trees)):
                    ov = _bidir_overlap(pts, tr, mp, mt, tau=2.5)
                    if ov > best_ov:
                        best_ov = ov
                        best_i = i
                if best_ov >= float(dedup_iou) and best_i >= 0:
                    agree_cnt[best_i] += 1.0
                    continue
                # Deduplicate against already-added alt candidates
                dup_alt = False
                for _ap, apts, atr in alt_entries:
                    if _bidir_overlap(pts, tr, apts, atr, tau=2.5) >= float(dedup_iou):
                        dup_alt = True
                        break
                if not dup_alt:
                    alt_entries.append((ps, pts, tr))

    out: list[dict[str, Any]] = []
    for ps, ag in zip(main_parts, agree_cnt):
        meta = _curve_neural_meta(ps, fg_prob, m2_prob, stride=stride, views_agree=ag, is_twin=0.0)
        out.append({"parts": ps, "source_tag": main_tag, "df_meta": meta})

    for ps, _pts, _tr in alt_entries:
        meta = _curve_neural_meta(ps, fg_prob, m2_prob, stride=stride, views_agree=1.0, is_twin=0.0)
        out.append({"parts": ps, "source_tag": alt_tag, "df_meta": meta})

    if enable_twins and main_parts:
        if crowded_twins and len(main_parts) >= 5:
            all_p = list(main_parts) + [e[0] for e in alt_entries]
            all_s = list(main_sampled) + [e[1] for e in alt_entries]
            all_t = list(main_trees) + [e[2] for e in alt_entries]
            twins = _generate_mult2_twins_crowded(all_p, all_s, all_t, m2_prob, stride=stride)
        else:
            twins = _generate_mult2_twins(main_parts, main_sampled, main_trees, m2_prob, stride=stride)
        for ps, _sc in twins:
            meta = _curve_neural_meta(ps, fg_prob, m2_prob, stride=stride, views_agree=0.0, is_twin=1.0)
            out.append({"parts": ps, "source_tag": twin_tag, "df_meta": meta})

    return out


def run_denseflux_gpu_only(
    image: np.ndarray,
    maps: dict[str, np.ndarray],
    df_net: Any,
    device: str,
    *,
    window_h: int = WINDOW_H,
    context: int = CONTEXT_PX,
    force_fp16: bool = False,
) -> list[tuple[tuple[int, int, int, int, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Run ONLY DenseFlux GPU forward and return compact quantized per-window packs for CPU workers."""
    import torch

    h, w = image.shape[:2]
    zone = np.asarray([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
    wins = plan_scoring_windows(h, zone, window_h=int(window_h), context=int(context))
    if not wins:
        return []

    bsz = 2 if w <= 1800 else 1
    groups: dict[int, list[Any]] = {}
    for win in wins:
        groups.setdefault(int(win.y_ctx1 - win.y_ctx0), []).append(win)

    packs: list[tuple[tuple[int, int, int, int, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
    amp_dtype = torch.float16 if bool(force_fp16) else (
        torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    )
    if use_amp:
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        if vram_gb < 20.0 or bool(force_fp16):
            bsz = 1
    prev_bm = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    try:
        for _gh, gwins in groups.items():
            for b0 in range(0, len(gwins), bsz):
                chunk = gwins[b0 : b0 + bsz]
                xs, pads = [], []
                for win in chunk:
                    rgb_w = image[win.y_ctx0 : win.y_ctx1]
                    v2_4 = np.empty((4, rgb_w.shape[0], w), dtype=np.float32)
                    v2_4[0] = maps["v2_c10"][win.y_ctx0 : win.y_ctx1]
                    v2_4[1] = maps["valley_u8"][win.y_ctx0 : win.y_ctx1]
                    v2_4[2] = maps["mult2_u8"][win.y_ctx0 : win.y_ctx1]
                    v2_4[3] = maps["in_zone_u8"][win.y_ctx0 : win.y_ctx1]
                    v2_4 *= 1.0 / 255.0
                    x8 = build_8ch_window_input(rgb_w, v2_4)
                    xp, oh, ow = pad_to_multiple(x8, multiple=32, pad_val=0.0)
                    xs.append(xp)
                    pads.append((oh, ow))

                xt = torch.from_numpy(np.stack(xs, axis=0)).to(device, dtype=torch.float32)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = df_net(xt)
                # Quantize ON GPU before D2H transfer (4x smaller PCIe copy & 4x smaller /dev/shm IPC!)
                fg_u8 = torch.clamp(torch.round(torch.sigmoid(out["fg_logit"][:, 0].float()) * 255.0), 0, 255).to(torch.uint8).cpu().numpy()
                m2_u8 = torch.clamp(torch.round(torch.sigmoid(out["mult2_logit"][:, 0].float()) * 255.0), 0, 255).to(torch.uint8).cpu().numpy()
                fl_i8 = torch.clamp(torch.round(out["flux_xy"].float() * 127.0), -127, 127).to(torch.int8).cpu().numpy()
                em_i8 = torch.clamp(torch.round(out["emb_16"].float() * 127.0), -127, 127).to(torch.int8).cpu().numpy()
                del xt, out

                for bi, (win, (oh, ow)) in enumerate(zip(chunk, pads)):
                    h2, w2 = int(math.ceil(oh / 2)), int(math.ceil(ow / 2))
                    fg_w = fg_u8[bi, :h2, :w2]
                    if int(fg_w.max()) < 90:  # < 0.35 probability -> empty window
                        continue
                    win_meta = (int(win.y_score0 // int(window_h)), int(win.y_score0), int(win.y_score1), int(win.y_ctx0), int(win.y_ctx1))
                    packs.append(
                        (
                            win_meta,
                            np.ascontiguousarray(fg_w),
                            np.ascontiguousarray(fl_i8[bi, :, :h2, :w2]),
                            np.ascontiguousarray(em_i8[bi, :, :h2, :w2]),
                            np.ascontiguousarray(m2_u8[bi, :h2, :w2]),
                        )
                    )
    finally:
        torch.backends.cudnn.benchmark = prev_bm
    return packs


def decode_denseflux_packs_to_tracks(
    image: np.ndarray,
    maps: dict[str, np.ndarray],
    packs: Sequence[tuple[tuple[int, int, int, int, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    min_track_len: float = 55.0,
    enable_multi_thr: bool = True,
    enable_twins: bool = True,
    bridge_mode: bool = False,
    extra_bridge_view: bool = False,
    crowded_twins: bool = False,
    tag_prefix: str = "df",
) -> list[dict[str, Any]]:
    """Pure-CPU worker decode of quantized DenseFlux window packs into ranker tracks."""
    if not packs:
        return []
    raw_items: list[dict[str, Any]] = []
    c10_u8 = maps["v2_c10"]
    for (win_k, y_score0, y_score1, y_ctx0, y_ctx1), fg_u8, fl_i8, em_i8, m2_u8 in packs:
        fg = fg_u8.astype(np.float32) * (1.0 / 255.0)
        fl = fl_i8.astype(np.float32) * (1.0 / 127.0)
        em = em_i8.astype(np.float32) * (1.0 / 127.0)
        m2 = m2_u8.astype(np.float32) * (1.0 / 255.0)
        c10_f = c10_u8[y_ctx0:y_ctx1].astype(np.float32) * (1.0 / 255.0)
        pool = extract_denseflux_window_pool(
            fg, fl, em, m2, c10_f,
            enable_multi_thr=enable_multi_thr,
            enable_twins=enable_twins,
            bridge_mode=bridge_mode,
            extra_bridge_view=extra_bridge_view,
            crowded_twins=crowded_twins,
            tag_prefix=tag_prefix,
        )
        y_lo = float(y_score0 - y_ctx0)
        y_hi = float(y_score1 - y_ctx0)
        for cand in pool:
            clipped = clip_parts_to_band(cand["parts"], y_lo, y_hi)
            if not clipped:
                continue
            if _parts_arc(clipped) < float(min_track_len):
                continue
            glob = globalize_parts(clipped, y_ctx0)
            if not glob:
                continue
            raw_items.append(
                {
                    "parts": glob,
                    "source_tag": cand["source_tag"],
                    "df_meta": cand["df_meta"],
                }
            )
    if not raw_items:
        return []
    tracks: list[dict[str, Any]] = []
    ens_u8 = maps["ens_mix"]
    iz_u8 = maps["in_zone_u8"]
    m2_u8_full = maps["mult2_u8"]
    for item in raw_items:
        meta = item["df_meta"]
        tag = str(item["source_tag"])
        chains = [_chain_from_parts(item["parts"], obj=float(meta["df_fg_mean"]))]
        one = s5_chains_to_candidate_tracks(
            chains,
            image=image,
            prob_u8=c10_u8,
            ens_prob_u8=ens_u8,
            in_zone_u8=iz_u8,
            mult2_u8=m2_u8_full,
            has_inzone=True,
            min_track_len=float(min_track_len),
            source_tag=tag,
        )
        for tr in one:
            tr["source_tag"] = tag
            tr["df_meta"] = dict(meta)
        tracks.extend(one)
    return tracks


def infer_denseflux_full_well_tracks(
    image: np.ndarray,
    maps: dict[str, np.ndarray],
    df_net: Any,
    device: str,
    *,
    window_h: int = WINDOW_H,
    context: int = CONTEXT_PX,
    min_track_len: float = 55.0,
    enable_multi_thr: bool = True,
    enable_twins: bool = True,
    decode_workers: int = 4,
) -> list[dict[str, Any]]:
    """Run batched DenseFlux GPU forward + parallel window decode -> ranker tracks for 1 full well."""
    import torch

    h, w = image.shape[:2]
    zone = np.asarray([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
    wins = plan_scoring_windows(h, zone, window_h=int(window_h), context=int(context))
    if not wins:
        return []

    # Group by identical window height for safe batched GPU forward
    bsz = 2 if w <= 1800 else 1
    groups: dict[int, list[Any]] = {}
    for win in wins:
        groups.setdefault(int(win.y_ctx1 - win.y_ctx0), []).append(win)

    def _decode_one(win, fg, fl, em, m2, c10_f) -> list[dict[str, Any]]:
        if float(fg.max()) < 0.35:
            return []
        pool = extract_denseflux_window_pool(
            fg, fl, em, m2, c10_f,
            enable_multi_thr=enable_multi_thr,
            enable_twins=enable_twins,
        )
        y_lo = float(win.y_score0 - win.y_ctx0)
        y_hi = float(win.y_score1 - win.y_ctx0)
        win_items: list[dict[str, Any]] = []
        for cand in pool:
            clipped = clip_parts_to_band(cand["parts"], y_lo, y_hi)
            if not clipped:
                continue
            if _parts_arc(clipped) < float(min_track_len):
                continue
            glob = globalize_parts(clipped, win.y_ctx0)
            if not glob:
                continue
            win_items.append(
                {
                    "parts": glob,
                    "source_tag": cand["source_tag"],
                    "df_meta": cand["df_meta"],
                }
            )
        return win_items

    raw_items: list[dict[str, Any]] = []
    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if use_amp and max_batch_windows is None:
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        if vram_gb < 20.0:
            bsz = 1
    prev_bm = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    try:
        for _gh, gwins in groups.items():
            for b0 in range(0, len(gwins), bsz):
                chunk = gwins[b0 : b0 + bsz]
                xs, pads, c10s = [], [], []
                for win in chunk:
                    rgb_w = image[win.y_ctx0 : win.y_ctx1]
                    v2_4 = np.empty((4, rgb_w.shape[0], w), dtype=np.float32)
                    v2_4[0] = maps["v2_c10"][win.y_ctx0 : win.y_ctx1]
                    v2_4[1] = maps["valley_u8"][win.y_ctx0 : win.y_ctx1]
                    v2_4[2] = maps["mult2_u8"][win.y_ctx0 : win.y_ctx1]
                    v2_4[3] = maps["in_zone_u8"][win.y_ctx0 : win.y_ctx1]
                    v2_4 *= 1.0 / 255.0
                    x8 = build_8ch_window_input(rgb_w, v2_4)
                    xp, oh, ow = pad_to_multiple(x8, multiple=32, pad_val=0.0)
                    xs.append(xp)
                    pads.append((oh, ow))
                    c10s.append(v2_4[0])

                xt = torch.from_numpy(np.stack(xs, axis=0)).to(device, dtype=torch.float32)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = df_net(xt)
                fg_b = torch.sigmoid(out["fg_logit"][:, 0].float()).cpu().numpy()
                fl_b = out["flux_xy"].float().cpu().numpy()
                em_b = out["emb_16"].float().cpu().numpy()
                m2_b = torch.sigmoid(out["mult2_logit"][:, 0].float()).cpu().numpy()
                del xt, out

                for bi, (win, (oh, ow), c10_f) in enumerate(zip(chunk, pads, c10s)):
                    h2, w2 = int(math.ceil(oh / 2)), int(math.ceil(ow / 2))
                    raw_items.extend(
                        _decode_one(
                            win,
                            fg_b[bi, :h2, :w2],
                            fl_b[bi, :, :h2, :w2],
                            em_b[bi, :, :h2, :w2],
                            m2_b[bi, :h2, :w2],
                            c10_f,
                        )
                    )
    finally:
        torch.backends.cudnn.benchmark = prev_bm

    if not raw_items:
        return []

    # Convert to ranker tracks using exact Phase 4b `s5_chains_to_candidate_tracks`
    tracks: list[dict[str, Any]] = []
    c10_u8 = maps["v2_c10"]
    ens_u8 = maps["ens_mix"]
    iz_u8 = maps["in_zone_u8"]
    m2_u8 = maps["mult2_u8"]

    for item in raw_items:
        meta = item["df_meta"]
        tag = str(item["source_tag"])
        chains = [_chain_from_parts(item["parts"], obj=float(meta["df_fg_mean"]))]
        one = s5_chains_to_candidate_tracks(
            chains,
            image=image,
            prob_u8=c10_u8,
            ens_prob_u8=ens_u8,
            in_zone_u8=iz_u8,
            mult2_u8=m2_u8,
            has_inzone=True,
            min_track_len=float(min_track_len),
            source_tag=tag,
        )
        for tr in one:
            tr["source_tag"] = tag
            tr["df_meta"] = dict(meta)
        tracks.extend(one)
    return tracks


def add_denseflux_fusion_features(
    records: Sequence[dict[str, Any]],
    *,
    tracks: Sequence[dict[str, Any]] | None = None,
    tau: float = 2.5,
    agree_iou: float = 0.55,
) -> None:
    """Attach `fusion_features` (matching `DF_FUSION_FEATURE_NAMES`) to every window candidate.

    Reuses prebuilt `cand["tree"]` and bbox overlap pre-filtering (~50x faster than rebuilding trees).
    Must be called identically in `b11` training, `dev280` eval, and submission inference.
    """
    reach = float(tau) + 1e-6
    for wr in records:
        cands = list(wr.get("cands", []))
        if not cands:
            continue
        tags = [str(c.get("source_tag") or "mcf_k2") for c in cands]
        pts_list = [np.asarray(c.get("pts_sampled", np.zeros((0, 2))), dtype=np.float64)[::4] for c in cands]
        trees: list[cKDTree | None] = []
        bboxes: list[tuple[float, float, float, float] | None] = []
        for c, pts in zip(cands, pts_list):
            if len(pts) == 0:
                trees.append(None)
                bboxes.append(None)
            else:
                tr = cKDTree(pts, balanced_tree=False, compact_nodes=False)
                trees.append(tr)
                lo = pts.min(axis=0)
                hi = pts.max(axis=0)
                bboxes.append((float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])))

        df_main_idx = [i for i, t in enumerate(tags) if t == DF_MAIN_TAG]
        c4_idx = [i for i, t in enumerate(tags) if t == "c4b_c10"]
        n = len(cands)
        iou_mat = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            iou_mat[i, i] = 1.0
            bi = bboxes[i]
            ti = trees[i]
            if bi is None or ti is None:
                continue
            pi = pts_list[i]
            for j in range(i + 1, n):
                bj = bboxes[j]
                tj = trees[j]
                if bj is None or tj is None:
                    continue
                if (
                    bi[0] > bj[2] + reach
                    or bi[2] < bj[0] - reach
                    or bi[1] > bj[3] + reach
                    or bi[3] < bj[1] - reach
                ):
                    continue
                d_ij, _ = tj.query(pi, distance_upper_bound=reach)
                c_ij = float(np.isfinite(d_ij).mean())
                if c_ij <= 0.0:
                    continue
                d_ji, _ = ti.query(pts_list[j], distance_upper_bound=reach)
                v = float(min(c_ij, float(np.isfinite(d_ji).mean())))
                iou_mat[i, j] = iou_mat[j, i] = v

        for i, cand in enumerate(cands):
            meta = cand.get("df_meta")
            if meta is None and tracks is not None:
                t_idx = cand.get("track_idx")
                if t_idx is not None and 0 <= int(t_idx) < len(tracks):
                    meta = tracks[int(t_idx)].get("df_meta")
            meta = meta or {}
            fg_m = float(meta.get("df_fg_mean", 0.0))
            fg_p10 = float(meta.get("df_fg_p10", 0.0))
            m2_m = float(meta.get("df_m2_mean", 0.0))
            m2_f = float(meta.get("df_m2_frac", 0.0))
            v_ag = float(meta.get("df_views_agree", 0.0))
            is_tw = float(meta.get("df_is_twin", 0.0))
            iou_df = float(max((iou_mat[i, j] for j in df_main_idx), default=0.0))
            iou_c4 = float(max((iou_mat[i, j] for j in c4_idx), default=0.0))
            agree = {
                tags[j]
                for j in range(n)
                if j != i and float(iou_mat[i, j]) >= float(agree_iou)
            }
            agree.add(tags[i])
            cand["fusion_features"] = np.asarray(
                [
                    fg_m,
                    fg_p10,
                    m2_m,
                    m2_f,
                    v_ag,
                    is_tw,
                    iou_df,
                    iou_c4,
                    float(len(agree)),
                    float(SOURCE_TAG_TO_CODE.get(tags[i], 4.0)),
                ],
                dtype=np.float32,
            )


def predict_well_5maps_in_memory(
    img: np.ndarray,
    m1: Any,
    m2: Any,
    device: str,
    batch_sz: int = 8,
) -> dict[str, np.ndarray]:
    """Full GPU-fused strip accumulator equivalent of `p4b.predict_well_5maps` (zero float32 PCIe / CPU exp)."""
    import torch
    import scripts.kaggle_phase4b_b11_dev280 as p4b

    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)
    ys = list(range(0, H, p4b.CORE_H))
    xs = list(range(0, W, p4b.CORE_W))
    all_tiles = [(yi, y, xi, x) for yi, y in enumerate(ys) for xi, x in enumerate(xs)]
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    n_maps = len(p4b.MAP_NAMES)

    def _run_pass(cur_bs: int) -> np.ndarray:
        band_h = min(H, (cur_bs + 1) * int(p4b.CORE_H) + 4 * int(p4b.OVERLAP))
        acc_g = torch.zeros((n_maps, band_h, W), dtype=torch.float32, device=device)
        w_acc_g = torch.zeros((band_h, W), dtype=torch.float32, device=device)
        probs_cpu = np.zeros((n_maps, H, W), dtype=np.uint8)
        w_cache: dict[tuple[int, int, bool, bool, bool, bool], torch.Tensor] = {}
        strip_y0 = 0

        def _flush(y_ready: int) -> None:
            nonlocal strip_y0
            y_ready = min(H, max(strip_y0, int(y_ready)))
            n_rows = y_ready - strip_y0
            if n_rows <= 0:
                return
            w_sub = torch.clamp(w_acc_g[:n_rows], min=1e-6)
            l_sub = torch.clamp(acc_g[:, :n_rows] / w_sub.unsqueeze(0), -20.0, 20.0)
            p_u8 = torch.clamp(torch.round(torch.sigmoid(l_sub) * 255.0), 0.0, 255.0).to(torch.uint8)
            probs_cpu[:, strip_y0 : strip_y0 + n_rows] = p_u8.cpu().numpy()
            tail = band_h - n_rows
            if tail > 0:
                acc_g[:, :tail] = acc_g[:, n_rows:].clone()
                w_acc_g[:tail] = w_acc_g[n_rows:].clone()
            acc_g[:, tail:].zero_()
            w_acc_g[tail:].zero_()
            strip_y0 = y_ready

        batch_np = np.empty((2 * cur_bs, p4b.CROP_H, p4b.CROP_W, 4), dtype=np.uint8)
        with torch.inference_mode():
            for b0 in range(0, len(all_tiles), cur_bs):
                sel = all_tiles[b0 : b0 + cur_bs]
                n_sel = len(sel)
                batch_np.fill(255)
                meta = []
                for j, (yi, y, xi, x) in enumerate(sel):
                    y0, x0 = max(0, y - p4b.OVERLAP), max(0, x - p4b.OVERLAP)
                    y1, x1 = min(H, y + p4b.CORE_H + p4b.OVERLAP), min(W, x + p4b.CORE_W + p4b.OVERLAP)
                    crop = img[y0:y1, x0:x1]
                    hh, ww = crop.shape[:2]
                    gx_slice = gx_lut[x0 : x0 + ww][None, :]
                    batch_np[j, :hh, :ww, :3] = crop
                    batch_np[j, :, :ww, 3] = gx_slice
                    batch_np[cur_bs + j, :hh, :ww, :3] = crop[::-1]
                    batch_np[cur_bs + j, :, :ww, 3] = gx_slice
                    meta.append((yi, xi, y0, x0, hh, ww))

                t_both = torch.from_numpy(batch_np).to(device, non_blocking=True).permute(0, 3, 1, 2).float() * (1.0 / 255.0)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    o1_all = m1(t_both)[:, 0]
                    o2_all = m2(t_both)[:, :5]

                for j, (yi, xi, y0, x0, hh, ww) in enumerate(meta):
                    l1 = 0.5 * (o1_all[j, :hh, :ww].float() + o1_all[cur_bs + j, :hh, :ww].float().flip(-2))
                    o2_a = o2_all[j, :, :hh, :ww].float()
                    o2_b = o2_all[cur_bs + j, :, :hh, :ww].float().flip(-2)
                    l2_c10 = 0.5 * (o2_a[0] + o2_b[0])
                    l2_c15 = 0.5 * (o2_a[1] + o2_b[1])
                    ens_mix = 0.45 * l1 + 0.30 * l2_c15 + 0.25 * l2_c10
                    val = 0.5 * (o2_a[2] + o2_b[2])
                    m2_p = 0.5 * (o2_a[3] + o2_b[3])
                    iz = 0.5 * (o2_a[4] + o2_b[4])
                    fused_g = torch.stack([l2_c10, ens_mix, val, m2_p, iz], dim=0)

                    top_r, bot_r = (yi > 0), (yi + 1 < len(ys))
                    left_r, right_r = (xi > 0), (xi + 1 < len(xs))
                    wkey = (int(hh), int(ww), top_r, bot_r, left_r, right_r)
                    wt = w_cache.get(wkey)
                    if wt is None:
                        w_np = p4b.make_tile_blend_weights(
                            hh, ww, top_r, bot_r, left_r, right_r, ramp_px=p4b.RAMP_PX
                        ).astype(np.float32)
                        wt = torch.from_numpy(w_np).to(device)
                        w_cache[wkey] = wt

                    ry0 = y0 - strip_y0
                    ry1 = ry0 + hh
                    acc_g[:, ry0:ry1, x0 : x0 + ww] += wt.unsqueeze(0) * fused_g
                    w_acc_g[ry0:ry1, x0 : x0 + ww] += wt

                next_idx = b0 + n_sel
                if next_idx < len(all_tiles):
                    _flush(max(0, all_tiles[next_idx][1] - p4b.OVERLAP))
                else:
                    _flush(H)
        _flush(H)
        del acc_g, w_acc_g, w_cache
        return probs_cpu

    probs = None
    prev_bm = torch.backends.cudnn.benchmark
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    try:
        for cur_bs in sorted({max(1, int(batch_sz)), max(1, int(batch_sz) // 2), 1}, reverse=True):
            try:
                probs = _run_pass(cur_bs)
                break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1 and use_cuda:
                    torch.cuda.empty_cache()
                    continue
                raise
    finally:
        torch.backends.cudnn.benchmark = prev_bm
    assert probs is not None
    return {nm: probs[idx] for idx, nm in enumerate(p4b.MAP_NAMES)}


def predict_well_5maps_dual_v2_in_memory(
    img: np.ndarray,
    m1: Any,
    m2_a: Any,
    m2_b: Any,
    device: str,
    batch_sz: int = 12,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Single-pass GPU-fused strip accumulator sharing `m1` (resnet34d) & H2D tiles across two `v2` models."""
    import torch
    import scripts.kaggle_phase4b_b11_dev280 as p4b

    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)
    ys = list(range(0, H, p4b.CORE_H))
    xs = list(range(0, W, p4b.CORE_W))
    all_tiles = [(yi, y, xi, x) for yi, y in enumerate(ys) for xi, x in enumerate(xs)]
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    n_maps = len(p4b.MAP_NAMES)

    def _run_pass(cur_bs: int) -> tuple[np.ndarray, np.ndarray]:
        band_h = min(H, (cur_bs + 1) * int(p4b.CORE_H) + 4 * int(p4b.OVERLAP))
        acc_a = torch.zeros((n_maps, band_h, W), dtype=torch.float32, device=device)
        acc_b = torch.zeros((n_maps, band_h, W), dtype=torch.float32, device=device)
        w_acc = torch.zeros((band_h, W), dtype=torch.float32, device=device)
        probs_a = np.zeros((n_maps, H, W), dtype=np.uint8)
        probs_b = np.zeros((n_maps, H, W), dtype=np.uint8)
        w_cache: dict[tuple[int, int, bool, bool, bool, bool], torch.Tensor] = {}
        strip_y0 = 0

        def _flush(y_ready: int) -> None:
            nonlocal strip_y0
            y_ready = min(H, max(strip_y0, int(y_ready)))
            n_rows = y_ready - strip_y0
            if n_rows <= 0:
                return
            w_sub = torch.clamp(w_acc[:n_rows], min=1e-6).unsqueeze(0)
            la = torch.clamp(acc_a[:, :n_rows] / w_sub, -20.0, 20.0)
            lb = torch.clamp(acc_b[:, :n_rows] / w_sub, -20.0, 20.0)
            probs_a[:, strip_y0 : strip_y0 + n_rows] = torch.clamp(torch.round(torch.sigmoid(la) * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()
            probs_b[:, strip_y0 : strip_y0 + n_rows] = torch.clamp(torch.round(torch.sigmoid(lb) * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()
            tail = band_h - n_rows
            if tail > 0:
                acc_a[:, :tail] = acc_a[:, n_rows:].clone()
                acc_b[:, :tail] = acc_b[:, n_rows:].clone()
                w_acc[:tail] = w_acc[n_rows:].clone()
            acc_a[:, tail:].zero_()
            acc_b[:, tail:].zero_()
            w_acc[tail:].zero_()
            strip_y0 = y_ready

        batch_np = np.empty((2 * cur_bs, p4b.CROP_H, p4b.CROP_W, 4), dtype=np.uint8)
        with torch.inference_mode():
            for b0 in range(0, len(all_tiles), cur_bs):
                sel = all_tiles[b0 : b0 + cur_bs]
                n_sel = len(sel)
                batch_np.fill(255)
                meta = []
                for j, (yi, y, xi, x) in enumerate(sel):
                    y0, x0 = max(0, y - p4b.OVERLAP), max(0, x - p4b.OVERLAP)
                    y1, x1 = min(H, y + p4b.CORE_H + p4b.OVERLAP), min(W, x + p4b.CORE_W + p4b.OVERLAP)
                    crop = img[y0:y1, x0:x1]
                    hh, ww = crop.shape[:2]
                    gx_slice = gx_lut[x0 : x0 + ww][None, :]
                    batch_np[j, :hh, :ww, :3] = crop
                    batch_np[j, :, :ww, 3] = gx_slice
                    batch_np[cur_bs + j, :hh, :ww, :3] = crop[::-1]
                    batch_np[cur_bs + j, :, :ww, 3] = gx_slice
                    meta.append((yi, xi, y0, x0, hh, ww))

                t_both = torch.from_numpy(batch_np).to(device, non_blocking=True).permute(0, 3, 1, 2).float() * (1.0 / 255.0)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    o1_all = m1(t_both)[:, 0]
                    o2a_all = m2_a(t_both)[:, :5]
                    o2b_all = m2_b(t_both)[:, :5]

                for j, (yi, xi, y0, x0, hh, ww) in enumerate(meta):
                    l1 = 0.5 * (o1_all[j, :hh, :ww].float() + o1_all[cur_bs + j, :hh, :ww].float().flip(-2))
                    for o2_all, acc_g in ((o2a_all, acc_a), (o2b_all, acc_b)):
                        o2_a = o2_all[j, :, :hh, :ww].float()
                        o2_b = o2_all[cur_bs + j, :, :hh, :ww].float().flip(-2)
                        l2_c10 = 0.5 * (o2_a[0] + o2_b[0])
                        l2_c15 = 0.5 * (o2_a[1] + o2_b[1])
                        ens_mix = 0.45 * l1 + 0.30 * l2_c15 + 0.25 * l2_c10
                        val = 0.5 * (o2_a[2] + o2_b[2])
                        m2_p = 0.5 * (o2_a[3] + o2_b[3])
                        iz = 0.5 * (o2_a[4] + o2_b[4])
                        fused_g = torch.stack([l2_c10, ens_mix, val, m2_p, iz], dim=0)
                        top_r, bot_r = (yi > 0), (yi + 1 < len(ys))
                        left_r, right_r = (xi > 0), (xi + 1 < len(xs))
                        wkey = (int(hh), int(ww), top_r, bot_r, left_r, right_r)
                        wt = w_cache.get(wkey)
                        if wt is None:
                            w_np = p4b.make_tile_blend_weights(hh, ww, top_r, bot_r, left_r, right_r, ramp_px=p4b.RAMP_PX).astype(np.float32)
                            wt = torch.from_numpy(w_np).to(device)
                            w_cache[wkey] = wt
                        ry0 = y0 - strip_y0
                        ry1 = ry0 + hh
                        acc_g[:, ry0:ry1, x0 : x0 + ww] += wt.unsqueeze(0) * fused_g
                    w_acc[y0 - strip_y0 : y0 - strip_y0 + hh, x0 : x0 + ww] += wt

                next_idx = b0 + n_sel
                _flush(max(0, all_tiles[next_idx][1] - p4b.OVERLAP) if next_idx < len(all_tiles) else H)
        _flush(H)
        del acc_a, acc_b, w_acc, w_cache
        return probs_a, probs_b

    res = None
    prev_bm = torch.backends.cudnn.benchmark
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    try:
        for cur_bs in sorted({max(1, int(batch_sz)), max(1, int(batch_sz) // 2), 1}, reverse=True):
            try:
                res = _run_pass(cur_bs)
                break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1 and use_cuda:
                    torch.cuda.empty_cache()
                    continue
                raise
    finally:
        torch.backends.cudnn.benchmark = prev_bm
    assert res is not None
    pa, pb = res
    return (
        {nm: pa[idx] for idx, nm in enumerate(p4b.MAP_NAMES)},
        {nm: pb[idx] for idx, nm in enumerate(p4b.MAP_NAMES)},
    )
