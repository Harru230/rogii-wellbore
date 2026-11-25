"""Zone-aware, crossing- and tangent-supervised dataset & crop builder for ROGII."""
from __future__ import annotations

import json
import os
import zlib

import cv2
import numpy as np
from PIL import Image

from src.baseline_post import split_curve_parts

Image.MAX_IMAGE_PIXELS = None


def build_crop_targets(
    curves: list,
    zone: list | np.ndarray,
    x0: int,
    y0: int,
    crop_w: int,
    crop_h: int,
    line_width: int = 3,
    junc_width: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 4-channel pixel targets and 1-channel `zone` loss mask for crop `[x0:x0+crop_w, y0:y0+crop_h]`."""
    zone_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    z_arr = np.asarray(zone, dtype=np.float64)
    for zx0, zy0, zx1, zy1 in z_arr:
        ix0 = max(0, int(np.floor(zx0 - x0)))
        iy0 = max(0, int(np.floor(zy0 - y0)))
        ix1 = min(crop_w, int(np.ceil(zx1 - x0)))
        iy1 = min(crop_h, int(np.ceil(zy1 - y0)))
        if ix1 > ix0 and iy1 > iy0:
            zone_mask[iy0:iy1, ix0:ix1] = 1

    curve_count = np.zeros((crop_h, crop_w), dtype=np.uint16)
    junc_count = np.zeros((crop_h, crop_w), dtype=np.uint16)
    cos2_sum = np.zeros((crop_h, crop_w), dtype=np.float32)
    sin2_sum = np.zeros((crop_h, crop_w), dtype=np.float32)
    margin = 16

    for c in curves:
        touched_curve = np.zeros((crop_h, crop_w), dtype=np.uint8)
        touched_junc = np.zeros((crop_h, crop_w), dtype=np.uint8)
        has_any = False
        for part in split_curve_parts(c):
            if (
                part[:, 0].max() < x0 - margin
                or part[:, 0].min() > x0 + crop_w + margin
                or part[:, 1].max() < y0 - margin
                or part[:, 1].min() > y0 + crop_h + margin
            ):
                continue
            local = part - np.array([[x0, y0]], dtype=np.float64)
            pts_i = np.rint(local).astype(np.int32)
            cv2.polylines(touched_curve, [pts_i.reshape(-1, 1, 2)], False, 1, thickness=line_width, lineType=cv2.LINE_8)
            cv2.polylines(touched_junc, [pts_i.reshape(-1, 1, 2)], False, 1, thickness=junc_width, lineType=cv2.LINE_8)
            has_any = True

            diffs = np.diff(local, axis=0)
            norms = np.hypot(diffs[:, 0], diffs[:, 1])
            for s_idx in range(len(diffs)):
                if norms[s_idx] < 1e-6:
                    continue
                ux, uy = diffs[s_idx, 0] / norms[s_idx], diffs[s_idx, 1] / norms[s_idx]
                c2 = float(ux * ux - uy * uy)
                s2 = float(2.0 * ux * uy)
                seg_canvas = np.zeros((crop_h, crop_w), dtype=np.uint8)
                cv2.line(
                    seg_canvas,
                    tuple(pts_i[s_idx].tolist()),
                    tuple(pts_i[s_idx + 1].tolist()),
                    1,
                    thickness=line_width,
                    lineType=cv2.LINE_8,
                )
                sel = seg_canvas > 0
                cos2_sum[sel] += c2
                sin2_sum[sel] += s2

        if has_any:
            curve_count += touched_curve
            junc_count += touched_junc

    curve_mask = ((curve_count > 0) & (zone_mask > 0)).astype(np.float32)
    junction_mask = ((junc_count >= 2) & (zone_mask > 0)).astype(np.float32)
    denom = np.maximum(np.hypot(cos2_sum, sin2_sum), 1e-6)
    non_junc_curve = (curve_count == 1) & (zone_mask > 0)
    cos2 = np.where(non_junc_curve, cos2_sum / denom, 0.0).astype(np.float32)
    sin2 = np.where(non_junc_curve, sin2_sum / denom, 0.0).astype(np.float32)

    targets = np.stack([curve_mask, junction_mask, cos2, sin2], axis=0)
    return targets, zone_mask[None, :, :].astype(np.float32)


def sample_well_crops(
    image_path: str,
    curves_json: str,
    zone_json: str,
    well_id: str,
    n_crops: int = 32,
    pos_crops: int = 24,
    crop_h: int = 512,
    crop_w: int = 512,
    line_width: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(images, targets, zone_masks)` from one training well strictly anchored to `zone`."""
    rng = np.random.default_rng(zlib.crc32(well_id.encode("utf-8")))
    img = np.asarray(Image.open(image_path).convert("RGB"))
    H, W = img.shape[:2]
    curves = json.loads(curves_json) if isinstance(curves_json, str) else curves_json
    zone = json.loads(zone_json) if isinstance(zone_json, str) else zone_json
    z_arr = np.asarray(zone, dtype=np.float64)

    all_pts = [part for c in curves for part in split_curve_parts(c)]
    pts_cat = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 2))

    xs_out = np.full((n_crops, crop_h, crop_w, 3), 255, dtype=np.uint8)
    tg_out = np.zeros((n_crops, 4, crop_h, crop_w), dtype=np.float32)
    zm_out = np.zeros((n_crops, 1, crop_h, crop_w), dtype=np.float32)

    for k in range(n_crops):
        if k < pos_crops and len(pts_cat) > 0:
            pt = pts_cat[rng.integers(len(pts_cat))]
            x0 = int(pt[0]) - int(rng.integers(48, crop_w - 48))
            y0 = int(pt[1]) - int(rng.integers(48, crop_h - 48))
        else:
            zr = z_arr[rng.integers(len(z_arr))]
            zx0, zy0, zx1, zy1 = int(zr[0]), int(zr[1]), int(zr[2]), int(zr[3])
            x0 = int(rng.integers(max(0, zx0 - 32), max(1, min(W - crop_w + 1, zx1))))
            y0 = int(rng.integers(max(0, zy0), max(1, min(H - crop_h + 1, zy1))))

        x0 = max(0, min(x0, max(0, W - crop_w)))
        y0 = max(0, min(y0, max(0, H - crop_h)))
        hh, ww = min(crop_h, H - y0), min(crop_w, W - x0)
        xs_out[k, :hh, :ww] = img[y0:y0 + hh, x0:x0 + ww]
        t_crop, z_crop = build_crop_targets(curves, z_arr, x0, y0, crop_w, crop_h, line_width=line_width)
        tg_out[k] = t_crop
        zm_out[k] = z_crop

    return xs_out, tg_out, zm_out


def find_data_path(name: str, roots: tuple[str, ...] = ("data", "/kaggle/input")) -> str:
    env_root = os.environ.get("ROGII_INPUT")
    search_roots = ([env_root] if env_root else []) + list(roots)
    for root in search_roots:
        if not root or not os.path.exists(root):
            continue
        direct = os.path.join(root, name)
        if os.path.exists(direct):
            return direct
        for dirpath, dirnames, filenames in os.walk(root):
            if name in dirnames or name in filenames:
                return os.path.join(dirpath, name)
    raise FileNotFoundError(f"Could not find {name} under {search_roots}")
