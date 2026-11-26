"""Zone-aware, Gaussian-centerline, crossing- and tangent-supervised dataset & strip builder for ROGII."""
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
    gaussian_sigma: float = 1.5,
    junc_sigma: float = 2.5,
    dir_band_px: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 4-channel pixel targets and 1-channel `zone` loss mask directly from 1px GT CSV polylines.

    Channels:
      [0]: Smooth Gaussian centerline heatmap (`exp(-d^2 / (2 * sigma^2))`) inside `zone`
      [1]: Smooth Gaussian junction heatmap where >= 2 distinct GT curves approach within 3 px
      [2]: `cos(2 * theta)` unit tangent orientation near non-junction curve centerlines
      [3]: `sin(2 * theta)` unit tangent orientation near non-junction curve centerlines
    """
    zone_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    z_arr = np.asarray(zone, dtype=np.float64)
    for zx0, zy0, zx1, zy1 in z_arr:
        ix0 = max(0, int(np.floor(zx0 - x0)))
        iy0 = max(0, int(np.floor(zy0 - y0)))
        ix1 = min(crop_w, int(np.ceil(zx1 - x0)))
        iy1 = min(crop_h, int(np.ceil(zy1 - y0)))
        if ix1 > ix0 and iy1 > iy0:
            zone_mask[iy0:iy1, ix0:ix1] = 1

    raw_1px_union = np.zeros((crop_h, crop_w), dtype=np.uint8)
    junc_count = np.zeros((crop_h, crop_w), dtype=np.uint16)
    cos2_sum = np.zeros((crop_h, crop_w), dtype=np.float32)
    sin2_sum = np.zeros((crop_h, crop_w), dtype=np.float32)
    dir_hits = np.zeros((crop_h, crop_w), dtype=np.uint16)

    margin = 16
    touched_junc = np.zeros((crop_h, crop_w), dtype=np.uint8)
    seg_canvas = np.zeros((crop_h, crop_w), dtype=np.uint8)
    dir_thick = max(1, int(round(2 * dir_band_px)))

    for c in curves:
        touched_junc.fill(0)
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
            cv2.polylines(raw_1px_union, [pts_i.reshape(-1, 1, 2)], False, 1, thickness=1, lineType=cv2.LINE_8)
            cv2.polylines(touched_junc, [pts_i.reshape(-1, 1, 2)], False, 1, thickness=5, lineType=cv2.LINE_8)
            has_any = True

            diffs = np.diff(local, axis=0)
            norms = np.hypot(diffs[:, 0], diffs[:, 1])
            for s_idx in range(len(diffs)):
                if norms[s_idx] < 1e-6:
                    continue
                p_a = pts_i[s_idx]
                p_b = pts_i[s_idx + 1]
                if (
                    max(p_a[0], p_b[0]) < -4
                    or min(p_a[0], p_b[0]) >= crop_w + 4
                    or max(p_a[1], p_b[1]) < -4
                    or min(p_a[1], p_b[1]) >= crop_h + 4
                ):
                    continue
                ux, uy = diffs[s_idx, 0] / norms[s_idx], diffs[s_idx, 1] / norms[s_idx]
                c2 = float(ux * ux - uy * uy)
                s2 = float(2.0 * ux * uy)
                seg_canvas.fill(0)
                cv2.line(seg_canvas, tuple(p_a.tolist()), tuple(p_b.tolist()), 1, thickness=dir_thick, lineType=cv2.LINE_8)
                sel = seg_canvas > 0
                cos2_sum[sel] += c2
                sin2_sum[sel] += s2
                dir_hits[sel] += 1

        if has_any:
            junc_count += touched_junc

    zf = zone_mask.astype(np.float32)
    if raw_1px_union.any():
        dist_c = cv2.distanceTransform(1 - raw_1px_union, cv2.DIST_L2, 5)
        curve_mask = (np.exp(-0.5 * (dist_c / gaussian_sigma) ** 2) * (dist_c <= 3.5 * gaussian_sigma)).astype(np.float32) * zf
    else:
        curve_mask = np.zeros((crop_h, crop_w), dtype=np.float32)

    junc_seeds = (junc_count >= 2).astype(np.uint8)
    if junc_seeds.any():
        dist_j = cv2.distanceTransform(1 - junc_seeds, cv2.DIST_L2, 5)
        junction_mask = (np.exp(-0.5 * (dist_j / junc_sigma) ** 2) * (dist_j <= 3.0 * junc_sigma)).astype(np.float32) * zf
    else:
        junction_mask = np.zeros((crop_h, crop_w), dtype=np.float32)

    denom = np.maximum(np.hypot(cos2_sum, sin2_sum), 1e-6)
    valid_dir = (dir_hits > 0) & (junc_count < 2) & (zone_mask > 0)
    cos2 = np.where(valid_dir, cos2_sum / denom, 0.0).astype(np.float32)
    sin2 = np.where(valid_dir, sin2_sum / denom, 0.0).astype(np.float32)

    targets = np.stack([curve_mask, junction_mask, cos2, sin2], axis=0)
    return targets, zf[None, :, :]


def sample_well_crops(
    image_path: str,
    curves_json: str,
    zone_json: str,
    well_id: str,
    n_crops: int = 8,
    pos_crops: int = 6,
    crop_h: int = 1024,
    crop_w: int = 1536,
    epoch_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample native-scale `(images_rgba_xrel, targets, zone_masks)` strips from one well without resizing.

    Returns `xs_out` of shape `(n_crops, crop_h, crop_w, 4)` uint8 where channel 3 encodes
    normalized global horizontal position `round(255 * x_global / max(1, W - 1))`.
    """
    rng = np.random.default_rng((zlib.crc32(well_id.encode("utf-8")) + epoch_seed * 1_000_003) & 0xFFFFFFFF)
    img = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]
    curves = json.loads(curves_json) if isinstance(curves_json, str) else curves_json
    zone = json.loads(zone_json) if isinstance(zone_json, str) else zone_json
    z_arr = np.asarray(zone, dtype=np.float64)

    all_pts = [part for c in curves for part in split_curve_parts(c)]
    pts_cat = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 2))

    xs_out = np.full((n_crops, crop_h, crop_w, 4), 255, dtype=np.uint8)
    tg_out = np.zeros((n_crops, 4, crop_h, crop_w), dtype=np.float32)
    zm_out = np.zeros((n_crops, 1, crop_h, crop_w), dtype=np.float32)

    global_x_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)

    for k in range(n_crops):
        if k < pos_crops and len(pts_cat) > 0:
            pt = pts_cat[rng.integers(len(pts_cat))]
            x0 = int(pt[0]) - int(rng.integers(64, max(65, crop_w - 64))) if W > crop_w else 0
            y0 = int(pt[1]) - int(rng.integers(64, max(65, crop_h - 64)))
        else:
            zr = z_arr[rng.integers(len(z_arr))]
            zx0, zy0, zx1, zy1 = int(zr[0]), int(zr[1]), int(zr[2]), int(zr[3])
            x0 = int(rng.integers(max(0, zx0 - 32), max(1, min(W - crop_w + 1, zx1)))) if W > crop_w else 0
            y0 = int(rng.integers(max(0, zy0), max(1, min(H - crop_h + 1, zy1))))

        x0 = max(0, min(x0, max(0, W - crop_w)))
        y0 = max(0, min(y0, max(0, H - crop_h)))
        hh, ww = min(crop_h, H - y0), min(crop_w, W - x0)
        xs_out[k, :hh, :ww, :3] = img[y0:y0 + hh, x0:x0 + ww]
        xs_out[k, :, :ww, 3] = global_x_lut[x0:x0 + ww][None, :]
        if ww < crop_w:
            xs_out[k, :, ww:, 3] = 255
        t_crop, z_crop = build_crop_targets(curves, z_arr, x0, y0, crop_w, crop_h)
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
