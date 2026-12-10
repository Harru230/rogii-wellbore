"""Extended `v2` inference utilities: 6 probability maps + dual downward tangent vectors (`tan_i8`)."""
from __future__ import annotations

import contextlib
import gc
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

CROP_H, CROP_W = 768, 1792
OVERLAP = 64
CORE_H, CORE_W = CROP_H - 2 * OVERLAP, CROP_W - 2 * OVERLAP  # 640, 1664
RAMP_PX = 2 * OVERLAP  # 128

EXT_PROB_MAP_NAMES: tuple[str, ...] = (
    "v2_c10",
    "ens_mix",
    "valley_u8",
    "mult2_u8",
    "in_zone_u8",
    "jump_u8",
)
EXT_ALL_MAP_NAMES: tuple[str, ...] = EXT_PROB_MAP_NAMES + ("tan_i8",)


def make_tile_blend_weights(
    hh: int,
    ww: int,
    top_ramp: bool,
    bot_ramp: bool,
    left_ramp: bool,
    right_ramp: bool,
    ramp_px: int = RAMP_PX,
    min_w: float = 0.05,
) -> np.ndarray:
    wy = np.ones(hh, dtype=np.float64)
    if top_ramp and hh > 0:
        k = min(ramp_px, hh)
        wy[:k] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, k)))
    if bot_ramp and hh > 0:
        k = min(ramp_px, hh)
        wy[-k:] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(1.0, 0.0, k)))
    wx = np.ones(ww, dtype=np.float64)
    if left_ramp and ww > 0:
        k = min(ramp_px, ww)
        wx[:k] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, k)))
    if right_ramp and ww > 0:
        k = min(ramp_px, ww)
        wx[-k:] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(1.0, 0.0, k)))
    return np.outer(wy, wx)


def _normalize_2d_vec_hw(vec2: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Branchless float32 L2-normalize a `(..., 2, H, W)` vector field; norm <= eps -> 0."""
    v = np.asarray(vec2, dtype=np.float32)
    vx = v[..., 0, :, :]
    vy = v[..., 1, :, :]
    n2 = vx * vx + vy * vy
    eps2 = np.float32(float(eps) * float(eps))
    inv = np.where(n2 > eps2, np.float32(1.0) / np.sqrt(np.maximum(n2, eps2)), np.float32(0.0))
    return (v * np.expand_dims(inv, axis=-3)).astype(np.float32, copy=False)


def _fuse_ext_tiles_torch(o1_all: Any, o2_all: Any, n_sel: int, cur_bs: int) -> tuple[np.ndarray, np.ndarray]:
    """GPU-side V-flip TTA logit fusion + dual-tangent normalization for `n_sel` tiles."""
    import torch
    import torch.nn.functional as F

    fwd1 = o1_all[:n_sel].float()
    vf1 = torch.flip(o1_all[cur_bs:cur_bs + n_sel].float(), dims=[-2])
    fwd2 = o2_all[:n_sel].float()
    vf2 = torch.flip(o2_all[cur_bs:cur_bs + n_sel].float(), dims=[-2])

    l1 = 0.5 * (fwd1 + vf1)
    l2_c10 = 0.5 * (fwd2[:, 0] + vf2[:, 0])
    l2_c15 = 0.5 * (fwd2[:, 1] + vf2[:, 1])
    ens_mix = 0.45 * l1 + 0.30 * l2_c15 + 0.25 * l2_c10
    val = 0.5 * (fwd2[:, 2] + vf2[:, 2])
    m2_p = 0.5 * (fwd2[:, 3] + vf2[:, 3])
    iz = 0.5 * (fwd2[:, 4] + vf2[:, 4])
    jmp = 0.5 * (fwd2[:, 5] + vf2[:, 5])
    probs_t = torch.stack([l2_c10, ens_mix, val, m2_p, iz, jmp], dim=1)

    ul_fwd = F.normalize(fwd2[:, 6:8], p=2.0, dim=1, eps=1e-6)
    ur_fwd = F.normalize(fwd2[:, 8:10], p=2.0, dim=1, eps=1e-6)
    dl_vf = F.normalize(vf2[:, 6:8], p=2.0, dim=1, eps=1e-6)
    dr_vf = F.normalize(vf2[:, 8:10], p=2.0, dim=1, eps=1e-6)

    ul_rec = torch.stack([-dr_vf[:, 0], dr_vf[:, 1]], dim=1)
    ur_rec = torch.stack([-dl_vf[:, 0], dl_vf[:, 1]], dim=1)
    ul = F.normalize(0.5 * (ul_fwd + ul_rec), p=2.0, dim=1, eps=1e-6)
    ur = F.normalize(0.5 * (ur_fwd + ur_rec), p=2.0, dim=1, eps=1e-6)
    vecs_t = torch.cat([ul, ur], dim=1)

    return probs_t, vecs_t


def unflip_v2_dual_tangents_vflip(o2_vf_ch6_to_10: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Invert vertical flip on `v2` dual downward tangents (`ch[6:10]`).

    Matches `flip_active_crops_v2_np` in `scripts/train_a100_convnext_v2.py`:
    vertical reflection changes `(ux, uy) -> (-ux, uy)` and swaps left/right order.
    """
    arr = np.asarray(o2_vf_ch6_to_10, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 4:
        raise ValueError(f"Expected (4, H, W), got {arr.shape}")
    d_l_vf = _normalize_2d_vec_hw(arr[0:2], eps=1e-6)
    d_r_vf = _normalize_2d_vec_hw(arr[2:4], eps=1e-6)

    u_left_orig = np.stack([-d_r_vf[0, ::-1, :], d_r_vf[1, ::-1, :]], axis=0).astype(np.float32)
    u_right_orig = np.stack([-d_l_vf[0, ::-1, :], d_l_vf[1, ::-1, :]], axis=0).astype(np.float32)
    return u_left_orig, u_right_orig


def fuse_v2_dual_tangents_vtta(o2_fwd_6_10: np.ndarray, o2_vf_6_10: np.ndarray) -> np.ndarray:
    """Fuse forward and vertically-flipped `v2` dual tangents `(4, H, W)` into unit vectors."""
    fwd = np.asarray(o2_fwd_6_10, dtype=np.float32)
    if fwd.ndim != 3 or fwd.shape[0] != 4:
        raise ValueError(f"Expected (4, H, W), got {fwd.shape}")
    ul_fwd = _normalize_2d_vec_hw(fwd[0:2], eps=1e-6)
    ur_fwd = _normalize_2d_vec_hw(fwd[2:4], eps=1e-6)
    ul_vf, ur_vf = unflip_v2_dual_tangents_vflip(o2_vf_6_10)

    ul = _normalize_2d_vec_hw(0.5 * (ul_fwd + ul_vf), eps=1e-6)
    ur = _normalize_2d_vec_hw(0.5 * (ur_fwd + ur_vf), eps=1e-6)
    return np.concatenate([ul, ur], axis=0).astype(np.float32)


class MultiMapExtendedStripAccumulator:
    """Bounded-RAM strip accumulator for 6 logit probability maps (`uint8`) + 2 tangent pairs (`int8`)."""

    def __init__(
        self,
        H: int,
        W: int,
        n_prob_maps: int = 6,
        n_vec_pairs: int = 2,
        ov: int = OVERLAP,
        th: int = CORE_H,
        ramp_px: int = RAMP_PX,
        max_batch_tiles: int = 3,
    ):
        self.H = int(H)
        self.W = int(W)
        self.n_prob_maps = int(n_prob_maps)
        self.n_vec_pairs = int(n_vec_pairs)
        self.n_vec_ch = 2 * self.n_vec_pairs
        if int(max_batch_tiles) > 1:
            self.band_h = min(self.H, (int(max_batch_tiles) + 1) * int(th) + 4 * int(ov))
        else:
            self.band_h = min(self.H, int(th) + 4 * int(ov))
        self.ramp_px = int(ramp_px)
        self.strip_y0 = 0
        self.prob_acc = np.zeros((self.n_prob_maps, self.band_h, self.W), dtype=np.float32)
        self.vec_acc = np.zeros((self.n_vec_ch, self.band_h, self.W), dtype=np.float32)
        self.w_acc = np.zeros((self.band_h, self.W), dtype=np.float32)
        self.probs = np.zeros((self.n_prob_maps, self.H, self.W), dtype=np.uint8)
        self.vecs_i8 = np.zeros((self.n_vec_ch, self.H, self.W), dtype=np.int8)
        self._weight_cache: dict[tuple[int, int, bool, bool, bool, bool], np.ndarray] = {}

    def add_tile(
        self,
        y0: int,
        x0: int,
        prob_logits_mhw: np.ndarray,
        vec_4hw: np.ndarray,
        top_ramp: bool,
        bot_ramp: bool,
        left_ramp: bool,
        right_ramp: bool,
    ) -> None:
        mp_c, hh, ww = prob_logits_mhw.shape
        vp_c, vhh, vww = vec_4hw.shape
        if mp_c != self.n_prob_maps or vp_c != self.n_vec_ch or vhh != hh or vww != ww:
            raise ValueError(
                f"Shape mismatch: prob={prob_logits_mhw.shape}, vec={vec_4hw.shape}, "
                f"expected ({self.n_prob_maps}, {hh}, {ww}) and ({self.n_vec_ch}, {hh}, {ww})"
            )
        ry0 = y0 - self.strip_y0
        ry1 = ry0 + hh
        if ry0 < 0 or ry1 > self.band_h:
            raise ValueError(f"Tile [{y0}:{y0 + hh}] exceeds strip [{self.strip_y0}:{self.strip_y0 + self.band_h}]")
        key = (int(hh), int(ww), bool(top_ramp), bool(bot_ramp), bool(left_ramp), bool(right_ramp))
        w = self._weight_cache.get(key)
        if w is None:
            w = make_tile_blend_weights(hh, ww, top_ramp, bot_ramp, left_ramp, right_ramp, ramp_px=self.ramp_px).astype(np.float32)
            self._weight_cache[key] = w
        self.prob_acc[:, ry0:ry1, x0:x0 + ww] += w[None, :, :] * prob_logits_mhw.astype(np.float32, copy=False)
        self.vec_acc[:, ry0:ry1, x0:x0 + ww] += w[None, :, :] * vec_4hw.astype(np.float32, copy=False)
        self.w_acc[ry0:ry1, x0:x0 + ww] += w

    def flush_up_to(self, y_ready: int, row_chunk: int = 128) -> None:
        y_ready = min(self.H, max(self.strip_y0, int(y_ready)))
        n_rows = y_ready - self.strip_y0
        if n_rows <= 0:
            return
        eps_w = np.float32(1e-6)
        c_lo, c_hi = np.float32(-20.0), np.float32(20.0)
        one_f, scale_u8, scale_i8 = np.float32(1.0), np.float32(255.0), np.float32(127.0)
        for r0 in range(0, n_rows, row_chunk):
            r1 = min(n_rows, r0 + row_chunk)
            w_sub = np.maximum(self.w_acc[r0:r1], eps_w)
            inv_w = (one_f / w_sub)[None, :, :]
            l_sub = np.clip(self.prob_acc[:, r0:r1] * inv_w, c_lo, c_hi)
            p_sub = one_f / (one_f + np.exp(-l_sub))
            self.probs[:, self.strip_y0 + r0:self.strip_y0 + r1] = np.clip(np.rint(p_sub * scale_u8), np.float32(0.0), scale_u8).astype(np.uint8)

            v_sub = self.vec_acc[:, r0:r1] * inv_w
            v_pairs = v_sub.reshape(self.n_vec_pairs, 2, r1 - r0, self.W)
            u_norm = _normalize_2d_vec_hw(v_pairs, eps=1e-4).reshape(self.n_vec_ch, r1 - r0, self.W)
            self.vecs_i8[:, self.strip_y0 + r0:self.strip_y0 + r1] = np.clip(
                np.rint(u_norm * scale_i8), np.float32(-127.0), scale_i8
            ).astype(np.int8)

        tail = self.band_h - n_rows
        if tail > 0:
            self.prob_acc[:, :tail] = self.prob_acc[:, n_rows:]
            self.vec_acc[:, :tail] = self.vec_acc[:, n_rows:]
            self.w_acc[:tail] = self.w_acc[n_rows:]
        self.prob_acc[:, tail:] = np.float32(0.0)
        self.vec_acc[:, tail:] = np.float32(0.0)
        self.w_acc[tail:] = np.float32(0.0)
        self.strip_y0 = y_ready

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        self.flush_up_to(self.H)
        self.prob_acc = np.zeros(0, dtype=np.float32)
        self.vec_acc = np.zeros(0, dtype=np.float32)
        self.w_acc = np.zeros(0, dtype=np.float32)
        return self.probs, self.vecs_i8


class _CudaExtendedStripAccumulator:
    """GPU-resident strip accumulator: blends & quantizes on CUDA, copying only final uint8/int8 slices to CPU."""

    def __init__(
        self,
        H: int,
        W: int,
        device: Any,
        n_prob_maps: int = 6,
        n_vec_pairs: int = 2,
        ov: int = OVERLAP,
        th: int = CORE_H,
        ramp_px: int = RAMP_PX,
        max_batch_tiles: int = 4,
    ):
        import torch

        self.torch = torch
        self.H = int(H)
        self.W = int(W)
        self.device = device
        self.n_prob_maps = int(n_prob_maps)
        self.n_vec_pairs = int(n_vec_pairs)
        self.n_vec_ch = 2 * self.n_vec_pairs
        if int(max_batch_tiles) > 1:
            self.band_h = min(self.H, (int(max_batch_tiles) + 1) * int(th) + 4 * int(ov))
        else:
            self.band_h = min(self.H, int(th) + 4 * int(ov))
        self.ramp_px = int(ramp_px)
        self.strip_y0 = 0
        self.prob_acc = torch.zeros((self.n_prob_maps, self.band_h, self.W), dtype=torch.float32, device=device)
        self.vec_acc = torch.zeros((self.n_vec_ch, self.band_h, self.W), dtype=torch.float32, device=device)
        self.w_acc = torch.zeros((self.band_h, self.W), dtype=torch.float32, device=device)
        self.probs = np.zeros((self.n_prob_maps, self.H, self.W), dtype=np.uint8)
        self.vecs_i8 = np.zeros((self.n_vec_ch, self.H, self.W), dtype=np.int8)
        self._weight_cache: dict[tuple[int, int, bool, bool, bool, bool], Any] = {}

    def add_tile(
        self,
        y0: int,
        x0: int,
        prob_logits_mhw: Any,
        vec_4hw: Any,
        top_ramp: bool,
        bot_ramp: bool,
        left_ramp: bool,
        right_ramp: bool,
    ) -> None:
        _, hh, ww = prob_logits_mhw.shape
        ry0 = y0 - self.strip_y0
        ry1 = ry0 + hh
        if ry0 < 0 or ry1 > self.band_h:
            raise ValueError(f"Tile [{y0}:{y0 + hh}] exceeds strip [{self.strip_y0}:{self.strip_y0 + self.band_h}]")
        key = (int(hh), int(ww), bool(top_ramp), bool(bot_ramp), bool(left_ramp), bool(right_ramp))
        w = self._weight_cache.get(key)
        if w is None:
            w_np = make_tile_blend_weights(hh, ww, top_ramp, bot_ramp, left_ramp, right_ramp, ramp_px=self.ramp_px).astype(np.float32)
            w = self.torch.from_numpy(w_np).to(self.device)
            self._weight_cache[key] = w
        self.prob_acc[:, ry0:ry1, x0:x0 + ww].addcmul_(prob_logits_mhw, w.unsqueeze(0))
        self.vec_acc[:, ry0:ry1, x0:x0 + ww].addcmul_(vec_4hw, w.unsqueeze(0))
        self.w_acc[ry0:ry1, x0:x0 + ww].add_(w)

    def flush_up_to(self, y_ready: int, row_chunk: int = 256) -> None:
        import torch.nn.functional as F

        y_ready = min(self.H, max(self.strip_y0, int(y_ready)))
        n_rows = y_ready - self.strip_y0
        if n_rows <= 0:
            return
        for r0 in range(0, n_rows, row_chunk):
            r1 = min(n_rows, r0 + row_chunk)
            inv_w = (1.0 / self.w_acc[r0:r1].clamp_min(1e-6)).unsqueeze(0)
            p_sub = self.torch.sigmoid((self.prob_acc[:, r0:r1] * inv_w).clamp(-20.0, 20.0))
            self.probs[:, self.strip_y0 + r0:self.strip_y0 + r1] = (
                (p_sub * 255.0).round().clamp(0.0, 255.0).to(self.torch.uint8).cpu().numpy()
            )
            v_sub = (self.vec_acc[:, r0:r1] * inv_w).view(self.n_vec_pairs, 2, r1 - r0, self.W)
            v_nrm = v_sub.pow(2).sum(dim=1, keepdim=True).sqrt()
            u_norm = self.torch.where(v_nrm > 1e-4, F.normalize(v_sub, p=2.0, dim=1, eps=1e-6), self.torch.zeros_like(v_sub))
            u_flat = u_norm.view(self.n_vec_ch, r1 - r0, self.W)
            self.vecs_i8[:, self.strip_y0 + r0:self.strip_y0 + r1] = (
                (u_flat * 127.0).round().clamp(-127.0, 127.0).to(self.torch.int8).cpu().numpy()
            )

        tail = self.band_h - n_rows
        if tail > 0:
            self.prob_acc[:, :tail].copy_(self.prob_acc[:, n_rows:].clone())
            self.vec_acc[:, :tail].copy_(self.vec_acc[:, n_rows:].clone())
            self.w_acc[:tail].copy_(self.w_acc[n_rows:].clone())
        self.prob_acc[:, tail:].zero_()
        self.vec_acc[:, tail:].zero_()
        self.w_acc[tail:].zero_()
        self.strip_y0 = y_ready

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        self.flush_up_to(self.H)
        self.prob_acc = None
        self.vec_acc = None
        self.w_acc = None
        self._weight_cache.clear()
        return self.probs, self.vecs_i8


def predict_well_ext_maps(
    img_p: str,
    m1: Any,
    m2: Any,
    device: Any,
    batch_sz: int,
    tmp_dir: str,
    xm_mod: Any = None,
) -> dict[str, str]:
    """Run tiled V-flip TTA inference emitting 6 probability maps (`uint8`) + `tan_i8` (`int8`)."""
    import torch

    wid = Path(img_p).stem
    with Image.open(img_p) as im:
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)
    ys, xs = list(range(0, H, CORE_H)), list(range(0, W, CORE_W))
    all_tiles = [(yi, y, xi, x) for yi, y in enumerate(ys) for xi, x in enumerate(xs)]
    dev_s = str(device)

    def _run_pass(cur_bs: int) -> tuple[np.ndarray, np.ndarray]:
        use_cuda_acc = dev_s.startswith("cuda") and torch.cuda.is_available()
        if use_cuda_acc:
            acc: Any = _CudaExtendedStripAccumulator(
                H, W, device=device, n_prob_maps=len(EXT_PROB_MAP_NAMES), n_vec_pairs=2, ov=OVERLAP, th=CORE_H, ramp_px=RAMP_PX, max_batch_tiles=cur_bs
            )
        else:
            acc = MultiMapExtendedStripAccumulator(
                H, W, n_prob_maps=len(EXT_PROB_MAP_NAMES), n_vec_pairs=2, ov=OVERLAP, th=CORE_H, ramp_px=RAMP_PX, max_batch_tiles=cur_bs
            )
        batch_np = np.empty((2 * cur_bs, CROP_H, CROP_W, 4), dtype=np.uint8)
        with torch.inference_mode():
            for b0 in range(0, len(all_tiles), cur_bs):
                sel = all_tiles[b0:b0 + cur_bs]
                n_sel = len(sel)
                batch_np.fill(255)
                meta = []
                for j, (yi, y, xi, x) in enumerate(sel):
                    y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
                    y1, x1 = min(H, y + CORE_H + OVERLAP), min(W, x + CORE_W + OVERLAP)
                    crop = img[y0:y1, x0:x1]
                    hh, ww = crop.shape[:2]
                    gx_slice = gx_lut[x0:x0 + ww][None, :]
                    batch_np[j, :hh, :ww, :3] = crop
                    batch_np[j, :, :ww, 3] = gx_slice
                    batch_np[cur_bs + j, :hh, :ww, :3] = crop[::-1]
                    batch_np[cur_bs + j, :, :ww, 3] = gx_slice
                    meta.append((yi, xi, y0, x0, hh, ww))

                t_both = torch.from_numpy(batch_np).to(device).permute(0, 3, 1, 2).float() * (1.0 / 255.0)
                if dev_s.startswith("cuda"):
                    ctx_cm = torch.autocast("cuda", dtype=torch.float16)
                elif xm_mod is None and dev_s == "cpu" and hasattr(torch, "bfloat16"):
                    try:
                        ctx_cm = torch.autocast("cpu", dtype=torch.bfloat16)
                    except Exception:
                        ctx_cm = contextlib.nullcontext()
                else:
                    ctx_cm = contextlib.nullcontext()

                with ctx_cm:
                    o1_all = m1(t_both)[:, 0]
                    o2_all = m2(t_both)
                if xm_mod is not None:
                    xm_mod.mark_step()

                if dev_s.startswith("cuda") and hasattr(o2_all, "flip"):
                    probs_b, vecs_b = _fuse_ext_tiles_torch(o1_all, o2_all, n_sel, cur_bs)
                    for j, (yi, xi, y0, x0, hh, ww) in enumerate(meta):
                        if y0 + hh > acc.strip_y0 + acc.band_h:
                            acc.flush_up_to(y0)
                        acc.add_tile(
                            y0,
                            x0,
                            probs_b[j, :, :hh, :ww],
                            vecs_b[j, :, :hh, :ww],
                            top_ramp=(yi > 0),
                            bot_ramp=(yi + 1 < len(ys)),
                            left_ramp=(xi > 0),
                            right_ramp=(xi + 1 < len(xs)),
                        )
                else:
                    o1_np = o1_all.float().cpu().numpy()
                    o2_np = o2_all.float().cpu().numpy()
                    for j, (yi, xi, y0, x0, hh, ww) in enumerate(meta):
                        if y0 + hh > acc.strip_y0 + acc.band_h:
                            acc.flush_up_to(y0)
                        l1 = np.float32(0.5) * (o1_np[j, :hh, :ww] + o1_np[cur_bs + j, :hh, :ww][::-1, :])
                        l2_c10 = np.float32(0.5) * (o2_np[j, 0, :hh, :ww] + o2_np[cur_bs + j, 0, :hh, :ww][::-1, :])
                        l2_c15 = np.float32(0.5) * (o2_np[j, 1, :hh, :ww] + o2_np[cur_bs + j, 1, :hh, :ww][::-1, :])
                        ens_mix = np.float32(0.45) * l1 + np.float32(0.30) * l2_c15 + np.float32(0.25) * l2_c10
                        val = np.float32(0.5) * (o2_np[j, 2, :hh, :ww] + o2_np[cur_bs + j, 2, :hh, :ww][::-1, :])
                        m2_p = np.float32(0.5) * (o2_np[j, 3, :hh, :ww] + o2_np[cur_bs + j, 3, :hh, :ww][::-1, :])
                        iz = np.float32(0.5) * (o2_np[j, 4, :hh, :ww] + o2_np[cur_bs + j, 4, :hh, :ww][::-1, :])
                        jmp = np.float32(0.5) * (o2_np[j, 5, :hh, :ww] + o2_np[cur_bs + j, 5, :hh, :ww][::-1, :])
                        prob_j = np.stack([l2_c10, ens_mix, val, m2_p, iz, jmp], axis=0)
                        vec_j = fuse_v2_dual_tangents_vtta(
                            o2_np[j, 6:10, :hh, :ww],
                            o2_np[cur_bs + j, 6:10, :hh, :ww],
                        )
                        acc.add_tile(
                            y0,
                            x0,
                            prob_j,
                            vec_j,
                            top_ramp=(yi > 0),
                            bot_ramp=(yi + 1 < len(ys)),
                            left_ramp=(xi > 0),
                            right_ramp=(xi + 1 < len(xs)),
                        )
                if b0 + n_sel >= len(all_tiles):
                    acc.flush_up_to(H)
        return acc.finish()

    res = None
    bs_cands = [1] if dev_s == "cpu" else sorted({max(1, int(batch_sz)), max(1, int(batch_sz) // 2), 1}, reverse=True)
    for cur_bs in bs_cands:
        try:
            res = _run_pass(cur_bs)
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 1 and dev_s.startswith("cuda"):
                print(f"  [CUDA OOM retry] wid={wid} batch {cur_bs} -> {max(1, cur_bs // 2)}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                continue
            raise

    assert res is not None
    probs, tan_i8 = res
    del img
    os.makedirs(tmp_dir, exist_ok=True)
    p_paths: dict[str, str] = {}
    for idx, nm in enumerate(EXT_PROB_MAP_NAMES):
        p_m = f"{tmp_dir}/{wid}_{nm}.npy"
        np.save(p_m, probs[idx])
        p_paths[nm] = p_m
    p_tan = f"{tmp_dir}/{wid}_tan_i8.npy"
    np.save(p_tan, tan_i8)
    p_paths["tan_i8"] = p_tan
    del probs, tan_i8
    gc.collect()
    return p_paths
