"""Priority 1 — Prompted Click-to-Trace Curve Instance Segmenter with Axial BiGRU.

Clean-room architecture designed to break the bottom-up pixel/Reeb/MCF ceiling (0.8835)
and eliminate Phase 5 Hungarian-matching / query-collapse instability:

  * Input  = one metric window `[y_ctx0, y_ctx1)` (`1600 + 2*64` rows, full width `W`),
    8 channels `[R, G, B, rel_x, v2_c10, v2_valley, v2_mult2, v2_in_zone]`.
  * Encoder (runs ONCE per window):
      - `convnext_base.fb_in1k` [MIT] RGB backbone (`strides 4, 8, 16, 32`)
      - Parallel full-res 8-ch `aux_stem` (`stride 1 -> 2 -> 4`) preserving thin 1-px
        curves in 1-bit (`mode='1'`) and narrow palette (`mode='P'`) scans
      - Two-scale Axial BiGRU (`Vertical BiGRU + Horizontal BiGRU` at `strides 16, 32`)
        carrying curve identity vertically across `1728 px` AND horizontally across full
        track widths (`W = 900..3647 px`) for wrap-around jumps
      - Top-down FPN producing `p16`, `p8`, `p4` + auxiliary dense `fg_logit` at `stride=4`.
  * Prompt Decoder (runs in parallel across `P` prompts in training, or fast greedy clicks
    in inference):
      - Given prompt `(cx, cy)` at `stride=4`, builds spatial Gaussian prompt heatmaps +
        prompt feature cosine similarity + FiLM conditioning.
      - Runs `V-BiGRU -> H-BiGRU -> V-BiGRU` propagation at `stride=16` so a single click
        traces UP/DOWN to any wrap-around jump, jumps LEFT/RIGHT across the track, and
        continues UP/DOWN on the opposite side.
      - Refines `stride=16 -> 8 -> 4` to predict ONE binary curve mask `(H4, W4)` and ONE
        calibrated `valid_logit` (BCE) indicating whether the click lies on an annotated
        curve inside `zone`.
  * Shared stems (`k = 2..5+`): solved natively without embedding collisions or softmax
    competition — each curve is seeded on its unshared branch and traces the shared stem.
  * Mask -> full-resolution polylines reuses our verified `oracle=0.9894` decoder from
    `src/window_query_segmenter.py` (`decode_masks_to_curves`).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np

from src.window_query_segmenter import (
    CONTEXT_PX,
    GT_MASK_RADIUS,
    MASK_STRIDE,
    MIN_LEN,
    WINDOW_H,
    ScoringWindow,
    build_window_instance_targets,
    decode_masks_to_curves,
    local_zone_rects,
    plan_scoring_windows,
    rel_x_values,
)

C2T_INPUT_CHANNELS: tuple[str, ...] = (
    "r",
    "g",
    "b",
    "rel_x",
    "v2_c10",
    "v2_valley",
    "v2_mult2",
    "v2_in_zone",
)
# Output channel indices in `v2` (10-ch): c10=0, valley=2, mult2=3, in_zone=4
V2_4MAP_INDICES: tuple[int, int, int, int] = (0, 2, 3, 4)


def compute_v2_4maps_window(
    v2_model: Any,
    rgb: np.ndarray,
    rel_u8: np.ndarray,
    device: Any,
    tile_h: int = 512,
    tile_w: int = 1792,
    overlap: int = 64,
    batch_size: int = 4,
) -> np.ndarray:
    """Compute `(4, H, W)` float32 `v2` maps `[c10, valley, mult2, in_zone]` on a window.

    Uses `fp16` autocast (matching `v2` training & Kaggle `2xT4`) and both Y and X tiling
    with cosine overlap blending so arbitrarily wide wells (`W > 3000`) never OOM.
    """
    import torch

    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    dev_s = str(device)
    use_cuda = dev_s.startswith("cuda") and torch.cuda.is_available()

    acc = np.zeros((4, h, w), dtype=np.float32)
    w_acc = np.zeros((h, w), dtype=np.float32)

    step_h = max(64, int(tile_h) - 2 * int(overlap))
    step_w = max(256, int(tile_w) - 2 * int(overlap))
    ys = list(range(0, h, step_h))
    xs = list(range(0, w, step_w))
    tiles = [(yi, y, xi, x) for yi, y in enumerate(ys) for xi, x in enumerate(xs)]

    def _ramp_1d(n: int, left: bool, right: bool, rpx: int) -> np.ndarray:
        wt = np.ones(n, dtype=np.float32)
        if left and n > 0:
            k = min(rpx, n)
            wt[:k] *= 0.05 + 0.95 * 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, k, dtype=np.float32)))
        if right and n > 0:
            k = min(rpx, n)
            wt[-k:] *= 0.05 + 0.95 * 0.5 * (1.0 - np.cos(np.pi * np.linspace(1.0, 0.0, k, dtype=np.float32)))
        return wt

    pad_h = ((min(h, int(tile_h)) + 31) // 32) * 32
    pad_w = ((min(w, int(tile_w)) + 31) // 32) * 32

    with torch.inference_mode():
        for b0 in range(0, len(tiles), max(1, int(batch_size))):
            sel = tiles[b0:b0 + max(1, int(batch_size))]
            bs = len(sel)
            batch_np = np.full((bs, pad_h, pad_w, 4), 255, dtype=np.uint8)
            meta = []
            for j, (yi, y, xi, x) in enumerate(sel):
                y0 = max(0, y - int(overlap))
                x0 = max(0, x - int(overlap))
                y1 = min(h, y + step_h + int(overlap))
                x1 = min(w, x + step_w + int(overlap))
                hh, ww = y1 - y0, x1 - x0
                if hh > pad_h:
                    y1 = y0 + pad_h
                    hh = pad_h
                if ww > pad_w:
                    x1 = x0 + pad_w
                    ww = pad_w
                batch_np[j, :hh, :ww, :3] = rgb[y0:y1, x0:x1]
                batch_np[j, :hh, :ww, 3] = rel_u8[y0:y1, x0:x1] if rel_u8.ndim == 2 else rel_u8[x0:x1][None, :]
                meta.append((yi, xi, y0, x0, hh, ww))

            t = torch.from_numpy(batch_np).to(device).permute(0, 3, 1, 2).float() * (1.0 / 255.0)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                out = v2_model(t)
            logits = out[:, list(V2_4MAP_INDICES)].float().cpu().numpy()

            for j, (yi, xi, y0, x0, hh, ww) in enumerate(meta):
                wy = _ramp_1d(hh, yi > 0, yi + 1 < len(ys), 2 * int(overlap))
                wx = _ramp_1d(ww, xi > 0, xi + 1 < len(xs), 2 * int(overlap))
                wt = np.outer(wy, wx)
                acc[:, y0:y0 + hh, x0:x0 + ww] += wt[None, :, :] * logits[j, :, :hh, :ww]
                w_acc[y0:y0 + hh, x0:x0 + ww] += wt

    inv_w = 1.0 / np.maximum(w_acc, 1e-6)
    blended = np.clip(acc * inv_w[None, :, :], -20.0, 20.0)
    probs = (1.0 / (1.0 + np.exp(-blended))).astype(np.float32)
    return probs


def build_8ch_window_input(
    rgb: np.ndarray,
    v2_4maps: np.ndarray,
    rel_x_1d: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble float32 `(8, H, W)` input in `[0, 1]`: `[R, G, B, rel_x, c10, valley, mult2, in_zone]`."""
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if v2_4maps.shape != (4, h, w):
        raise ValueError(f"Expected v2_4maps shape (4, {h}, {w}), got {v2_4maps.shape}")
    out = np.empty((8, h, w), dtype=np.float32)
    out[:3] = rgb.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
    if rel_x_1d is None:
        rx = rel_x_values(w, dtype=np.float32)
    else:
        rx = np.asarray(rel_x_1d, dtype=np.float32)
    out[3] = rx[None, :]
    v2_f = v2_4maps.astype(np.float32, copy=False)
    if v2_4maps.dtype == np.uint8:
        v2_f = v2_f * (1.0 / 255.0)
    out[4:8] = v2_f
    return out


def pad_to_multiple(arr: np.ndarray, multiple: int = 32, pad_val: float = 0.0) -> tuple[np.ndarray, int, int]:
    """Pad `(..., H, W)` bottom/right to a multiple of `multiple`."""
    h, w = int(arr.shape[-2]), int(arr.shape[-1])
    ph = ((h + multiple - 1) // multiple) * multiple
    pw = ((w + multiple - 1) // multiple) * multiple
    if ph == h and pw == w:
        return arr, h, w
    pad_spec = [(0, 0)] * (arr.ndim - 2) + [(0, ph - h), (0, pw - w)]
    return np.pad(arr, pad_spec, mode="constant", constant_values=pad_val), h, w


def sample_training_prompts(
    gt_masks: np.ndarray,
    overlap: np.ndarray,
    valid_zone: np.ndarray,
    score_band: tuple[int, int],
    v2_c10_s4: np.ndarray,
    rgb_s4: np.ndarray,
    rng: np.random.Generator,
    max_pos: int = 8,
    n_neg: int = 4,
    jitter_prob: float = 0.50,
) -> dict[str, np.ndarray]:
    """Sample positive GT curve prompts + hard-negative prompts at `stride=4`.

    Positive clicks prioritize isolated (`overlap == 0`) points inside `score_band`
    matching greedy uncovered-ridge inference. Hard-negative clicks specifically target:
      - Pool A (40%): unannotated ink / gridlines / `v2` FPs inside `zone` (>12 px from GT)
      - Pool B (35%): curves / dark ink OUTSIDE `zone` (eliminates outside-zone FPs)
      - Pool C (25%): near-miss / background inside `zone`.
    """
    k_gt = int(gt_masks.shape[0])
    h4, w4 = int(valid_zone.shape[0]), int(valid_zone.shape[1])
    b0, b1 = int(score_band[0]), int(min(h4, score_band[1]))
    in_band = np.zeros((h4, w4), dtype=bool)
    in_band[b0:b1, :] = True

    prompts_xy: list[tuple[float, float]] = []
    out_masks: list[np.ndarray] = []
    out_valid: list[float] = []
    out_cid: list[int] = []

    if k_gt > 0:
        if k_gt <= max_pos:
            chosen = list(range(k_gt))
            # If window has very few curves (1..3), add extra clicks at different positions
            # so every training step has a healthy batch of positive prompts.
            extra_need = min(max_pos, max(k_gt, 4)) - len(chosen)
            for _ in range(max(0, extra_need)):
                chosen.append(int(rng.integers(0, k_gt)))
        else:
            chosen = rng.choice(k_gt, size=max_pos, replace=False).tolist()

        ov_bool = overlap > 0.5
        for cid in chosen:
            m = gt_masks[cid] > 0.5
            # 75% isolated point inside score band, 25% anywhere on curve inside score band
            if rng.random() < 0.75:
                cand = m & (~ov_bool) & in_band
                if not cand.any():
                    cand = m & in_band
            else:
                cand = m & in_band
            if not cand.any():
                cand = m
            ys, xs = np.nonzero(cand)
            if len(ys) == 0:
                continue
            pick = int(rng.integers(0, len(ys)))
            cy, cx = float(ys[pick]), float(xs[pick])
            if rng.random() < jitter_prob:
                cx = float(np.clip(cx + float(rng.uniform(-1.0, 1.0)), 0.0, float(w4 - 1)))
                cy = float(np.clip(cy + float(rng.uniform(-1.0, 1.0)), 0.0, float(h4 - 1)))
            prompts_xy.append((cx, cy))
            out_masks.append(m.astype(np.float32))
            out_valid.append(1.0)
            out_cid.append(int(cid))

    # Build hard-negative pools
    if k_gt > 0:
        gt_union = (gt_masks.max(axis=0) > 0.5).astype(np.uint8)
        near_gt = cv2.dilate(gt_union, np.ones((7, 7), dtype=np.uint8), iterations=1) > 0
    else:
        near_gt = np.zeros((h4, w4), dtype=bool)

    z_bool = valid_zone > 0.5
    min_rgb = rgb_s4.min(axis=2) if rgb_s4.ndim == 3 else rgb_s4
    dark_ink = min_rgb < 205
    pool_a = z_bool & (~near_gt) & in_band & ((v2_c10_s4 > 0.15) | dark_ink)
    pool_b = (~z_bool) & in_band & ((v2_c10_s4 > 0.10) | dark_ink)
    pool_c = z_bool & (~near_gt) & in_band
    pool_fallback = (~near_gt) & in_band

    def _pick_from(mask_pool: np.ndarray) -> tuple[float, float] | None:
        ys, xs = np.nonzero(mask_pool)
        if len(ys) == 0:
            return None
        idx = int(rng.integers(0, len(ys)))
        return float(xs[idx]), float(ys[idx])

    zero_m = np.zeros((h4, w4), dtype=np.float32)
    for _ in range(int(n_neg)):
        u = float(rng.random())
        pt = None
        if u < 0.45:
            pt = _pick_from(pool_a) or _pick_from(pool_c) or _pick_from(pool_fallback)
        elif u < 0.80:
            pt = _pick_from(pool_b) or _pick_from(pool_a) or _pick_from(pool_fallback)
        else:
            pt = _pick_from(pool_c) or _pick_from(pool_fallback)
        if pt is None:
            pt = (float(rng.integers(0, w4)), float(rng.integers(b0, max(b0 + 1, b1))))
        prompts_xy.append(pt)
        out_masks.append(zero_m)
        out_valid.append(0.0)
        out_cid.append(-1)

    return {
        "prompt_xy": np.asarray(prompts_xy, dtype=np.float32),
        "gt_masks": np.stack(out_masks, axis=0).astype(np.float32),
        "gt_valid": np.asarray(out_valid, dtype=np.float32),
        "gt_cid": np.asarray(out_cid, dtype=np.int32),
    }


# --- PyTorch Model (import-safe on CPU-only hosts) --------------------------

def build_click_to_trace_net(
    backbone: str = "convnext_base.fb_in1k",
    pretrained: bool = True,
    grad_checkpointing: bool = False,
):
    """Build `ClickToTraceNet` (`convnext_base.fb_in1k` [MIT] + Axial BiGRU FPN + Prompt Decoder)."""
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _gn(c: int) -> nn.GroupNorm:
        g = 8
        while g > 1 and (c % g) != 0:
            g //= 2
        return nn.GroupNorm(g, c)

    class ConvGNAct(nn.Module):
        def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1):
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, k, stride=s, padding=k // 2, bias=False)
            self.norm = _gn(out_c)
            self.act = nn.SiLU(inplace=True)

        def forward(self, x):
            return self.act(self.norm(self.conv(x)))

    class ResGNBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int):
            super().__init__()
            self.c1 = ConvGNAct(in_c, out_c, 3, 1)
            self.c2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
            self.n2 = _gn(out_c)
            self.skip = nn.Identity() if in_c == out_c else nn.Conv2d(in_c, out_c, 1, bias=False)
            self.act = nn.SiLU(inplace=True)

        def forward(self, x):
            h = self.n2(self.c2(self.c1(x)))
            return self.act(h + self.skip(x))

    class AxialBiGRU2D(nn.Module):
        """Fast `O(H + W)` Vertical + Horizontal BiGRU (optionally V -> H -> V for wrap-arounds)."""

        def __init__(self, dim: int, v_h_v: bool = False):
            super().__init__()
            assert dim % 2 == 0
            self.v_h_v = bool(v_h_v)
            self.v_gru1 = nn.GRU(dim, dim // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.v_norm1 = _gn(dim)
            self.h_gru = nn.GRU(dim, dim // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.h_norm = _gn(dim)
            if self.v_h_v:
                self.v_gru2 = nn.GRU(dim, dim // 2, num_layers=1, batch_first=True, bidirectional=True)
                self.v_norm2 = _gn(dim)
            else:
                self.v_gru2 = None
                self.v_norm2 = None

        @staticmethod
        def _run_v(gru: nn.GRU, x: torch.Tensor) -> torch.Tensor:
            b, c, h, w = x.shape
            seq = x.permute(0, 3, 2, 1).contiguous().view(b * w, h, c)
            out, _ = gru(seq)
            return out.view(b, w, h, c).permute(0, 3, 2, 1).contiguous()

        @staticmethod
        def _run_h(gru: nn.GRU, x: torch.Tensor) -> torch.Tensor:
            b, c, h, w = x.shape
            seq = x.permute(0, 2, 3, 1).contiguous().view(b * h, w, c)
            out, _ = gru(seq)
            return out.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            # Run GRUs in fp32 for guaranteed numerical stability across bf16/fp16 autocast
            with torch.amp.autocast("cuda", enabled=False):
                xf = x.float()
                xf = self.v_norm1(xf + self._run_v(self.v_gru1, xf))
                xf = self.h_norm(xf + self._run_h(self.h_gru, xf))
                if self.v_h_v and self.v_gru2 is not None and self.v_norm2 is not None:
                    xf = self.v_norm2(xf + self._run_v(self.v_gru2, xf))
            return xf.to(orig_dtype)

    class ClickToTraceNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = timm.create_model(
                backbone, pretrained=pretrained, features_only=True, in_chans=3
            )
            if grad_checkpointing and hasattr(self.encoder, "set_grad_checkpointing"):
                self.encoder.set_grad_checkpointing(True)
            enc_ch = self.encoder.feature_info.channels()[-4:]  # strides 4, 8, 16, 32

            # Parallel full-res 8-ch stem -> stride 4 (keeps thin 1-px 1-bit/palette strokes crisp)
            self.aux_stem = nn.Sequential(
                ConvGNAct(8, 32, 3, 1),
                ConvGNAct(32, 64, 3, 2),
                ConvGNAct(64, 128, 3, 2),
            )

            self.lat32 = nn.Conv2d(enc_ch[3], 256, 1, bias=False)
            self.axial32 = AxialBiGRU2D(256, v_h_v=False)

            self.lat16 = nn.Conv2d(enc_ch[2], 256, 1, bias=False)
            self.fpn16 = ResGNBlock(256 + 256, 256)
            self.axial16 = AxialBiGRU2D(256, v_h_v=False)

            self.lat8 = nn.Conv2d(enc_ch[1], 128, 1, bias=False)
            self.fpn8 = ResGNBlock(256 + 128, 128)

            self.lat4 = nn.Conv2d(enc_ch[0], 128, 1, bias=False)
            self.fpn4 = ResGNBlock(128 + 128 + 128, 128)

            # Auxiliary dense foreground ridge head at stride=4
            self.fg_head = nn.Sequential(
                ConvGNAct(128, 48, 3, 1),
                nn.Conv2d(48, 1, 1),
            )

            # Prompt Decoder: stride=16 propagation -> stride=8 -> stride=4 mask + valid_logit
            self.dec_p16_proj = nn.Conv2d(256, 96, 1, bias=False)
            self.dec_in16 = ConvGNAct(96 + 3, 96, 3, 1)  # + [gauss16, radial16, sim16]
            self.film16 = nn.Sequential(
                nn.Linear(128 + 256 + 2, 192),
                nn.SiLU(inplace=True),
                nn.Linear(192, 192),  # gamma (96) + beta (96)
            )
            self.prompt_prop16 = AxialBiGRU2D(96, v_h_v=True)  # V -> H -> V wrap-around tracer!

            self.dec_p8_proj = nn.Conv2d(128, 64, 1, bias=False)
            self.dec_up8 = ResGNBlock(96 + 64 + 1, 64)  # + gauss8
            self.prompt_prop8 = AxialBiGRU2D(64, v_h_v=False)  # Fine stride=8 V+H separation of close parallel bundles!

            self.dec_p4_proj = nn.Conv2d(128, 64, 1, bias=False)
            self.dec_up4 = ResGNBlock(64 + 64 + 4 + 2, 48)  # + v2_s4(4) + gauss4 + sim4
            self.mask_head = nn.Conv2d(48, 1, 1)

            self.valid_mlp = nn.Sequential(
                nn.Linear(96 + 96 + 4 + 3, 128),
                nn.SiLU(inplace=True),
                nn.Linear(128, 1),
            )

        def encode(self, x8: torch.Tensor) -> dict[str, torch.Tensor]:
            rgb = x8[:, :3]
            mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            c4, c8, c16, c32 = self.encoder((rgb - mean) / std)[-4:]

            aux4 = self.aux_stem(x8)
            if aux4.shape[-2:] != c4.shape[-2:]:
                aux4 = F.interpolate(aux4, size=c4.shape[-2:], mode="bilinear", align_corners=False)

            p32 = self.axial32(self.lat32(c32))
            p16 = self.fpn16(
                torch.cat([F.interpolate(p32, size=c16.shape[-2:], mode="bilinear", align_corners=False), self.lat16(c16)], dim=1)
            )
            p16 = self.axial16(p16)
            p8 = self.fpn8(
                torch.cat([F.interpolate(p16, size=c8.shape[-2:], mode="bilinear", align_corners=False), self.lat8(c8)], dim=1)
            )
            p4 = self.fpn4(
                torch.cat([F.interpolate(p8, size=c4.shape[-2:], mode="bilinear", align_corners=False), self.lat4(c4), aux4], dim=1)
            )

            fg_logit = self.fg_head(p4)
            v2_s4 = F.max_pool2d(x8[:, 4:8], kernel_size=4, stride=4)
            if v2_s4.shape[-2:] != p4.shape[-2:]:
                v2_s4 = F.interpolate(v2_s4, size=p4.shape[-2:], mode="bilinear", align_corners=False)

            return {
                "p16": p16,
                "p8": p8,
                "p4": p4,
                "p16_dec": self.dec_p16_proj(p16),
                "p8_dec": self.dec_p8_proj(p8),
                "p4_dec": self.dec_p4_proj(p4),
                "v2_s4": v2_s4,
                "fg_logit": fg_logit,
            }

        @staticmethod
        def _sample_at_xy(feat: torch.Tensor, xy_norm: torch.Tensor) -> torch.Tensor:
            """Sample `(1, C, H, W)` at `(P, 2)` normalized `[-1, 1]` coords -> `(P, C)`."""
            grid = xy_norm.view(1, -1, 1, 2).to(dtype=feat.dtype)
            sampled = F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=False)
            return sampled[0, :, :, 0].transpose(0, 1).contiguous()

        @staticmethod
        def _make_gauss(
            cx: torch.Tensor,
            cy: torch.Tensor,
            h: int,
            w: int,
            sigma: float,
            dtype: torch.dtype,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Return `(gauss (P,1,H,W), radial (P,1,H,W))` around `(cx, cy)`."""
            ys = torch.arange(h, device=cx.device, dtype=torch.float32).view(1, h, 1)
            xs = torch.arange(w, device=cx.device, dtype=torch.float32).view(1, 1, w)
            dx = xs - cx.float().view(-1, 1, 1)
            dy = ys - cy.float().view(-1, 1, 1)
            d2 = dx * dx + dy * dy
            g = torch.exp(-0.5 * d2 / (float(sigma) ** 2)).unsqueeze(1).to(dtype)
            r = torch.exp(-torch.sqrt(d2 + 1e-4) / 12.0).unsqueeze(1).to(dtype)
            return g, r

        def decode_prompts(
            self,
            enc: dict[str, torch.Tensor],
            prompt_xy_s4: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            """Decode `P` prompts `(P, 2)` `(cx, cy)` at `stride=4` for a single encoded window (`B=1`)."""
            p16 = enc["p16"]
            p4 = enc["p4"]
            p16_dec = enc["p16_dec"]
            p8_dec = enc["p8_dec"]
            p4_dec = enc["p4_dec"]
            v2_s4 = enc["v2_s4"]

            P = int(prompt_xy_s4.shape[0])
            _, _, hh4, ww4 = p4.shape
            _, _, hh8, ww8 = p8_dec.shape
            _, _, hh16, ww16 = p16.shape
            dtype = p4.dtype

            cx4 = prompt_xy_s4[:, 0].float().clamp(0.0, float(max(0, ww4 - 1)))
            cy4 = prompt_xy_s4[:, 1].float().clamp(0.0, float(max(0, hh4 - 1)))
            nx = (2.0 * (cx4 + 0.5) / float(ww4)) - 1.0
            ny = (2.0 * (cy4 + 0.5) / float(hh4)) - 1.0
            xy_norm = torch.stack([nx, ny], dim=-1)  # (P, 2)

            e4 = self._sample_at_xy(p4, xy_norm)  # (P, 128)
            e16 = self._sample_at_xy(p16, xy_norm)  # (P, 256)
            v2_loc = self._sample_at_xy(v2_s4, xy_norm)  # (P, 4)

            # Cosine similarity maps against prompt appearance
            p16_n = F.normalize(p16[0].float(), dim=0, eps=1e-5)
            e16_n = F.normalize(e16.float(), dim=1, eps=1e-5)
            sim16 = torch.einsum("pc,chw->phw", e16_n, p16_n).unsqueeze(1).to(dtype)  # (P,1,H16,W16)

            p4_n = F.normalize(p4[0].float(), dim=0, eps=1e-5)
            e4_n = F.normalize(e4.float(), dim=1, eps=1e-5)
            sim4 = torch.einsum("pc,chw->phw", e4_n, p4_n).unsqueeze(1).to(dtype)  # (P,1,H4,W4)

            g16, r16 = self._make_gauss(cx4 * (ww16 / float(ww4)), cy4 * (hh16 / float(hh4)), hh16, ww16, sigma=1.5, dtype=dtype)
            g8, _ = self._make_gauss(cx4 * (ww8 / float(ww4)), cy4 * (hh8 / float(hh4)), hh8, ww8, sigma=1.5, dtype=dtype)
            g4, _ = self._make_gauss(cx4, cy4, hh4, ww4, sigma=1.2, dtype=dtype)

            # Stride-16 FiLM + V -> H -> V Axial BiGRU propagation
            x16 = torch.cat([p16_dec.expand(P, -1, -1, -1), g16, r16, sim16], dim=1)
            f16 = self.dec_in16(x16)
            coord_f = torch.stack([cx4 / float(max(1, ww4)), cy4 / float(max(1, hh4))], dim=-1).to(dtype)
            gb = self.film16(torch.cat([e4, e16, coord_f], dim=1))
            gamma, beta = gb.chunk(2, dim=1)
            f16 = f16 * (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)
            f16 = self.prompt_prop16(f16)

            # Stride-8 fine Axial BiGRU refinement & Stride-4 crisp mask refinement
            f8 = self.dec_up8(
                torch.cat([F.interpolate(f16, size=(hh8, ww8), mode="bilinear", align_corners=False), p8_dec.expand(P, -1, -1, -1), g8], dim=1)
            )
            f8 = self.prompt_prop8(f8)
            f4 = self.dec_up4(
                torch.cat(
                    [
                        F.interpolate(f8, size=(hh4, ww4), mode="bilinear", align_corners=False),
                        p4_dec.expand(P, -1, -1, -1),
                        v2_s4.expand(P, -1, -1, -1),
                        g4,
                        sim4,
                    ],
                    dim=1,
                )
            )
            mask_logits = self.mask_head(f4).squeeze(1)  # (P, H4, W4)

            # Calibrated valid-curve probability head
            with torch.amp.autocast("cuda", enabled=False):
                m_prob = torch.sigmoid(mask_logits.float()).detach()
                m_prob16 = F.adaptive_avg_pool2d(m_prob.unsqueeze(1), (hh16, ww16))
                f16_f = f16.float()
                w_sum = m_prob16.sum(dim=(2, 3)).clamp_min(1.0)
                w_pool = (f16_f * m_prob16).sum(dim=(2, 3)) / w_sum  # (P, 96)
                # Sample each prompt's own propagated feature at its click coordinate
                grid_p = xy_norm.view(P, 1, 1, 2).float()
                loc_f16 = F.grid_sample(f16_f, grid_p, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0, 0]
                mean_p = m_prob.mean(dim=(1, 2), keepdim=False).unsqueeze(1)
                max_p = m_prob.amax(dim=(1, 2)).unsqueeze(1)
                log_area = torch.log1p(m_prob.sum(dim=(1, 2))).unsqueeze(1) / 8.0
                v_in = torch.cat([w_pool, loc_f16, v2_loc.float(), mean_p, max_p, log_area], dim=1)
                valid_logits = self.valid_mlp(v_in).squeeze(1)

            return {"mask_logits": mask_logits, "valid_logits": valid_logits}

        def forward(self, x8: torch.Tensor, prompt_xy_s4: torch.Tensor) -> dict[str, torch.Tensor]:
            enc = self.encode(x8)
            dec = self.decode_prompts(enc, prompt_xy_s4)
            dec["fg_logit"] = enc["fg_logit"]
            return dec

    return ClickToTraceNet()


def click_to_trace_loss(
    out: dict[str, Any],
    gt_masks: Any,
    gt_valid: Any,
    all_gt_union: Any,
    overlap: Any,
    valid_zone: Any,
    *,
    num_bce_pts: int = 8192,
    w_dice: float = 5.0,
    w_bce: float = 2.0,
    w_neg_mask: float = 1.0,
    w_valid: float = 2.0,
    w_fg: float = 1.0,
) -> tuple[Any, dict[str, float]]:
    """Direct 1-to-1 loss for Click-to-Trace (no Hungarian matching, calibrated BCE valid head)."""
    import torch
    import torch.nn.functional as F

    mask_logits = out["mask_logits"].float()  # (P, H4, W4)
    valid_logits = out["valid_logits"].float()  # (P,)
    fg_logit = out["fg_logit"][0, 0].float()  # (H4, W4)

    P, h4, w4 = mask_logits.shape
    gt_m = gt_masks.float()[:, :h4, :w4]
    gt_v = gt_valid.float()
    ov = overlap.float()[:h4, :w4]
    vz = valid_zone.float()[:h4, :w4]
    gt_u = all_gt_union.float()[:h4, :w4]

    # Crop logits if padded larger than targets
    th, tw = gt_m.shape[1], gt_m.shape[2]
    ml = mask_logits[:, :th, :tw]
    fgl = fg_logit[:th, :tw]

    pos_idx = torch.nonzero(gt_v > 0.5, as_tuple=False).squeeze(1)
    neg_idx = torch.nonzero(gt_v < 0.5, as_tuple=False).squeeze(1)

    zero = ml.sum() * 0.0
    loss_dice = zero
    loss_bce = zero
    dice_coef_val = 0.0

    if len(pos_idx) > 0:
        ml_p = ml[pos_idx]  # (Np, th, tw)
        gt_p = gt_m[pos_idx]
        prob_p = torch.sigmoid(ml_p)

        # Full-grid fp32 squared-denom Dice (matches zone_loss_v2; prevents 194k bg pixels from
        # drowning out ~400 thin-curve pixels when bg probs are ~0.01) with 3x crossing weighting.
        pix_w = vz.unsqueeze(0) * (1.0 + 2.0 * ov.unsqueeze(0))
        inter = (prob_p * gt_p * pix_w).sum(dim=(1, 2))
        denom = ((prob_p.square() + gt_p.square()) * pix_w).sum(dim=(1, 2)).clamp_min(1.0)
        d_per = (2.0 * inter + 1.0) / (denom + 1.0)
        loss_dice = (1.0 - d_per).mean()
        dice_coef_val = float(d_per.detach().mean().item())

        # Hard-negative-aware point-sampled BCE: 25% pos / 50% hard-neg (other curves + boundary + FPs) / 25% uniform
        bce_list = []
        vz_flat = vz.reshape(-1) > 0.5
        gt_u_bool = gt_u > 0.5
        k_fg = max(1, int(round(0.25 * num_bce_pts)))
        k_hn = max(1, int(round(0.50 * num_bce_pts)))
        k_uni = max(1, num_bce_pts - k_fg - k_hn)

        valid_ids = torch.nonzero(vz_flat, as_tuple=False).squeeze(1)
        for j in range(len(pos_idx)):
            gj = gt_p[j]
            lj = ml_p[j]
            pj = prob_p[j].detach()
            # 2-cell boundary halo around target curve (5x5 maxpool minus target)
            dil = F.max_pool2d(gj.unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2)[0, 0] > 0.5
            halo = dil & (gj < 0.5)
            other_gt = gt_u_bool & (gj < 0.5)
            fp_now = (pj > 0.20) & (gj < 0.5)
            hn_mask = (halo | other_gt | fp_now) & (vz > 0.5)

            fg_ids = torch.nonzero((gj > 0.5).reshape(-1), as_tuple=False).squeeze(1)
            hn_ids = torch.nonzero(hn_mask.reshape(-1), as_tuple=False).squeeze(1)

            chosen_parts = []
            if len(fg_ids) > 0:
                chosen_parts.append(fg_ids[torch.randint(0, len(fg_ids), (k_fg,), device=ml.device)])
            if len(hn_ids) > 0:
                chosen_parts.append(hn_ids[torch.randint(0, len(hn_ids), (k_hn,), device=ml.device)])
            if len(valid_ids) > 0:
                chosen_parts.append(valid_ids[torch.randint(0, len(valid_ids), (k_uni,), device=ml.device)])
            if chosen_parts:
                idx_s = torch.cat(chosen_parts, dim=0)
                bce_list.append(F.binary_cross_entropy_with_logits(lj.reshape(-1)[idx_s], gj.reshape(-1)[idx_s]))
        if bce_list:
            loss_bce = torch.stack(bce_list).mean()

    loss_neg_m = zero
    if len(neg_idx) > 0:
        ml_n = ml[neg_idx].reshape(len(neg_idx), -1)  # (Nn, th*tw)
        k_top = min(1024, ml_n.shape[1])
        top_v, _ = torch.topk(ml_n, k=k_top, dim=1)
        uni_idx = torch.randint(0, ml_n.shape[1], (k_top,), device=ml.device)
        uni_v = ml_n[:, uni_idx]
        neg_cat = torch.cat([top_v, uni_v], dim=1)
        loss_neg_m = F.binary_cross_entropy_with_logits(neg_cat, torch.zeros_like(neg_cat))

    loss_valid = F.binary_cross_entropy_with_logits(valid_logits, gt_v)

    # Auxiliary dense foreground head (all GT curves union inside valid_zone; 0 outside zone!)
    fg_prob = torch.sigmoid(fgl)
    fg_bce_map = F.binary_cross_entropy_with_logits(fgl, gt_u, reduction="none") * (1.0 + 4.0 * gt_u) * vz
    fg_bce = fg_bce_map.sum() / vz.sum().clamp_min(1.0)
    out_vz = 1.0 - vz
    fg_bce_out = (
        (F.binary_cross_entropy_with_logits(fgl, torch.zeros_like(gt_u), reduction="none") * out_vz).sum()
        / out_vz.sum().clamp_min(1.0)
    ) if out_vz.sum() > 0 else zero
    fg_inter = (fg_prob * gt_u * vz).sum()
    fg_dice = 1.0 - (2.0 * fg_inter + 1.0) / (((fg_prob.square() + gt_u.square()) * vz).sum() + 1.0)
    loss_fg = fg_bce + 0.5 * fg_bce_out + fg_dice

    total = (
        float(w_dice) * loss_dice
        + float(w_bce) * loss_bce
        + float(w_neg_mask) * loss_neg_m
        + float(w_valid) * loss_valid
        + float(w_fg) * loss_fg
    )
    metrics = {
        "loss": float(total.detach().item()),
        "dice": float(loss_dice.detach().item()),
        "dice_coef": dice_coef_val,
        "bce": float(loss_bce.detach().item()),
        "neg_m": float(loss_neg_m.detach().item()),
        "valid": float(loss_valid.detach().item()),
        "fg": float(loss_fg.detach().item()),
        "p_val_pos": float(torch.sigmoid(valid_logits[pos_idx]).mean().item()) if len(pos_idx) else 0.0,
        "p_val_neg": float(torch.sigmoid(valid_logits[neg_idx]).mean().item()) if len(neg_idx) else 0.0,
    }
    return total, metrics


def infer_window_click_to_trace(
    model: Any,
    x8_hw: np.ndarray,
    v2_c10_full: np.ndarray,
    win: ScoringWindow,
    device: Any,
    *,
    seed_thr: float = 0.35,
    seed_thr_shared: float = 0.45,
    valid_thr: float = 0.50,
    mask_thr: float = 0.45,
    dedup_iou: float = 0.85,
    max_clicks: int = 64,
    max_curves: int = 32,
    min_mask_cells: int = 8,
    use_bf16: bool = True,
) -> tuple[list[list[Any]], dict[str, Any]]:
    """Greedy uncovered-ridge Click-to-Trace inference on one window -> decoded curves."""
    import torch

    x_pad, orig_h, orig_w = pad_to_multiple(x8_hw, multiple=32, pad_val=0.0)
    h4 = int(math.ceil(orig_h / MASK_STRIDE))
    w4 = int(math.ceil(orig_w / MASK_STRIDE))
    b0 = int(max(0, math.floor((win.y_score0 - win.y_ctx0) / MASK_STRIDE)))
    b1 = int(min(h4, max(b0 + 1, math.ceil((win.y_score1 - win.y_ctx0) / MASK_STRIDE))))

    dev_s = str(device)
    use_amp = dev_s.startswith("cuda") and torch.cuda.is_available() and use_bf16
    x_t = torch.from_numpy(x_pad[None]).to(device=device, dtype=torch.float32)

    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            enc = model.encode(x_t)

        fg_p4 = torch.sigmoid(enc["fg_logit"][0, 0].float()).cpu().numpy()[:h4, :w4]
        v2_s4 = enc["v2_s4"][0].float().cpu().numpy()[:, :h4, :w4]  # c10, valley, mult2, in_zone

        # Seed from learned annotated-curve ridge `fg_p4` strictly inside `v2_in_zone`
        ridge4 = fg_p4 if float((fg_p4[b0:b1] * (v2_s4[3, b0:b1] >= 0.25)).max()) >= float(seed_thr) else np.maximum(fg_p4, 0.7 * v2_s4[0])
        in_z4 = v2_s4[3] >= 0.25
        mult2_4 = v2_s4[2]

        score_mask = np.zeros((h4, w4), dtype=bool)
        score_mask[b0:b1, :] = True
        active_ridge = ridge4 * (score_mask & in_z4).astype(np.float32)

        covered = np.zeros((h4, w4), dtype=bool)
        tried = np.zeros((h4, w4), dtype=bool)
        dil_k = np.ones((3, 3), dtype=np.uint8)

        accepted_masks: list[np.ndarray] = []
        accepted_scores: list[float] = []
        n_clicks = 0

        for _ in range(int(max_clicks)):
            if len(accepted_masks) >= int(max_curves):
                break
            avail = (~covered) & (~tried) & score_mask & in_z4
            # Pass 1: isolated (non-shared) ridge points first so every branch gets its own clean seed
            iso_cand = avail & (active_ridge >= float(seed_thr)) & (mult2_4 < 0.40)
            if iso_cand.any():
                prio = np.where(iso_cand, active_ridge * (1.0 - 0.5 * mult2_4), -1.0)
            else:
                sh_cand = avail & (active_ridge >= float(seed_thr_shared))
                if not sh_cand.any():
                    break
                prio = np.where(sh_cand, active_ridge, -1.0)

            flat_best = int(np.argmax(prio))
            if float(prio.flat[flat_best]) < 0.0:
                break
            cy, cx = divmod(flat_best, w4)
            n_clicks += 1

            # Mark neighborhood around clicked seed as tried (wider vertically if rejected)
            tried[max(0, cy - 2):min(h4, cy + 3), max(0, cx - 2):min(w4, cx + 3)] = True

            pt_t = torch.tensor([[float(cx), float(cy)]], device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                dec = model.decode_prompts(enc, pt_t)
            p_val = float(torch.sigmoid(dec["valid_logits"][0].float()).item())
            if p_val < float(valid_thr):
                tried[max(0, cy - 4):min(h4, cy + 5), max(0, cx - 2):min(w4, cx + 3)] = True
                continue

            m_prob = torch.sigmoid(dec["mask_logits"][0].float()).cpu().numpy()[:h4, :w4]
            bin_m = m_prob > float(mask_thr)
            if int(bin_m[b0:b1].sum()) < int(min_mask_cells):
                continue

            # Deduplicate against already-accepted curves inside scored band (IoU OR sub-fragment containment)
            band_cur = bin_m[b0:b1]
            area_cur = int(band_cur.sum())
            is_dup = False
            for prev_m in accepted_masks:
                band_prev = prev_m[b0:b1]
                inter = int((band_cur & band_prev).sum())
                if inter == 0:
                    continue
                area_prev = int(band_prev.sum())
                union = area_cur + area_prev - inter
                min_a = max(1, min(area_cur, area_prev))
                if (union > 0 and (inter / union) >= float(dedup_iou)) or ((inter / min_a) >= 0.85):
                    is_dup = True
                    break

            # Always mark predicted curve band as covered so we move on to uncovered branches
            covered |= cv2.dilate(bin_m.astype(np.uint8), dil_k, iterations=1) > 0
            if not is_dup:
                accepted_masks.append(bin_m)
                accepted_scores.append(p_val)

    curves = decode_masks_to_curves(
        accepted_masks,
        v2_c10_full,
        mask_stride=MASK_STRIDE,
        mask_thr=0.5,
        tau=2.5,
        min_prob=0.18,
        min_len=MIN_LEN,
    )
    return curves, {
        "n_clicks": n_clicks,
        "n_masks": len(accepted_masks),
        "n_curves": len(curves),
        "mean_valid_p": float(np.mean(accepted_scores)) if accepted_scores else 0.0,
    }
