"""TEST A — Seed2Curve (K=1 Seed-Conditioned Single-Curve Tracer for Crowded `gt >= 6` Windows).

Strictly commercial-clean MIT / ImageNet-1k ONLY architecture:
  * Encoder (runs 1x per window):
      - `convnext_small.fb_in1k` [MIT, in1k-only] (`features_only=True`, channels `[96, 192, 384, 768]`)
      - 2-layer global self-attention (with 2D sin-cos PE) on `1/32` (`p32`, 256-D)
      - Parallel full-res 4-ch `[R, G, B, rel_x]` `stride-2` stem (`aux_s1 -> aux_s2 -> aux_s4`)
      - Top-down FPN all the way to `stride=2` (`p2`, 64-D)
  * Prompt Encoder (zero blurry Gaussian blobs!):
      - Exact sub-pixel `F.grid_sample` at `(x0, y0)` on `p2`, `p8`, `p32`
      - Raw full-res local `15 x 7` (`H=15, W=7`) RGB+rel_x patch around `(x0, y0)` via sub-pixel `grid_sample` -> mini-CNN
      - 2-layer Cross-Attention from seed token to global `1/32` tokens
  * Dual Output Heads at `stride=2`:
      - 2D mask head (`mask_logit`): BCE with `5x` weight on pixels of OTHER GT curves in the window + full-grid fp32 Dice
      - 1D row-wise head (`row_x_logit` + `row_present_logit`): row-wise Cross-Entropy along `x` on non-wrap rows +
        per-row existence BCE
  * Zero `v2` cache dependency (runs directly on raw RGB/1-bit/P windows -> authentic 35% synthetic 1-bit/P aug!).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.click_to_trace import pad_to_multiple
from src.window_query_segmenter import (
    MIN_LEN,
    ScoringWindow,
    _clip_poly_y_band,
    _has_scored_run_in_zone,
    local_zone_rects,
    parts_to_curve,
    snap_parts_to_ridge,
    trace_mask_polylines,
    zone_mask,
)

S2C_BACKBONE_DEFAULT = "convnext_small.fb_in1k"
S2C_STRIDE = 2


def _gn(c: int) -> nn.GroupNorm:
    g = 8
    while g > 1 and (c % g) != 0:
        g //= 2
    return nn.GroupNorm(g, c)


def _sincos_2d_pe(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return `(1, h*w, dim)` 2D sinusoidal positional encoding."""
    assert dim % 4 == 0
    q = dim // 4
    omega = torch.arange(q, device=device, dtype=torch.float32) / float(max(1, q))
    omega = 1.0 / (10000.0 ** omega)
    ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32) * math.pi
    xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32) * math.pi
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    out_y = yy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = xx.reshape(-1, 1) * omega.unsqueeze(0)
    pe = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
    return pe.unsqueeze(0).to(dtype)


def _sincos_point_pe(xn: torch.Tensor, yn: torch.Tensor, dim: int = 32) -> torch.Tensor:
    """Encode `(K,)` normalized coords in `[0, 1]` -> `(K, dim)`."""
    q = dim // 4
    omega = torch.arange(q, device=xn.device, dtype=torch.float32) / float(max(1, q))
    omega = 1.0 / (10000.0 ** omega)
    ay = (yn.float() * 2.0 - 1.0).unsqueeze(1) * math.pi * omega.unsqueeze(0)
    ax = (xn.float() * 2.0 - 1.0).unsqueeze(1) * math.pi * omega.unsqueeze(0)
    return torch.cat([torch.sin(ay), torch.cos(ay), torch.sin(ax), torch.cos(ax)], dim=1)


class _ConvGNAct(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, stride=s, padding=k // 2, bias=False)
        self.norm = _gn(out_c)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _ResGNBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.c1 = _ConvGNAct(in_c, out_c, 3, 1)
        self.c2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.n2 = _gn(out_c)
        self.skip = nn.Identity() if in_c == out_c else nn.Conv2d(in_c, out_c, 1, bias=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.n2(self.c2(self.c1(x))) + self.skip(x))


class _CrossAttnLayer(nn.Module):
    def __init__(self, dim: int = 256, nhead: int = 8):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, nhead, dropout=0.0, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        out, _ = self.attn(qn, kvn, kvn, need_weights=False)
        q = q + out
        q = q + self.ff(self.norm_ff(q))
        return q


class Seed2CurveNet(nn.Module):
    """K=1 Seed-Conditioned Dual-Head (2D Mask + 1D Row-Wise Softmax) Curve Tracer."""

    def __init__(
        self,
        backbone: str = S2C_BACKBONE_DEFAULT,
        pretrained: bool = True,
        grad_checkpointing: bool = True,
        d_model: int = 256,
    ):
        super().__init__()
        import timm

        # Strict commercial-clean license & in1k-only guard
        if pretrained:
            cfg = timm.get_pretrained_cfg(backbone)
            if cfg is None:
                raise RuntimeError(f"Unknown timm backbone: {backbone}")
            lic = str(getattr(cfg, "license", "")).lower().strip()
            if lic not in ("mit", "apache-2.0", "bsd-3-clause"):
                raise RuntimeError(f"Disallowed license for {backbone}: {lic}")
            if "in1k" not in backbone.lower() or "in22k" in backbone.lower():
                raise RuntimeError(f"Backbone must be in1k-only: {backbone}")

        self.backbone_name = backbone
        self.encoder = timm.create_model(backbone, pretrained=pretrained, features_only=True, in_chans=3)
        if grad_checkpointing and hasattr(self.encoder, "set_grad_checkpointing"):
            self.encoder.set_grad_checkpointing(True)
        enc_ch = self.encoder.feature_info.channels()[-4:]

        # Parallel full-res stride-2 stem on raw 4-ch [R, G, B, rel_x]
        self.aux_s1 = _ConvGNAct(4, 32, 3, 1)
        self.aux_s2 = _ConvGNAct(32, 64, 3, 2)
        self.aux_s4 = _ConvGNAct(64, 96, 3, 2)

        # 2-layer global self-attention on 1/32
        self.lat32 = nn.Conv2d(enc_ch[3], d_model, 1, bias=False)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.self_attn32 = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.norm32 = _gn(d_model)

        # Top-down FPN -> 1/2 (stride=2)
        self.lat16 = nn.Conv2d(enc_ch[2], d_model, 1, bias=False)
        self.fpn16 = _ResGNBlock(d_model + d_model, d_model)
        self.lat8 = nn.Conv2d(enc_ch[1], 128, 1, bias=False)
        self.fpn8 = _ResGNBlock(d_model + 128, 128)
        self.lat4 = nn.Conv2d(enc_ch[0], 96, 1, bias=False)
        self.fpn4 = _ResGNBlock(128 + 96 + 96, 96)
        self.fpn2 = _ResGNBlock(96 + 64, 64)

        # Raw 15x7 local seed patch encoder (captures exact ink color, stroke width, dash & local slope!)
        self.patch_cnn = nn.Sequential(
            _ConvGNAct(4, 32, 3, 1),
            _ConvGNAct(32, 64, 3, 2),
            nn.AdaptiveAvgPool2d((2, 1)),
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.GELU(),
        )

        # Fuse sub-pixel grid_sample(p2, p8, p32) + 15x7 raw patch + point PE -> 256-D seed token
        self.seed_proj = nn.Sequential(
            nn.Linear(64 + 128 + d_model + 128 + 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 2-layer Cross-Attention: seed token attends over global 1/32 memory tokens
        self.cross_attn = nn.ModuleList([_CrossAttnLayer(d_model, nhead=8) for _ in range(2)])
        self.q_norm = nn.LayerNorm(d_model)

        # Multi-head spatial attention correlation maps on 1/32 and 1/16 -> 16-ch global spatial guide for stride=2!
        self.n_corr_heads = 8
        self.corr_dim = 32
        self.q_corr32 = nn.Linear(d_model, self.n_corr_heads * self.corr_dim)
        self.k_corr32 = nn.Conv2d(d_model, self.n_corr_heads * self.corr_dim, 1, bias=False)
        self.q_corr16 = nn.Linear(d_model, self.n_corr_heads * self.corr_dim)
        self.k_corr16 = nn.Conv2d(d_model, self.n_corr_heads * self.corr_dim, 1, bias=False)
        self.guide_conv16 = _ConvGNAct(self.n_corr_heads * 2, 16, 3, 1)

        # FiLM-modulated stride-2 decoder head (shared by 2D mask + 1D row-wise heads)
        self.film1 = nn.Linear(d_model, 64 * 2)
        self.dec_c1 = _ConvGNAct(64 + 16 + 2, 48, 3, 1)  # + 16ch spatial cross-attn guide + sharp (dx, dy)
        self.film2 = nn.Linear(d_model, 48 * 2)
        self.dec_c2 = _ConvGNAct(48, 48, 3, 1)

        self.mask_head = nn.Conv2d(48, 1, 1)
        self.row_x_head = nn.Conv2d(48, 1, 1)
        self.row_pres_head = nn.Sequential(
            nn.Linear(96, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def encode_image(self, x4: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run image encoder ONCE for a single padded window `(1, 4, H, W)`."""
        assert x4.shape[0] == 1, "encode_image expects batch=1 window (multi-seed batching happens in decode_seeds)"
        rgb = x4[:, :3]
        mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        c4, c8, c16, c32 = self.encoder((rgb - mean) / std)[-4:]

        s1 = self.aux_s1(x4)
        s2 = self.aux_s2(s1)
        s4 = self.aux_s4(s2)
        if s4.shape[-2:] != c4.shape[-2:]:
            s4 = F.interpolate(s4, size=c4.shape[-2:], mode="bilinear", align_corners=False)

        p32_in = self.lat32(c32)
        _, c_m, h32, w32 = p32_in.shape
        pe32 = _sincos_2d_pe(h32, w32, c_m, p32_in.device, p32_in.dtype)
        tok32 = p32_in.flatten(2).transpose(1, 2) + pe32  # (1, h32*w32, 256)
        tok32 = self.self_attn32(tok32)
        p32 = self.norm32(tok32.transpose(1, 2).reshape(1, c_m, h32, w32) + p32_in)
        mem32 = p32.flatten(2).transpose(1, 2) + pe32  # (1, N32, 256)

        p16 = self.fpn16(
            torch.cat([F.interpolate(p32, size=c16.shape[-2:], mode="bilinear", align_corners=False), self.lat16(c16)], dim=1)
        )
        p8 = self.fpn8(
            torch.cat([F.interpolate(p16, size=c8.shape[-2:], mode="bilinear", align_corners=False), self.lat8(c8)], dim=1)
        )
        p4 = self.fpn4(
            torch.cat([F.interpolate(p8, size=c4.shape[-2:], mode="bilinear", align_corners=False), self.lat4(c4), s4], dim=1)
        )
        p2 = self.fpn2(
            torch.cat([F.interpolate(p4, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1)
        )
        return {
            "x4": x4,
            "p2": p2,
            "p8": p8,
            "p16": p16,
            "p32": p32,
            "mem32": mem32,
        }

    def _extract_raw_patches_15x7(self, x4: torch.Tensor, seeds_xy: torch.Tensor) -> torch.Tensor:
        """Sub-pixel extract raw `15 x 7` (`H=15, W=7`) patches from `x4 (1, 4, H, W)` around `seeds_xy (K, 2)`."""
        _, _, H, W = x4.shape
        K = seeds_xy.shape[0]
        dy = torch.arange(-7, 8, device=x4.device, dtype=torch.float32)  # 15 rows
        dx = torch.arange(-3, 4, device=x4.device, dtype=torch.float32)  # 7 cols
        gy, gx = torch.meshgrid(dy, dx, indexing="ij")  # (15, 7)

        px = seeds_xy[:, 0].float().view(K, 1, 1) + gx.unsqueeze(0)
        py = seeds_xy[:, 1].float().view(K, 1, 1) + gy.unsqueeze(0)
        # align_corners=False normalized coords in [-1, 1]
        nx = (px + 0.5) / float(W) * 2.0 - 1.0
        ny = (py + 0.5) / float(H) * 2.0 - 1.0
        grid = torch.stack([nx, ny], dim=-1)  # (K, 15, 7, 2)
        x_exp = x4.float().expand(K, -1, -1, -1)
        patches = F.grid_sample(x_exp, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return patches.to(x4.dtype)

    def decode_seeds(
        self,
        enc: dict[str, torch.Tensor],
        seeds_xy: torch.Tensor,
        *,
        chunk_k: int = 8,
    ) -> dict[str, torch.Tensor]:
        """Decode `K` seed prompts `(K, 2)` `[x_px, y_px]` from pre-encoded window features."""
        x4 = enc["x4"]
        p2 = enc["p2"]
        p8 = enc["p8"]
        p16 = enc["p16"]
        p32 = enc["p32"]
        mem32 = enc["mem32"]
        _, _, H, W = x4.shape
        _, _, h2, w2 = p2.shape
        _, _, h16, w16 = p16.shape
        _, _, h32, w32 = p32.shape
        K = int(seeds_xy.shape[0])

        # Normalized point grid for exact sub-pixel grid_sample
        nx = (seeds_xy[:, 0].float() + 0.5) / float(W) * 2.0 - 1.0
        ny = (seeds_xy[:, 1].float() + 0.5) / float(H) * 2.0 - 1.0
        pt_grid = torch.stack([nx, ny], dim=-1).view(1, K, 1, 2)  # (1, K, 1, 2)

        def _sample_pt(feat: torch.Tensor) -> torch.Tensor:
            s = F.grid_sample(feat.float(), pt_grid, mode="bilinear", padding_mode="border", align_corners=False)
            return s[0, :, :, 0].transpose(0, 1).to(feat.dtype)  # (K, C)

        f2 = _sample_pt(p2)
        f8 = _sample_pt(p8)
        f32 = _sample_pt(p32)
        raw_patches = self._extract_raw_patches_15x7(x4, seeds_xy)
        f_patch = self.patch_cnn(raw_patches)
        f_pe = _sincos_point_pe(seeds_xy[:, 0] / float(W), seeds_xy[:, 1] / float(H), dim=32).to(p2.dtype)

        q = self.seed_proj(torch.cat([f2, f8, f32, f_patch, f_pe], dim=-1)).unsqueeze(0)  # (1, K, 256)
        for layer in self.cross_attn:
            q = layer(q, mem32)
        q = self.q_norm(q)[0]  # (K, 256)

        # Compute multi-head spatial correlation maps on 1/32 and 1/16 (global 1600px spatial guide!)
        nh, cd = self.n_corr_heads, self.corr_dim
        scale_c = 1.0 / math.sqrt(float(cd))
        k32 = self.k_corr32(p32).view(nh, cd, h32, w32)
        q32 = self.q_corr32(q).view(K, nh, cd)
        corr32 = torch.einsum("khc,hcyx->khyx", q32, k32) * scale_c  # (K, 8, h32, w32)
        corr32_up = F.interpolate(corr32, size=(h16, w16), mode="bilinear", align_corners=False)

        k16 = self.k_corr16(p16).view(nh, cd, h16, w16)
        q16 = self.q_corr16(q).view(K, nh, cd)
        corr16 = torch.einsum("khc,hcyx->khyx", q16, k16) * scale_c  # (K, 8, h16, w16)
        guide16 = self.guide_conv16(torch.cat([corr16, corr32_up], dim=1))  # (K, 16, h16, w16)

        # Sharp relative coordinate grid on stride=2 (NO blurry Gaussian!)
        ys_g = (torch.arange(h2, device=p2.device, dtype=torch.float32) * 2.0 + 0.5) / float(H)
        xs_g = (torch.arange(w2, device=p2.device, dtype=torch.float32) * 2.0 + 0.5) / float(W)
        yy, xx = torch.meshgrid(ys_g, xs_g, indexing="ij")  # (h2, w2)

        mask_chunks, rowx_chunks, pres_chunks = [], [], []
        for s0 in range(0, K, max(1, int(chunk_k))):
            s1 = min(K, s0 + max(1, int(chunk_k)))
            kc = s1 - s0
            qk = q[s0:s1]
            sk = seeds_xy[s0:s1].float()
            gk2 = F.interpolate(guide16[s0:s1], size=(h2, w2), mode="bilinear", align_corners=False)

            dx_map = (xx.unsqueeze(0) - (sk[:, 0] / float(W)).view(kc, 1, 1)).to(p2.dtype)
            dy_map = (yy.unsqueeze(0) - (sk[:, 1] / float(H)).view(kc, 1, 1)).to(p2.dtype)

            g1, b1 = self.film1(qk).chunk(2, dim=-1)
            h = p2.expand(kc, -1, -1, -1) * (1.0 + g1.view(kc, 64, 1, 1)) + b1.view(kc, 64, 1, 1)
            h = self.dec_c1(torch.cat([h, gk2, dx_map.unsqueeze(1), dy_map.unsqueeze(1)], dim=1))

            g2, b2 = self.film2(qk).chunk(2, dim=-1)
            h = h * (1.0 + g2.view(kc, 48, 1, 1)) + b2.view(kc, 48, 1, 1)
            h = self.dec_c2(h)

            mask_chunks.append(self.mask_head(h)[:, 0])  # (kc, h2, w2)
            rowx_chunks.append(self.row_x_head(h)[:, 0])  # (kc, h2, w2)

            row_avg = h.mean(dim=-1)  # (kc, 48, h2)
            row_max = h.amax(dim=-1)  # (kc, 48, h2)
            row_feat = torch.cat([row_avg, row_max], dim=1).transpose(1, 2)  # (kc, h2, 96)
            pres_chunks.append(self.row_pres_head(row_feat)[..., 0])  # (kc, h2)

        return {
            "mask_logit": torch.cat(mask_chunks, dim=0),
            "row_x_logit": torch.cat(rowx_chunks, dim=0),
            "row_present_logit": torch.cat(pres_chunks, dim=0),
        }


def build_4ch_window_input(rgb_win: np.ndarray) -> np.ndarray:
    """Build pure raw 4-ch `[R, G, B, rel_x]` float32 input in `[0, 1]` (zero `v2` dependency!)."""
    h, w = rgb_win.shape[:2]
    x4 = np.empty((4, h, w), dtype=np.float32)
    x4[:3] = rgb_win.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
    x4[3] = np.linspace(0.0, 1.0, max(2, w), dtype=np.float32)[:w][None, :]
    return x4


def apply_synthetic_1bit_palette_aug(rgb: np.ndarray, rng: np.random.Generator, p_aug: float = 0.35) -> np.ndarray:
    """Authentic 35% synthetic 1-bit / palette / grayscale / scan degradation augmentation."""
    if rng.random() >= float(p_aug):
        return rgb
    r = rng.random()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if r < 0.50:
        # 1-bit bilevel threshold (adaptive or Otsu-like)
        if rng.random() < 0.5:
            thr = int(rng.integers(145, 225))
            bw = np.where(gray < thr, 0, 255).astype(np.uint8)
        else:
            blk = int(rng.choice([15, 25, 35]))
            c_v = int(rng.integers(6, 18))
            bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk, c_v)
        return np.stack([bw, bw, bw], axis=-1)
    elif r < 0.80:
        # Palette / quantized low-color scan (4..8 levels + mild tint)
        levels = int(rng.choice([3, 4, 6]))
        q = np.rint(rgb.astype(np.float32) / 255.0 * (levels - 1)) / float(levels - 1) * 255.0
        out = np.clip(q, 0, 255).astype(np.uint8)
        if rng.random() < 0.4:
            # Sepia / faded paper tint
            tint = np.array([rng.uniform(0.92, 1.0), rng.uniform(0.90, 0.99), rng.uniform(0.84, 0.96)], dtype=np.float32)
            out = np.clip(out.astype(np.float32) * tint[None, None, :], 0, 255).astype(np.uint8)
        return out
    else:
        # Pure grayscale + contrast shift
        alpha = float(rng.uniform(0.75, 1.30))
        beta = float(rng.uniform(-18.0, 18.0))
        g2 = np.clip(gray.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return np.stack([g2, g2, g2], axis=-1)


def build_seed2curve_window_targets(
    parsed_curves: Sequence[Sequence[np.ndarray]],
    zone: Any,
    win: ScoringWindow,
    width: int,
    *,
    stride: int = S2C_STRIDE,
    min_len: float = MIN_LEN,
) -> dict[str, Any]:
    """Extract per-curve stride=2 binary masks, 1D non-wrap row targets, and seed point pools for 1 window."""
    h, w = int(win.height), int(width)
    h2 = max(1, int(math.ceil(h / stride)))
    w2 = max(1, int(math.ceil(w / stride)))

    z_bool = zone_mask(zone, win, w, stride=stride)
    zone_local = local_zone_rects(zone, win, w)

    curves_info: list[dict[str, Any]] = []
    union_all = np.zeros((h2, w2), dtype=np.uint8)

    if zone_local.size > 0:
        for curve_parts in parsed_curves:
            local = []
            for p in curve_parts:
                a = np.asarray(p, dtype=np.float64)
                if a.ndim == 2 and a.shape[0] >= 2:
                    local.append(a - np.array([0.0, float(win.y_ctx0)]))
            if not local:
                continue
            local_win = _clip_poly_y_band(local, -8.0, float(h) + 8.0)
            if not local_win:
                continue
            if not _has_scored_run_in_zone(local_win, zone_local, min_len=min_len):
                continue

            mask_2d = np.zeros((h2, w2), dtype=np.uint8)
            row_xs: dict[int, list[float]] = {}
            seed_pool: list[np.ndarray] = []

            for p in local_win:
                ps = np.round(p / float(stride)).astype(np.int32)
                if len(ps) >= 2:
                    cv2.polylines(mask_2d, [ps], False, 1, thickness=2, lineType=cv2.LINE_8)
                # Collect in-zone points for seed sampling & 1D row targets
                # Densify segments at step=2px along y
                for i in range(len(p) - 1):
                    x0, y0 = float(p[i, 0]), float(p[i, 1])
                    x1, y1 = float(p[i + 1, 0]), float(p[i + 1, 1])
                    seg_len = math.hypot(x1 - x0, y1 - y0)
                    n_s = max(1, int(math.ceil(seg_len / 2.0)))
                    ts = np.linspace(0.0, 1.0, n_s + 1)
                    xs = x0 + ts * (x1 - x0)
                    ys = y0 + ts * (y1 - y0)
                    for xx, yy in zip(xs.tolist(), ys.tolist()):
                        if 0.0 <= xx < float(w) and 0.0 <= yy < float(h):
                            ry = int(min(h2 - 1, max(0, round(yy / float(stride)))))
                            rx = float(min(w2 - 1, max(0.0, xx / float(stride))))
                            row_xs.setdefault(ry, []).append(rx)
                # Keep interior points inside scoring band as clean seed candidates
                in_band = (p[:, 1] >= 16.0) & (p[:, 1] <= float(h) - 16.0) & (p[:, 0] >= 4.0) & (p[:, 0] <= float(w) - 4.0)
                if in_band.any():
                    seed_pool.append(p[in_band].astype(np.float32))

            mask_2d &= z_bool.astype(np.uint8)
            if mask_2d.sum() < 12:
                continue

            row_present = np.zeros(h2, dtype=np.float32)
            row_x_gt = np.full(h2, -100, dtype=np.int64)  # -100 = ignore_index for CE (missing or wrap row!)
            for ry, xlist in row_xs.items():
                if not z_bool[ry].any():
                    continue
                row_present[ry] = 1.0
                # Non-wrap row: horizontal span on this stride-2 row <= 10 cells (20 px)
                if (max(xlist) - min(xlist)) <= 10.0:
                    row_x_gt[ry] = int(np.clip(round(float(np.median(xlist))), 0, w2 - 1))

            if seed_pool:
                sp = np.vstack(seed_pool)
            else:
                ys_m, xs_m = np.nonzero(mask_2d)
                sp = np.column_stack([xs_m * float(stride), ys_m * float(stride)]).astype(np.float32)

            union_all |= mask_2d
            curves_info.append(
                {
                    "mask_2d": mask_2d,
                    "row_present": row_present,
                    "row_x_gt": row_x_gt,
                    "seed_pool": sp,
                }
            )

    return {
        "h": h,
        "w": w,
        "h2": h2,
        "w2": w2,
        "zone_mask": z_bool.astype(np.uint8),
        "union_all": union_all,
        "curves": curves_info,
    }


def seed2curve_loss(
    out: dict[str, torch.Tensor],
    mask_gt: torch.Tensor,         # (K, h2, w2) float
    other_gt: torch.Tensor,        # (K, h2, w2) float (pixels of OTHER GT curves!)
    zone_mask_t: torch.Tensor,     # (h2, w2) float
    row_present_gt: torch.Tensor,  # (K, h2) float
    row_x_gt: torch.Tensor,        # (K, h2) long (-100 ignored)
    *,
    w_other: float = 5.0,
    w_pos: float = 3.0,
    w_dice: float = 2.0,
    w_row_ce: float = 0.6,
    w_row_pres: float = 0.4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Dual 2D+1D loss: 5x-other-curve weighted BCE + full-grid fp32 Dice + 1D row-wise CE + row_present BCE."""
    K, h2, w2 = mask_gt.shape
    ml = out["mask_logit"][:K, :h2, :w2].float()
    rxl = out["row_x_logit"][:K, :h2, :w2].float()
    rpl = out["row_present_logit"][:K, :h2].float()

    z = zone_mask_t[:h2, :w2].float().unsqueeze(0)  # (1, h2, w2)
    z_sum = (z.sum() * float(K)).clamp_min(1.0)

    # 1) 2D BCE with 5x weight on pixels belonging to OTHER GT curves in the window!
    pix_w = 1.0 + (float(w_other) - 1.0) * other_gt * (1.0 - mask_gt) + (float(w_pos) - 1.0) * mask_gt
    bce_in = (F.binary_cross_entropy_with_logits(ml, mask_gt, reduction="none") * pix_w * z).sum() / z_sum
    out_z = 1.0 - z
    bce_out = (
        (F.binary_cross_entropy_with_logits(ml, torch.zeros_like(mask_gt), reduction="none") * out_z).sum()
        / (out_z.sum() * float(K)).clamp_min(1.0)
    ) if out_z.sum() > 0 else (ml.sum() * 0.0)

    # 2) Full-grid fp32 Dice per curve
    prob = torch.sigmoid(ml) * z
    inter = (prob * mask_gt).sum(dim=(1, 2))
    denom = prob.sum(dim=(1, 2)) + mask_gt.sum(dim=(1, 2)) + 1.0
    dice_per = 1.0 - (2.0 * inter + 1.0) / denom
    loss_dice = dice_per.mean()

    # 3) 1D row-wise Cross-Entropy on non-wrap rows (`row_x_gt != -100`)
    valid_rows = row_x_gt >= 0
    if valid_rows.any():
        loss_row_ce = F.cross_entropy(rxl[valid_rows], row_x_gt[valid_rows], reduction="mean")
    else:
        loss_row_ce = rxl.sum() * 0.0

    # 4) 1D row existence BCE
    loss_row_pres = F.binary_cross_entropy_with_logits(rpl, row_present_gt, reduction="mean")

    total = bce_in + 0.25 * bce_out + float(w_dice) * loss_dice + float(w_row_ce) * loss_row_ce + float(w_row_pres) * loss_row_pres
    with torch.no_grad():
        pred_bin = (prob >= 0.45).float()
        f1_2d = float(((2.0 * (pred_bin * mask_gt).sum(dim=(1, 2)) + 1e-6) / (pred_bin.sum(dim=(1, 2)) + mask_gt.sum(dim=(1, 2)) + 1e-6)).mean().item())
    return total, {
        "loss": float(total.detach().item()),
        "bce": float(bce_in.detach().item()),
        "dice": float(loss_dice.detach().item()),
        "row_ce": float(loss_row_ce.detach().item()),
        "row_pres": float(loss_row_pres.detach().item()),
        "f1_2d": f1_2d,
    }


def decode_seed2curve_dual(
    mask_prob: np.ndarray,       # (h2, w2) float32
    row_x_logit: np.ndarray,     # (h2, w2) float32
    row_pres_prob: np.ndarray,   # (h2,) float32
    *,
    stride: int = S2C_STRIDE,
    mask_thr: float = 0.45,
    pres_thr: float = 0.45,
    v2_c10_full: np.ndarray | None = None,
    min_len: float = MIN_LEN,
) -> list[Any] | None:
    """Decode one `(2D mask + 1D row-wise softmax)` prediction into a single full-resolution curve.

    Uses 2D mask (which naturally preserves horizontal wrap-around jumps!) enhanced with 1D row-wise
    confidence peak on rows where 2D mask is thin/broken, then single-instance row tracing.
    """
    h2, w2 = mask_prob.shape
    # Fuse 2D mask with 1D peak reinforcement on high-confidence present rows
    fused = mask_prob.copy()
    if row_x_logit is not None and row_pres_prob is not None:
        # Softmax peak per row (numerically stable)
        r_max = row_x_logit.max(axis=1, keepdims=True)
        ex = np.exp(np.clip(row_x_logit - r_max, -20.0, 0.0))
        rx_prob = ex / np.maximum(1e-6, ex.sum(axis=1, keepdims=True))
        top_x = np.argmax(rx_prob, axis=1)
        top_p = rx_prob[np.arange(h2), top_x]
        # Reinforce rows where 1D head is very confident & row_present >= pres_thr
        strong_1d = (row_pres_prob >= float(pres_thr)) & (top_p >= 0.25)
        ys_s = np.nonzero(strong_1d)[0]
        if len(ys_s) > 0:
            xs_s = top_x[ys_s]
            # Boost 1px centerline from 1D head where 2D mask is weak
            boost = np.minimum(0.85, 0.35 + 0.65 * row_pres_prob[ys_s])
            fused[ys_s, xs_s] = np.maximum(fused[ys_s, xs_s], boost)

    parts_s = trace_mask_polylines((fused >= float(mask_thr)).astype(np.uint8), single_instance=True)
    if not parts_s:
        return None
    parts_full = [p.astype(np.float64) * float(stride) for p in parts_s]
    if v2_c10_full is not None:
        parts_full = snap_parts_to_ridge(parts_full, v2_c10_full, tau=2.5, min_prob=0.18)
    return parts_to_curve(parts_full, min_len=min_len)


def decode_seed2curve_1d_guided(
    mask_logit: np.ndarray,      # (h2, w2) float32
    row_x_logit: np.ndarray,     # (h2, w2) float32
    row_pres_prob: np.ndarray,   # (h2,) float32
    *,
    stride: int = S2C_STRIDE,
    pres_thr: float = 0.45,
    mask_thr: float = 0.50,
    max_y_gap_cells: int = 4,
    v2_c10_full: np.ndarray | None = None,
    min_len: float = MIN_LEN,
) -> list[Any] | None:
    """Decode directly to 1D `x(y)` with `row_present` gaps (TEST 0 verified 0.9991 ceiling on stride=2!)."""
    h2, w2 = row_x_logit.shape
    mask_prob = 1.0 / (1.0 + np.exp(-np.clip(mask_logit, -20.0, 20.0)))
    present = (row_pres_prob >= float(pres_thr)) | (mask_prob.max(axis=1) >= float(mask_thr))
    ys = np.nonzero(present)[0]
    if len(ys) < 4:
        return None

    comb = row_x_logit + 0.65 * mask_logit
    # Sub-pixel local expectation in +-2 cells around per-row argmax
    xs_sub = np.empty(len(ys), dtype=np.float64)
    for i, y in enumerate(ys.tolist()):
        row = comb[y]
        xm = int(np.argmax(row))
        x0 = max(0, xm - 2)
        x1 = min(w2, xm + 3)
        sub = row[x0:x1]
        ex = np.exp(np.clip(sub - float(sub.max()), -20.0, 0.0))
        w_s = ex / max(1e-6, float(ex.sum()))
        xs_sub[i] = float(np.dot(w_s, np.arange(x0, x1, dtype=np.float64)))

    # Split into contiguous parts whenever vertical gap > max_y_gap_cells
    gaps = np.where(np.diff(ys) > int(max_y_gap_cells))[0] + 1
    parts_full: list[np.ndarray] = []
    for y_run, x_run in zip(np.split(ys, gaps), np.split(xs_sub, gaps)):
        if len(y_run) < 3:
            continue
        pts = np.column_stack([x_run * float(stride), y_run.astype(np.float64) * float(stride)])
        parts_full.append(pts)
    if not parts_full:
        return None
    if v2_c10_full is not None:
        parts_full = snap_parts_to_ridge(parts_full, v2_c10_full, tau=2.5, min_prob=0.18)
    return parts_to_curve(parts_full, min_len=min_len)


def build_4ch_strip_input(rgb_strip: np.ndarray, x0: int, full_w: int) -> np.ndarray:
    """Build 4-ch `[R, G, B, global_rel_x]` for vertical strip `[x0, x0+ws]` of a wide log."""
    h, ws = rgb_strip.shape[:2]
    x4 = np.empty((4, h, ws), dtype=np.float32)
    x4[:3] = rgb_strip.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
    gx = (np.arange(x0, x0 + ws, dtype=np.float32)) / float(max(1, full_w - 1))
    x4[3] = gx[None, :]
    return x4


def plan_vertical_strips(full_w: int, strip_w: int = 1024, overlap: int = 64, split_above: int = 1152) -> list[tuple[int, int]]:
    """Split wide logs (`W > split_above`) into `W=1024, ov=64` vertical strips (TEST 0 Oracle = 0.9999 on W=1700!)."""
    if full_w <= split_above:
        return [(0, int(full_w))]
    step = max(1, int(strip_w) - int(overlap))
    strips: list[tuple[int, int]] = []
    x = 0
    while True:
        x1 = min(int(full_w), x + int(strip_w))
        x0 = max(0, x1 - int(strip_w))
        strips.append((x0, x1))
        if x1 >= int(full_w):
            break
        x += step
    return strips
