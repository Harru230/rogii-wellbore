"""Priority 2 — Dense Axial-BiGRU + DeepFlux + 16-D Neighbor-Weighted Embedding Segmenter.

Clean-room dense per-pixel instance curve architecture designed as:
  1. Fast-converging, rock-solid non-Transformer contender in our 1h Bake-Off, and
  2. Maximally diverse ensemble partner to Priority 1 (Prompted Click-to-Trace).

Key components:
  * Input: exact same 8-ch metric window `[R, G, B, rel_x, v2_c10, v2_valley, v2_mult2, v2_in_zone]`
    as Priority 1 (shares 100% of the upgraded Step-0 `v2` window cache on `E:`).
  * Encoder: `convnext_base.fb_in1k` [MIT] + full-res 8-ch `aux_stem` (`s1 -> s2 -> s4`) +
    two-scale `AxialBiGRU2D` (`Vertical BiGRU + Horizontal BiGRU` at `strides 16, 32`) +
    top-down FPN all the way up to `stride=2` (`2x` finer than `stride=4`).
  * 4 Dense Heads at `stride=2`:
      - `fg_logit` (1ch): sharp centerline inside `zone` (hard-neg ink weighted BCE + squared Dice)
      - `flux_xy`  (2ch): DeepFlux unit offset vector pointing to nearest GT centerline
      - `emb_16`  (16ch): L2-normalized discriminative embedding trained with Neighbor-Weighted
                          Pull/Push (`1 + 4*exp(-dist/20)`) + Local Crossing Push (margin `1.45` on S^15)
      - `mult2_logit` (1ch): `>=2`-curve overlap probability
  * Decoder (`decode_flux_emb_window`):
      - DeepFlux centerline voting -> sharpens & separates parallel close curves
      - `split_runs_by_embedding` (reused from `src/v3b_embedding.py`) -> splits chimera runs
      - `ABSORB=0` unmerged chain extraction -> 16-D embedding + tangent + wrap-around Hungarian linking
      - `snap_parts_to_ridge` -> full-res polylines scored directly by `src/curve_pq.score_well`.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.click_to_trace import pad_to_multiple
from src.v3b_embedding import split_runs_by_embedding
from src.window_query_segmenter import (
    MIN_LEN,
    ScoringWindow,
    _clip_poly_y_band,
    _has_scored_run_in_zone,
    local_zone_rects,
    parts_to_curve,
    snap_parts_to_ridge,
    zone_mask,
)

EMB_DIM_P2 = 16
STRIDE_P2 = 2


def build_dense_flux_emb_targets(
    parsed_curves: Sequence[Sequence[np.ndarray]],
    zone: Any,
    win: ScoringWindow,
    width: int,
    rgb_win: np.ndarray,
    *,
    stride: int = STRIDE_P2,
    min_len: float = MIN_LEN,
) -> dict[str, Any]:
    """Build exact `stride=2` GT targets for FG, DeepFlux offset, 16-D instance IDs & neighbor dists."""
    h, w = int(win.height), int(width)
    h2 = max(1, int(math.ceil(h / stride)))
    w2 = max(1, int(math.ceil(w / stride)))

    z_bool = zone_mask(zone, win, w, stride=stride)
    z_u8 = z_bool.astype(np.uint8)
    zone_local = local_zone_rects(zone, win, w)

    union_1px = np.zeros((h2, w2), dtype=np.uint8)
    inst_id = np.zeros((h2, w2), dtype=np.uint16)
    multi_clash = np.zeros((h2, w2), dtype=np.uint8)
    curve_cnt = np.zeros((h2, w2), dtype=np.uint16)
    t_narrow = np.zeros((h2, w2), dtype=np.uint8)
    t_wide = np.zeros((h2, w2), dtype=np.uint8)

    curve_pts_s2: list[np.ndarray] = []
    cid_next = 1

    if zone_local.size > 0:
        for curve_parts in parsed_curves:
            local = []
            for p in curve_parts:
                a = np.asarray(p, dtype=np.float64)
                if a.ndim == 2 and a.shape[0] >= 2:
                    local.append(a - np.array([0.0, float(win.y_ctx0)]))
            if not local:
                continue
            local_win = _clip_poly_y_band(local, -12.0, float(h) + 12.0)
            if not local_win:
                continue
            if not _has_scored_run_in_zone(local_win, zone_local, min_len=min_len):
                continue

            t_narrow.fill(0)
            t_wide.fill(0)
            pts_acc = []
            for p in local_win:
                ps = np.round(p / float(stride)).astype(np.int32)
                if len(ps) < 2:
                    continue
                cv2.polylines(union_1px, [ps], False, 1, thickness=1, lineType=cv2.LINE_8)
                cv2.polylines(t_narrow, [ps], False, 1, thickness=3, lineType=cv2.LINE_8)
                cv2.polylines(t_wide, [ps], False, 1, thickness=5, lineType=cv2.LINE_8)
                pts_acc.append(ps[:: max(1, len(ps) // 64)].astype(np.float32))

            m_n = t_narrow > 0
            if not (m_n & z_bool).any():
                continue
            clash = m_n & (inst_id > 0) & (inst_id != cid_next)
            multi_clash[clash] = 1
            inst_id[m_n & (inst_id == 0)] = cid_next
            curve_cnt += t_wide
            curve_pts_s2.append(np.vstack(pts_acc) if pts_acc else np.zeros((0, 2), dtype=np.float32))
            cid_next += 1

    inst_id[multi_clash > 0] = 0
    inst_id[~z_bool] = 0

    n_curves = cid_next - 1
    # Exact pairwise minimum spatial distance (in stride=2 cells) for Neighbor-Weighted Push
    pair_dist = np.full((n_curves, n_curves), 1e4, dtype=np.float32)
    if n_curves >= 2:
        from scipy.spatial import cKDTree

        trees = [cKDTree(pts) if len(pts) > 0 else None for pts in curve_pts_s2]
        for i in range(n_curves):
            pair_dist[i, i] = 0.0
            if trees[i] is None:
                continue
            for j in range(i + 1, n_curves):
                if len(curve_pts_s2[j]) == 0:
                    continue
                d_ij = float(trees[i].query(curve_pts_s2[j], k=1)[0].min())
                pair_dist[i, j] = d_ij
                pair_dist[j, i] = d_ij

    # FG Gaussian + Exact DeepFlux offset vectors via distanceTransformWithLabels
    flux_gt = np.zeros((2, h2, w2), dtype=np.float32)
    flux_mask = np.zeros((h2, w2), dtype=np.uint8)
    if union_1px.any():
        dc, lbls = cv2.distanceTransformWithLabels(
            1 - union_1px, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        fg_gt = (np.exp(-0.5 * (dc / 0.85) ** 2) * (dc <= 3.0)).astype(np.float32) * z_u8.astype(np.float32)

        # Map 1-based pixel labels back to nearest centerline (y, x)
        cy_src, cx_src = np.nonzero(union_1px)
        lut_y = np.zeros(len(cy_src) + 1, dtype=np.float32)
        lut_x = np.zeros(len(cx_src) + 1, dtype=np.float32)
        # OpenCV assigns labels 1..N in raster order matching np.nonzero(union_1px)
        lut_y[1:] = cy_src.astype(np.float32)
        lut_x[1:] = cx_src.astype(np.float32)

        # Supervise (0, 0) on the centerline so predicted flux keeps centerline mass pinned,
        # and unit inward vector for flank pixels (0.5 <= dc <= 4.5).
        flux_mask[(dc < 0.5) & z_bool] = 1
        fm = (dc >= 0.5) & (dc <= 4.5) & z_bool
        if fm.any():
            fy_idx, fx_idx = np.nonzero(fm)
            near_l = np.clip(lbls[fy_idx, fx_idx], 0, len(cy_src))
            dx = lut_x[near_l] - fx_idx.astype(np.float32)
            dy = lut_y[near_l] - fy_idx.astype(np.float32)
            nrm = np.hypot(dx, dy)
            ok = nrm > 1e-4
            if ok.any():
                flux_gt[0, fy_idx[ok], fx_idx[ok]] = dx[ok] / nrm[ok]
                flux_gt[1, fy_idx[ok], fx_idx[ok]] = dy[ok] / nrm[ok]
                flux_mask[fy_idx[ok], fx_idx[ok]] = 1
    else:
        dc = np.full((h2, w2), 1e4, dtype=np.float32)
        fg_gt = np.zeros((h2, w2), dtype=np.float32)

    ov_seed = ((curve_cnt >= 2) | (multi_clash > 0)).astype(np.uint8)
    if ov_seed.any():
        dm = cv2.distanceTransform(1 - ov_seed, cv2.DIST_L2, 5)
        mult2_gt = (np.exp(-0.5 * (dm / 1.5) ** 2) * (dm <= 4.5)).astype(np.float32) * z_u8.astype(np.float32)
        k13 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        overlap_mask = (cv2.dilate(ov_seed, k13) > 0).astype(np.uint8) & z_u8
    else:
        mult2_gt = np.zeros((h2, w2), dtype=np.float32)
        overlap_mask = np.zeros((h2, w2), dtype=np.uint8)

    # Hard-negative dark/colored ink mask inside zone away (>3.5 cells = 7px) from GT
    rgb_s2 = cv2.resize(rgb_win, (w2, h2), interpolation=cv2.INTER_AREA)
    min_rgb = rgb_s2.min(axis=2)
    sat_rgb = rgb_s2.max(axis=2) - min_rgb
    hard_neg_ink = (((min_rgb < 215) | (sat_rgb > 25)) & z_bool & (dc > 3.5)).astype(np.uint8)

    return {
        "fg_gt": fg_gt.astype(np.float16),
        "flux_gt": flux_gt.astype(np.float16),
        "flux_mask": flux_mask,
        "inst_id": inst_id,
        "mult2_gt": mult2_gt.astype(np.float16),
        "overlap_mask": overlap_mask,
        "zone_mask": z_u8,
        "hard_neg_ink": hard_neg_ink,
        "pair_dist": pair_dist,
        "n_curves": int(n_curves),
    }


def build_dense_flux_emb_net(
    backbone: str = "convnext_base.fb_in1k",
    pretrained: bool = True,
    emb_dim: int = EMB_DIM_P2,
    grad_checkpointing: bool = False,
):
    """Build `DenseFluxEmbNet` (`convnext_base.fb_in1k` [MIT] + Axial BiGRU FPN `stride=2`)."""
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
            return self.act(self.n2(self.c2(self.c1(x))) + self.skip(x))

    class AxialBiGRU2D(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.v_gru = nn.GRU(dim, dim // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.v_norm = _gn(dim)
            self.h_gru = nn.GRU(dim, dim // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.h_norm = _gn(dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            b, c, h, w = x.shape
            with torch.amp.autocast("cuda", enabled=False):
                xf = x.float()
                v_in = xf.permute(0, 3, 2, 1).contiguous().view(b * w, h, c)
                v_out, _ = self.v_gru(v_in)
                xf = self.v_norm(xf + v_out.view(b, w, h, c).permute(0, 3, 2, 1).contiguous())
                h_in = xf.permute(0, 2, 3, 1).contiguous().view(b * h, w, c)
                h_out, _ = self.h_gru(h_in)
                xf = self.h_norm(xf + h_out.view(b, h, w, c).permute(0, 3, 1, 2).contiguous())
            return xf.to(orig_dtype)

    class DenseFluxEmbNet(nn.Module):
        def __init__(self):
            super().__init__()
            enc_kw: dict[str, Any] = dict(pretrained=pretrained, features_only=True, in_chans=3)
            if "swin" in str(backbone).lower():
                enc_kw["dynamic_img_size"] = True
            self.encoder = timm.create_model(backbone, **enc_kw)
            if grad_checkpointing and hasattr(self.encoder, "set_grad_checkpointing"):
                self.encoder.set_grad_checkpointing(True)
            enc_ch = self.encoder.feature_info.channels()[-4:]
            self._enc_ch = tuple(int(c) for c in enc_ch)
            self._nhwc_enc = bool(getattr(self.encoder, "output_fmt", "NCHW") == "NHWC" or "swin" in str(backbone).lower())

            # Full-res 8-ch stem emitting stride=2 AND stride=4 fine curve features
            self.aux_s1 = ConvGNAct(8, 32, 3, 1)
            self.aux_s2 = ConvGNAct(32, 64, 3, 2)
            self.aux_s4 = ConvGNAct(64, 128, 3, 2)

            self.lat32 = nn.Conv2d(enc_ch[3], 256, 1, bias=False)
            self.axial32 = AxialBiGRU2D(256)

            self.lat16 = nn.Conv2d(enc_ch[2], 256, 1, bias=False)
            self.fpn16 = ResGNBlock(256 + 256, 256)
            self.axial16 = AxialBiGRU2D(256)

            self.lat8 = nn.Conv2d(enc_ch[1], 128, 1, bias=False)
            self.fpn8 = ResGNBlock(256 + 128, 128)

            self.lat4 = nn.Conv2d(enc_ch[0], 128, 1, bias=False)
            self.fpn4 = ResGNBlock(128 + 128 + 128, 96)

            self.fpn2 = ResGNBlock(96 + 64 + 4, 64)  # + aux_s2(64) + v2_s2(4)

            self.fg_head = nn.Sequential(ConvGNAct(64, 32, 3, 1), nn.Conv2d(32, 1, 1))
            self.flux_head = nn.Sequential(ConvGNAct(64, 32, 3, 1), nn.Conv2d(32, 2, 1))
            self.emb_head = nn.Sequential(ConvGNAct(64, 64, 3, 1), nn.Conv2d(64, int(emb_dim), 1))
            self.mult2_head = nn.Sequential(ConvGNAct(64, 32, 3, 1), nn.Conv2d(32, 1, 1))

        def forward(self, x8: torch.Tensor) -> dict[str, torch.Tensor]:
            rgb = x8[:, :3]
            mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            feats = list(self.encoder((rgb - mean) / std)[-4:])
            if self._nhwc_enc:
                feats = [
                    (f.permute(0, 3, 1, 2).contiguous() if (f.ndim == 4 and f.shape[-1] == ch and f.shape[1] != ch) else f)
                    for f, ch in zip(feats, self._enc_ch)
                ]
            c4, c8, c16, c32 = feats

            s1 = self.aux_s1(x8)
            s2 = self.aux_s2(s1)
            s4 = self.aux_s4(s2)
            if s4.shape[-2:] != c4.shape[-2:]:
                s4 = F.interpolate(s4, size=c4.shape[-2:], mode="bilinear", align_corners=False)

            p32 = self.axial32(self.lat32(c32))
            p16 = self.axial16(
                self.fpn16(
                    torch.cat([F.interpolate(p32, size=c16.shape[-2:], mode="bilinear", align_corners=False), self.lat16(c16)], dim=1)
                )
            )
            p8 = self.fpn8(
                torch.cat([F.interpolate(p16, size=c8.shape[-2:], mode="bilinear", align_corners=False), self.lat8(c8)], dim=1)
            )
            p4 = self.fpn4(
                torch.cat([F.interpolate(p8, size=c4.shape[-2:], mode="bilinear", align_corners=False), self.lat4(c4), s4], dim=1)
            )
            v2_s2 = F.avg_pool2d(x8[:, 4:8], kernel_size=2, stride=2)
            if v2_s2.shape[-2:] != s2.shape[-2:]:
                v2_s2 = F.interpolate(v2_s2, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            p2 = self.fpn2(
                torch.cat([F.interpolate(p4, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2, v2_s2], dim=1)
            )

            fg_logit = self.fg_head(p2)
            flux_raw = self.flux_head(p2)
            flux_xy = torch.tanh(flux_raw.float())
            emb_16 = F.normalize(self.emb_head(p2).float(), dim=1, eps=1e-6)
            mult2_logit = self.mult2_head(p2)
            return {
                "fg_logit": fg_logit,
                "flux_xy": flux_xy,
                "emb_16": emb_16,
                "mult2_logit": mult2_logit,
            }

    return DenseFluxEmbNet()


def dense_flux_emb_loss(
    out: dict[str, Any],
    targets: dict[str, Any],
    *,
    delta_v: float = 0.25,
    margin_push: float = 1.45,
    neighbor_scale: float = 20.0,
    neighbor_boost: float = 4.0,
    w_fg: float = 1.5,
    w_flux: float = 1.5,
    w_emb: float = 2.0,
    w_mult2: float = 0.5,
    w_hn: float = 3.0,
) -> tuple[Any, dict[str, float]]:
    """Multi-task fp32 loss: Hard-Neg FG + DeepFlux + Neighbor-Weighted 16-D Push/Pull + Mult2."""
    import torch
    import torch.nn.functional as F

    fg_gt = targets["fg_gt"].float()
    th, tw = fg_gt.shape[-2], fg_gt.shape[-1]

    fg_logit = out["fg_logit"][0, 0, :th, :tw].float()
    flux_pred = out["flux_xy"][0, :, :th, :tw].float()
    emb = out["emb_16"][0, :, :th, :tw].float()  # (16, th, tw)
    m2_logit = out["mult2_logit"][0, 0, :th, :tw].float()

    z = targets["zone_mask"][:th, :tw].float()
    hn = targets["hard_neg_ink"][:th, :tw].float()
    ov = targets["overlap_mask"][:th, :tw].float()
    fm = targets["flux_mask"][:th, :tw].float()
    flux_gt = targets["flux_gt"][:, :th, :tw].float()
    m2_gt = targets["mult2_gt"][:th, :tw].float()
    inst_id = targets["inst_id"][:th, :tw].long()
    pair_dist = targets["pair_dist"].float()

    # 1. FG loss inside zone + mild outside-zone zero suppression
    z_sum = z.sum().clamp_min(1.0)
    fg_w = 1.0 + 4.0 * fg_gt + float(w_hn) * hn
    fg_bce_in = (F.binary_cross_entropy_with_logits(fg_logit, fg_gt, reduction="none") * fg_w * z).sum() / z_sum
    out_z = (1.0 - z)
    fg_bce_out = (
        (F.binary_cross_entropy_with_logits(fg_logit, torch.zeros_like(fg_gt), reduction="none") * out_z).sum()
        / out_z.sum().clamp_min(1.0)
    ) if out_z.sum() > 0 else (fg_logit.sum() * 0.0)
    fg_prob = torch.sigmoid(fg_logit) * z
    fg_dice = 1.0 - (2.0 * (fg_prob * fg_gt).sum() + 1.0) / (fg_prob.square().sum() + fg_gt.square().sum() + 1.0)
    loss_fg = fg_bce_in + 0.25 * fg_bce_out + fg_dice

    # 2. DeepFlux vector loss (2x weighted near crossings/parallel bands; cosine only off-centerline)
    fm_w = fm * (1.0 + ov)
    fm_sum = fm_w.sum().clamp_min(1.0)
    l1_flux = (F.smooth_l1_loss(flux_pred, flux_gt, reduction="none").sum(dim=0) * fm_w).sum() / fm_sum
    off_w = fm_w * (flux_gt.square().sum(dim=0) > 0.25).float()
    off_sum = off_w.sum().clamp_min(1.0)
    flux_pred_unit = F.normalize(flux_pred, dim=0, eps=1e-6)
    cos_flux = ((1.0 - (flux_pred_unit * flux_gt).sum(dim=0)) * off_w).sum() / off_sum
    loss_flux = l1_flux + 0.5 * cos_flux

    # 3. Neighbor-Weighted 16-D Discriminative Pull/Push + Local Crossing Push (on unit S^15)
    zero = emb.sum() * 0.0
    e_hw = emb.permute(1, 2, 0)  # (th, tw, 16)
    z_bool = z > 0.5
    ov_bool = ov > 0.5
    uniq = torch.unique(inst_id[z_bool])
    uniq = uniq[uniq > 0]

    pulls, mus, cids_kept = [], [], []
    ov_mus = []
    for cid in uniq.tolist():
        m_c = (inst_id == cid) & z_bool
        n_px = int(m_c.sum().item())
        if n_px < 6:
            continue
        e_c = e_hw[m_c]
        mu_c = F.normalize(e_c.mean(dim=0), dim=0, eps=1e-6)
        dists = torch.linalg.norm(e_c - mu_c.unsqueeze(0), dim=1)
        pulls.append(F.relu(dists - float(delta_v)).square().mean())
        mus.append(mu_c)
        cids_kept.append(int(cid) - 1)  # 0-based index into pair_dist

        m_ov = m_c & ov_bool
        if int(m_ov.sum().item()) >= 4:
            ov_mus.append(F.normalize(e_hw[m_ov].mean(dim=0), dim=0, eps=1e-6))

    l_pull = torch.stack(pulls).mean() if pulls else zero
    l_push = zero
    if len(mus) >= 2:
        mu_mat = torch.stack(mus, dim=0)  # (K, 16)
        diff = mu_mat.unsqueeze(1) - mu_mat.unsqueeze(0)
        pdist = torch.linalg.norm(diff + 1e-12, dim=-1)
        push_mat = F.relu(float(margin_push) - pdist).square()
        idx_t = torch.tensor(cids_kept, device=emb.device, dtype=torch.long)
        if pair_dist.shape[0] > int(idx_t.max().item()):
            sub_d = pair_dist[idx_t][:, idx_t]
            pw = 1.0 + float(neighbor_boost) * torch.exp(-sub_d / float(neighbor_scale))
        else:
            pw = torch.ones_like(push_mat)
        triu = torch.triu(torch.ones_like(push_mat, dtype=torch.bool), diagonal=1)
        w_t = pw[triu]
        l_push = (push_mat[triu] * w_t).sum() / w_t.sum().clamp_min(1.0)

    l_lpush = zero
    if len(ov_mus) >= 2:
        ov_mat = torch.stack(ov_mus, dim=0)
        pdist_ov = torch.linalg.norm((ov_mat.unsqueeze(1) - ov_mat.unsqueeze(0)) + 1e-12, dim=-1)
        triu_ov = torch.triu(torch.ones_like(pdist_ov, dtype=torch.bool), diagonal=1)
        l_lpush = F.relu(float(margin_push) - pdist_ov[triu_ov]).square().mean()

    loss_emb = l_pull + l_push + 0.75 * l_lpush

    # 4. Mult2 loss
    loss_m2 = (
        F.binary_cross_entropy_with_logits(m2_logit, m2_gt, reduction="none") * (1.0 + 8.0 * m2_gt) * z
    ).sum() / z_sum

    total = (
        float(w_fg) * loss_fg
        + float(w_flux) * loss_flux
        + float(w_emb) * loss_emb
        + float(w_mult2) * loss_m2
    )
    return total, {
        "loss": float(total.detach().item()),
        "fg": float(loss_fg.detach().item()),
        "flux": float(loss_flux.detach().item()),
        "pull": float(l_pull.detach().item()),
        "push": float(l_push.detach().item()),
        "lpush": float(l_lpush.detach().item()),
        "m2": float(loss_m2.detach().item()),
    }


# --- Clean-Room DeepFlux + 16-D Bridge-Aware Decoder (`ABSORB=0`) -----------

def _flux_vote_centerline(fg_prob: np.ndarray, flux_xy: np.ndarray, step: float = 1.2) -> np.ndarray:
    """Sharpen & separate parallel curves by voting foreground mass along DeepFlux offsets."""
    h, w = fg_prob.shape
    mask = fg_prob >= 0.22
    if not mask.any():
        return fg_prob
    ys, xs = np.nonzero(mask)
    vals = fg_prob[ys, xs]
    nx = np.clip(np.rint(xs.astype(np.float32) + float(step) * flux_xy[0, ys, xs]).astype(np.int32), 0, w - 1)
    ny = np.clip(np.rint(ys.astype(np.float32) + float(step) * flux_xy[1, ys, xs]).astype(np.int32), 0, h - 1)
    votes = np.zeros((h, w), dtype=np.float32)
    np.add.at(votes, (ny, nx), vals)
    return np.clip(0.55 * fg_prob + 0.45 * np.clip(votes * 0.5, 0.0, 1.0), 0.0, 1.0)


def decode_flux_emb_window(
    fg_prob: np.ndarray,
    flux_xy: np.ndarray,
    emb_16: np.ndarray,
    v2_c10_full: np.ndarray,
    *,
    stride: int = STRIDE_P2,
    hi_thr: float = 0.50,
    lo_thr: float = 0.30,
    cos_split_thr: float = 0.55,
    emb_link_thr: float = 0.42,
    wrap_emb_thr: float = 0.55,
    max_gap_px: float = 1200.0,
    min_len: float = MIN_LEN,
    bridge_mode: bool = False,
) -> list[list[Any]]:
    """Decode `stride=2` `(fg_prob, flux_xy, emb_16)` into full-resolution curves (`ABSORB=0`)."""
    from scripts.train_a100_convnext_v2 import _build_overlap_dag, _extract_runs, hysteresis_mask

    voted = _flux_vote_centerline(fg_prob.astype(np.float32), flux_xy.astype(np.float32))
    p_u8 = np.clip(np.rint(voted * 255.0), 0.0, 255.0).astype(np.uint8)
    fg = hysteresis_mask(p_u8, hi_thr=hi_thr, lo_thr=lo_thr)

    run_y, run_x0, run_x1, row_ptr, y_min, h_sub = _extract_runs(fg)
    if len(run_y) < 4:
        return []

    # Break horizontal chimera runs using 16-D embeddings before DAG construction
    run_y, run_x0, run_x1, row_ptr, _, _ = split_runs_by_embedding(
        run_y,
        run_x0,
        run_x1,
        row_ptr,
        y_min,
        h_sub,
        emb_16,
        min_width=4,
        max_width=24,
        cos_split_thr=cos_split_thr,
        min_half_coh=0.72,
    )
    n_runs = len(run_y)
    if n_runs < 4:
        return []

    in_edges, out_edges, in_deg, out_deg, _, _ = _build_overlap_dag(run_x0, run_x1, row_ptr, h_sub)
    is_junc = (in_deg > 1) | (out_deg > 1)

    # Extract pure unmerged contiguous chains (ABSORB=0!)
    visited = np.zeros(n_runs, dtype=bool)
    chains: list[dict[str, Any]] = []
    h2, w2 = fg_prob.shape

    for r0 in range(n_runs):
        if is_junc[r0] or visited[r0]:
            continue
        if in_deg[r0] == 1 and not is_junc[in_edges[r0][0]]:
            continue
        seq = []
        cur = r0
        while True:
            visited[cur] = True
            seq.append(cur)
            if out_deg[cur] != 1:
                break
            nxt = out_edges[cur][0]
            if is_junc[nxt] or visited[nxt]:
                break
            cur = nxt
        if len(seq) < 2:
            continue

        ry = run_y[seq].astype(np.float64)
        rx0 = run_x0[seq].astype(np.float64)
        rx1 = run_x1[seq].astype(np.float64)
        rxm = 0.5 * (rx0 + rx1)
        rw = rx1 - rx0 + 1.0

        # Preserve wide horizontal jump seams within a chain without losing apex/wrap span
        pts_l = []
        for k in range(len(seq)):
            if rw[k] <= 6.0:
                pts_l.append([rxm[k], ry[k]])
            else:
                xm_prev = rxm[k - 1] if k > 0 else rxm[0]
                xm_next = rxm[k + 1] if k + 1 < len(seq) else rxm[-1]
                if xm_prev <= xm_next:
                    pts_l.extend([[rx0[k], ry[k]], [rx1[k], ry[k]]])
                else:
                    pts_l.extend([[rx1[k], ry[k]], [rx0[k], ry[k]]])
        pts = np.asarray(pts_l, dtype=np.float64)

        # Sample normalized 16-D embeddings along chain (trim 1px at endpoints if long to avoid junction bleed)
        trim = 2 if len(seq) >= 8 else 0
        sub_y = np.clip(run_y[seq[trim: len(seq) - trim if trim else len(seq)]], 0, h2 - 1)
        sub_x = np.clip(np.rint(0.5 * (run_x0[seq[trim: len(seq) - trim if trim else len(seq)]] + run_x1[seq[trim: len(seq) - trim if trim else len(seq)]])).astype(np.int32), 0, w2 - 1)
        E = emb_16[:, sub_y, sub_x].astype(np.float64).T  # (L, D)
        nrm = np.linalg.norm(E, axis=1, keepdims=True)
        valid_e = nrm[:, 0] > 1e-4
        if not valid_e.any():
            continue
        E_v = E[valid_e] / nrm[valid_e]
        k_end = min(6, len(E_v))
        e_top = E_v[:k_end].mean(axis=0)
        e_top /= max(1e-6, float(np.linalg.norm(e_top)))
        e_bot = E_v[-k_end:].mean(axis=0)
        e_bot /= max(1e-6, float(np.linalg.norm(e_bot)))
        e_mean = E_v.mean(axis=0)
        e_mean /= max(1e-6, float(np.linalg.norm(e_mean)))

        # End velocities (dx/dy)
        k_v = min(6, len(pts) - 1)
        vx_top = float(np.clip((pts[k_v, 0] - pts[0, 0]) / max(1.0, pts[k_v, 1] - pts[0, 1]), -20.0, 20.0))
        vx_bot = float(np.clip((pts[-1, 0] - pts[-1 - k_v, 0]) / max(1.0, pts[-1, 1] - pts[-1 - k_v, 1]), -20.0, 20.0))

        chains.append(
            {
                "pts": pts,
                "e_top": e_top,
                "e_bot": e_bot,
                "e_mean": e_mean,
                "vx_top": vx_top,
                "vx_bot": vx_bot,
                "y0": float(pts[0, 1]),
                "y1": float(pts[-1, 1]),
                "x0": float(pts[0, 0]),
                "x1": float(pts[-1, 0]),
            }
        )

    n_c = len(chains)
    if n_c == 0:
        return []

    # Global 1-to-1 bridge-aware Hungarian linking using 16-D embeddings + trajectory + wrap-around jumps
    max_gap_s = float(max_gap_px) / float(stride)
    INF = 1e6
    C = np.full((n_c, n_c), INF, dtype=np.float64)
    is_wrap_edge = np.zeros((n_c, n_c), dtype=bool)

    for i in range(n_c):
        ci = chains[i]
        for j in range(n_c):
            if i == j:
                continue
            cj = chains[j]
            dy = cj["y0"] - ci["y1"]
            if dy < -4.0 or dy > max_gap_s:
                continue
            dy_pos = max(0.0, dy)
            dx_raw = abs(cj["x0"] - ci["x1"])

            cos_end = float(np.dot(ci["e_bot"], cj["e_top"]))
            cos_mean = float(np.dot(ci["e_mean"], cj["e_mean"]))
            emb_sim = (0.45 * cos_end + 0.55 * cos_mean) if bridge_mode else (0.55 * cos_end + 0.45 * cos_mean)

            # Case A: Normal vertical / crossing / dashed bridge
            dx_lim = (110.0 / stride + 0.75 * dy_pos + 24.0) if bridge_mode else (80.0 / stride + 0.55 * dy_pos + 16.0)
            if dx_raw <= dx_lim:
                if bridge_mode:
                    req_sim = float(emb_link_thr) if dy_pos <= 320.0 else max(float(emb_link_thr), 0.54)
                else:
                    req_sim = float(emb_link_thr) if dy_pos <= 200.0 else max(float(emb_link_thr), 0.62)
                if emb_sim < req_sim:
                    continue
                dy_ext = min(dy_pos, 10.0)
                pred_x = ci["x1"] + ci["vx_bot"] * dy_ext
                dx_pred = min(dx_raw, abs(cj["x0"] - pred_x))
                if bridge_mode:
                    dy_pen = 0.0020 * min(dy_pos, 250.0) + 0.0005 * max(0.0, dy_pos - 250.0)
                    C[i, j] = 2.6 * (1.0 - emb_sim) + 0.008 * min(dx_pred, 90.0) + dy_pen
                else:
                    dy_pen = 0.004 * min(dy_pos, 200.0) + 0.001 * max(0.0, dy_pos - 200.0)
                    C[i, j] = 3.0 * (1.0 - emb_sim) + 0.012 * min(dx_pred, 80.0) + dy_pen
            # Case B: Horizontal wrap-around jump across track width
            elif dy_pos <= (48.0 / stride if bridge_mode else 32.0 / stride) and dx_raw >= 120.0 / stride:
                w_thr = max(0.45, float(wrap_emb_thr) - 0.05) if bridge_mode else float(wrap_emb_thr)
                if emb_sim < w_thr:
                    continue
                C[i, j] = 2.8 * (1.0 - emb_sim) + 0.02 * dy_pos + 0.35
                is_wrap_edge[i, j] = True

    slack_thr = 2.75 if bridge_mode else 2.2
    slack = np.full((n_c, n_c), INF, dtype=np.float64)
    np.fill_diagonal(slack, slack_thr)
    ri, ci_idx = linear_sum_assignment(np.hstack([C, slack]))

    nxt_map: dict[int, tuple[int, bool]] = {}
    prev_map: dict[int, int] = {}
    for r_i, c_j in zip(ri.tolist(), ci_idx.tolist()):
        if c_j < n_c and C[r_i, c_j] < slack_thr:
            nxt_map[r_i] = (c_j, bool(is_wrap_edge[r_i, c_j]))
            prev_map[c_j] = r_i

    # Pass 2 (bridge_mode only): stitch remaining disjoint fragments using whole-track 16D cosine similarity
    if bridge_mode and n_c >= 2:
        # Collect current stitched sequences
        vis_p2 = set()
        seqs: list[list[int]] = []
        for pass_head in (True, False):
            for st in range(n_c):
                if st in vis_p2 or (pass_head and st in prev_map):
                    continue
                sq = []
                cur = st
                while cur is not None and cur not in vis_p2:
                    vis_p2.add(cur)
                    sq.append(cur)
                    lk = nxt_map.get(cur)
                    cur = lk[0] if lk is not None else None
                if sq:
                    seqs.append(sq)
        if len(seqs) >= 2:
            tr_info = []
            for sq in seqs:
                w_embs = []
                for cid in sq:
                    w_len = max(1.0, float(len(chains[cid]["pts"])))
                    w_embs.append(chains[cid]["e_mean"] * w_len)
                em_tr = np.sum(w_embs, axis=0)
                em_tr /= max(1e-6, float(np.linalg.norm(em_tr)))
                c_head = chains[sq[0]]
                c_tail = chains[sq[-1]]
                tr_info.append((sq, em_tr, c_head, c_tail))
            nt = len(tr_info)
            C2 = np.full((nt, nt), INF, dtype=np.float64)
            wrap2 = np.zeros((nt, nt), dtype=bool)
            req_p2 = max(0.62, float(emb_link_thr) + 0.20)
            for a in range(nt):
                sq_a, em_a, _ha, ta = tr_info[a]
                for b in range(nt):
                    if a == b:
                        continue
                    sq_b, em_b, hb, _tb = tr_info[b]
                    dy = hb["y0"] - ta["y1"]
                    if dy < -6.0 or dy > max_gap_s:
                        continue
                    dy_pos = max(0.0, dy)
                    dx_raw = abs(hb["x0"] - ta["x1"])
                    cos_tr = float(np.dot(em_a, em_b))
                    cos_end = float(np.dot(ta["e_bot"], hb["e_top"]))
                    sim2 = 0.65 * cos_tr + 0.35 * cos_end
                    if sim2 < req_p2:
                        continue
                    if dx_raw <= 140.0 / stride + 0.85 * dy_pos + 32.0:
                        C2[a, b] = 2.4 * (1.0 - sim2) + 0.0015 * dy_pos + 0.005 * min(dx_raw, 120.0)
                    elif dy_pos <= 64.0 / stride and dx_raw >= 120.0 / stride and sim2 >= 0.68:
                        C2[a, b] = 2.4 * (1.0 - sim2) + 0.015 * dy_pos + 0.30
                        wrap2[a, b] = True
            sl2_thr = 1.65
            sl2 = np.full((nt, nt), INF, dtype=np.float64)
            np.fill_diagonal(sl2, sl2_thr)
            r2i, c2j = linear_sum_assignment(np.hstack([C2, sl2]))
            for a, b in zip(r2i.tolist(), c2j.tolist()):
                if b < nt and C2[a, b] < sl2_thr:
                    tail_cid = tr_info[a][0][-1]
                    head_cid = tr_info[b][0][0]
                    if tail_cid not in nxt_map and head_cid not in prev_map:
                        nxt_map[tail_cid] = (head_cid, bool(wrap2[a, b]))
                        prev_map[head_cid] = tail_cid

    # Trace stitched tracks -> break into parts ONLY on long non-wrap gaps, keep direct segment on wraps & short bridges
    rh, rw_full = int(v2_c10_full.shape[0]), int(v2_c10_full.shape[1])
    visited_c = set()
    curves: list[list[Any]] = []
    direct_gap_thr = 56.0 if bridge_mode else 40.0

    for pass_head in (True, False):
        for start in range(n_c):
            if start in visited_c:
                continue
            if pass_head and start in prev_map:
                continue
            parts: list[np.ndarray] = []
            cur_buf: list[np.ndarray] = []
            cur = start
            while cur is not None and cur not in visited_c:
                visited_c.add(cur)
                pts_full = chains[cur]["pts"] * float(stride)
                pts_full[:, 0] = np.clip(pts_full[:, 0], 0.0, float(max(0, rw_full - 1)))
                pts_full[:, 1] = np.clip(pts_full[:, 1], 0.0, float(max(0, rh - 1)))
                cur_buf.append(pts_full)

                link = nxt_map.get(cur)
                if link is None:
                    break
                nxt_id, is_wrap = link
                if nxt_id in visited_c:
                    break
                dy_gap = (chains[nxt_id]["y0"] - chains[cur]["y1"]) * float(stride)
                # Keep direct connecting segment across crossings AND wrap-around jumps (I1!);
                # split with `None` only on long vertical dashed/occluded gaps.
                if (not is_wrap) and dy_gap > direct_gap_thr:
                    parts.append(np.vstack(cur_buf))
                    cur_buf = []
                cur = nxt_id

            if cur_buf:
                parts.append(np.vstack(cur_buf))
            parts = snap_parts_to_ridge(parts, v2_c10_full, tau=2.5, min_prob=0.18)
            curve = parts_to_curve(parts, min_len=min_len)
            if curve is not None:
                curves.append(curve)

    return curves
