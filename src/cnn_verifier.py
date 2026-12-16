"""TEST B — Visual CNN Candidate Verifier (`resnet34d.ra2_in1k` [Apache-2.0, in1k-only]).

Takes a 5-channel visual window tensor `(5, H_v, W_v)`:
  - ch 0..2: resized RGB/ink window `[y_score0, y_score1] x [0, W]`
  - ch 3:    binary rasterized mask of the candidate curve being judged
  - ch 4:    density/binary mask of all OTHER candidates in the same window
and predicts:
  - `cnn_f1` in `[0, 1]`: true pair F1 (`y_r1`) against GT in the window
  - `cnn_p_match` in `[0, 1]`: probability `is_matched = (y_r1 >= 0.50)`

Strictly 5-fold GroupKFold OOF on `b11` candidates (zero `b12` leakage, `holdout135` locked).
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VERIFIER_BACKBONE_DEFAULT = "resnet34d.ra2_in1k"
VERIFIER_SIZE = (384, 384)  # (H_v, W_v)


class CandidateCNNVerifier(nn.Module):
    """Lightweight 5-ch `resnet34d.ra2_in1k` [Apache-2.0] visual candidate verifier."""

    def __init__(self, backbone: str = VERIFIER_BACKBONE_DEFAULT, pretrained: bool = True):
        super().__init__()
        import timm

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
        self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="")
        # Expand first 3-ch conv to 5-ch while preserving pretrained RGB weights on ch 0..2
        conv1 = self.encoder.conv1[0] if isinstance(self.encoder.conv1, nn.Sequential) else self.encoder.conv1
        old_w = conv1.weight.data
        new_conv = nn.Conv2d(
            5,
            conv1.out_channels,
            kernel_size=conv1.kernel_size,
            stride=conv1.stride,
            padding=conv1.padding,
            bias=(conv1.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(old_w)
            new_conv.weight[:, 3:].normal_(0.0, 0.02)
            if conv1.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(conv1.bias.data)
        if isinstance(self.encoder.conv1, nn.Sequential):
            self.encoder.conv1[0] = new_conv
        else:
            self.encoder.conv1 = new_conv

        feat_dim = int(self.encoder.num_features)
        self.head = nn.Sequential(
            nn.Linear(feat_dim * 2, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 2),  # [f1_logit, match_logit]
        )

    def forward(self, x5: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Normalize RGB channels 0..2 with ImageNet stats; keep mask channels 3..4 in [0, 1]
        mean = x5.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x5.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x_norm = torch.cat([(x5[:, :3] - mean) / std, x5[:, 3:5]], dim=1)
        feat = self.encoder.forward_features(x_norm)
        f_avg = feat.mean(dim=(2, 3))
        f_max = feat.amax(dim=(2, 3))
        logits = self.head(torch.cat([f_avg, f_max], dim=1))
        return logits[:, 0], logits[:, 1]  # (f1_logit, match_logit)


def rasterize_curve_mask_in_window(
    parts: Sequence[np.ndarray],
    y0: float,
    win_h: float,
    img_w: float,
    out_hw: tuple[int, int] = VERIFIER_SIZE,
    thickness: int = 2,
) -> np.ndarray:
    """Rasterize one candidate's window polylines onto `(H_v, W_v)` uint8 binary mask."""
    oh, ow = int(out_hw[0]), int(out_hw[1])
    mask = np.zeros((oh, ow), dtype=np.uint8)
    sx = float(ow - 1) / max(1.0, float(img_w) - 1.0)
    sy = float(oh - 1) / max(1.0, float(win_h) - 1.0)
    for p in parts:
        a = np.asarray(p, dtype=np.float32)
        if a.ndim != 2 or len(a) < 2:
            continue
        pts = np.empty((len(a), 2), dtype=np.int32)
        pts[:, 0] = np.clip(np.rint(a[:, 0] * sx).astype(np.int32), 0, ow - 1)
        pts[:, 1] = np.clip(np.rint((a[:, 1] - float(y0)) * sy).astype(np.int32), 0, oh - 1)
        cv2.polylines(mask, [pts], False, 1, thickness=int(thickness), lineType=cv2.LINE_8)
    return mask


def verifier_loss(
    f1_logit: torch.Tensor,
    match_logit: torch.Tensor,
    y_f1: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    pred_f1 = torch.sigmoid(f1_logit.float())
    y_f1_f = y_f1.float()
    y_match = (y_f1_f >= 0.50).float()
    l_f1 = F.smooth_l1_loss(pred_f1, y_f1_f, beta=0.05)
    l_m = F.binary_cross_entropy_with_logits(match_logit.float(), y_match)
    loss = 2.0 * l_f1 + l_m
    with torch.no_grad():
        mae = float(torch.abs(pred_f1 - y_f1_f).mean().item())
        acc = float(((torch.sigmoid(match_logit.float()) >= 0.5) == (y_match >= 0.5)).float().mean().item())
    return loss, {"loss": float(loss.detach().item()), "mae_f1": mae, "acc_m": acc}
