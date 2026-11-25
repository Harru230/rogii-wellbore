"""Zone-masked multi-task loss for curve segmentation, junction detection, and tangent orientation."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZoneMultiTaskLoss(nn.Module):
    """Computes loss ONLY inside `zone_mask` so unannotated tracks outside `zone` never poison gradients."""

    def __init__(self, pos_weight_curve: float = 4.0, pos_weight_junc: float = 12.0, w_junc: float = 0.5, w_dir: float = 0.3):
        super().__init__()
        self.pos_weight_curve = pos_weight_curve
        self.pos_weight_junc = pos_weight_junc
        self.w_junc = w_junc
        self.w_dir = w_dir

    def forward(self, preds: torch.Tensor, targets: torch.Tensor, zone_mask: torch.Tensor) -> torch.Tensor:
        preds = preds.float()
        z = zone_mask[:, 0].float()                        # (B, H, W)
        z_sum = z.sum().clamp_min(1.0)

        # 1. Curve segmentation: Zone-masked weighted BCE + Soft Dice
        c_logit = preds[:, 0]
        c_gt = targets[:, 0]
        pw_c = c_logit.new_tensor(self.pos_weight_curve)
        bce_c = F.binary_cross_entropy_with_logits(c_logit, c_gt, pos_weight=pw_c, reduction="none")
        loss_bce_c = (bce_c * z).sum() / z_sum

        c_prob = torch.sigmoid(c_logit) * z
        c_gt_z = c_gt * z
        inter = (c_prob * c_gt_z).sum(dim=(1, 2))
        dice_c = 1.0 - (2.0 * inter + 1.0) / (c_prob.sum(dim=(1, 2)) + c_gt_z.sum(dim=(1, 2)) + 1.0)
        loss_curve = loss_bce_c + dice_c.mean()

        # 2. Junction detection: Zone-masked weighted BCE
        j_logit = preds[:, 1]
        j_gt = targets[:, 1]
        pw_j = j_logit.new_tensor(self.pos_weight_junc)
        bce_j = F.binary_cross_entropy_with_logits(j_logit, j_gt, pos_weight=pw_j, reduction="none")
        loss_junc = (bce_j * z).sum() / z_sum

        # 3. Tangent orientation (cos 2theta, sin 2theta) on non-junction curve pixels
        dir_pred = F.normalize(preds[:, 2:4], dim=1, eps=1e-6)
        dir_gt = targets[:, 2:4]
        valid_dir = ((c_gt > 0.5) & (j_gt < 0.5) & (z > 0.5)).float()
        cos_sim = (dir_pred * dir_gt).sum(dim=1)
        loss_dir = ((1.0 - cos_sim) * valid_dir).sum() / valid_dir.sum().clamp_min(1.0)

        return loss_curve + self.w_junc * loss_junc + self.w_dir * loss_dir
