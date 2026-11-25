"""Multi-head U-Net / FPN architectures with strictly commercial-friendly licenses (Apache-2.0 / MIT).

Outputs 4 channels per pixel:
  [0]: curve logit
  [1]: junction/crossing logit
  [2]: raw cos(2*theta)
  [3]: raw sin(2*theta)
Also appends normalized horizontal coordinate `x / W` as an optional 4th input channel so the network
knows track boundaries and wrap-around edges.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


class ResUNetMultiHead(nn.Module):
    """Lightweight residual U-Net predicting curve mask, junction mask, and (cos 2theta, sin 2theta)."""

    def __init__(self, in_ch: int = 3, channels: tuple[int, ...] = (32, 64, 128, 256, 384)):
        super().__init__()
        self.enc = nn.ModuleList(
            [ResBlock(in_ch, channels[0])]
            + [ResBlock(channels[k], channels[k + 1]) for k in range(len(channels) - 1)]
        )
        self.dec = nn.ModuleList(
            [ResBlock(channels[k + 1] + channels[k], channels[k]) for k in range(len(channels) - 1)]
        )
        self.head = nn.Conv2d(channels[0], 4, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - 0.5) / 0.5
        feats = []
        for k, block in enumerate(self.enc):
            x = block(x if k == 0 else F.max_pool2d(x, 2))
            feats.append(x)
        h = feats[-1]
        for k in range(len(self.dec) - 1, -1, -1):
            h = F.interpolate(h, size=feats[k].shape[-2:], mode="bilinear", align_corners=False)
            h = self.dec[k](torch.cat([h, feats[k]], dim=1))
        return self.head(h)


class TimmUNetMultiHead(nn.Module):
    """Pretrained `timm` encoder (e.g. `convnext_small.fb_in22k` or `resnet34d`, Apache-2.0) + U-Net decoder."""

    def __init__(self, backbone: str = "resnet34d", pretrained: bool = True, dec_ch: tuple[int, ...] = (256, 128, 64, 32)):
        super().__init__()
        import timm  # Apache-2.0 license

        self.encoder = timm.create_model(backbone, pretrained=pretrained, features_only=True, in_chans=3)
        enc_ch = self.encoder.feature_info.channels()  # e.g. [64, 64, 128, 256, 512] or 4 stages for ConvNeXt
        self.stem = ResBlock(3, 32)
        stages = len(enc_ch)
        dec_blocks = []
        cur = enc_ch[-1]
        for k in range(stages - 2, -1, -1):
            out_c = dec_ch[min(len(dec_ch) - 1, stages - 2 - k)]
            dec_blocks.append(ResBlock(cur + enc_ch[k], out_c))
            cur = out_c
        self.dec = nn.ModuleList(dec_blocks)
        self.final_fuse = ResBlock(cur + 32, 32)
        self.head = nn.Conv2d(32, 4, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem((x - 0.5) / 0.5)
        # ImageNet normalization
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        feats = self.encoder((x - mean) / std)
        h = feats[-1]
        for idx, block in enumerate(self.dec):
            skip = feats[len(feats) - 2 - idx]
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = block(torch.cat([h, skip], dim=1))
        h = F.interpolate(h, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        h = self.final_fuse(torch.cat([h, s0], dim=1))
        return self.head(h)


def build_model(arch: str = "resunet", pretrained: bool = True) -> nn.Module:
    if arch == "resunet":
        return ResUNetMultiHead()
    return TimmUNetMultiHead(backbone=arch, pretrained=pretrained)
