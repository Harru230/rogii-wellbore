"""Multi-head U-Net architectures with commercial-friendly licenses (`LICENSES.md`: Apache-2.0 / MIT).

Outputs 4 channels per pixel at full native stride-1 resolution:
  [0]: Gaussian centerline logit (`sigma = 1.5 px`)
  [1]: Gaussian junction logit (`sigma = 2.5 px`)
  [2]: raw `cos(2 * theta)`
  [3]: raw `sin(2 * theta)`

Accepts either 4-channel `[R, G, B, x_rel]` or 3-channel `[R, G, B]` (auto-appending normalized `x / W`),
and bridges stride-4 backbones (e.g. ConvNeXt-Tiny) with dedicated stride-2 and stride-1 RGB+Coord skips.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_4ch_coord(x: torch.Tensor) -> torch.Tensor:
    if x.shape[1] == 4:
        return x
    B, _, H, W = x.shape
    gx = torch.linspace(0.0, 1.0, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
    return torch.cat([x, gx], dim=1)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = (
            nn.Identity()
            if (in_ch == out_ch and stride == 1)
            else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


class ResUNetMultiHead(nn.Module):
    """Lightweight residual U-Net with `x/W` CoordConv."""

    def __init__(self, channels: tuple[int, ...] = (32, 64, 128, 256, 384)):
        super().__init__()
        self.enc = nn.ModuleList(
            [ResBlock(4, channels[0])]
            + [ResBlock(channels[k], channels[k + 1]) for k in range(len(channels) - 1)]
        )
        self.dec = nn.ModuleList(
            [ResBlock(channels[k + 1] + channels[k], channels[k]) for k in range(len(channels) - 1)]
        )
        self.head = nn.Conv2d(channels[0], 4, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (_ensure_4ch_coord(x) - 0.5) / 0.5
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
    """Pretrained `timm` encoder (`resnet34d.ra2_in1k` Apache-2.0 or `convnext_tiny.fb_in1k` MIT) + full-res UNet.

    Includes dedicated stride-1 (`s1`, 32 ch) and stride-2 (`s2`, 48 ch) RGB+Coord branches so even
    stride-4 encoders like ConvNeXt recover crisp 1-2 px centerlines within `TAU = 4 px`.
    """

    def __init__(
        self,
        backbone: str = "resnet34d",
        pretrained: bool = True,
        dec_ch: tuple[int, ...] = (256, 128, 96, 64),
    ):
        super().__init__()
        import timm

        self.encoder = timm.create_model(backbone, pretrained=pretrained, features_only=True, in_chans=3)
        enc_ch = self.encoder.feature_info.channels()
        enc_reductions = self.encoder.feature_info.reduction()  # e.g. [2, 4, 8, 16, 32] or [4, 8, 16, 32]
        self.first_reduction = int(enc_reductions[0])

        self.stem_s1 = ResBlock(4, 32, stride=1)
        self.stem_s2 = ResBlock(32, 48, stride=2)

        dec_blocks = []
        cur = enc_ch[-1]
        for k in range(len(enc_ch) - 2, -1, -1):
            out_c = dec_ch[min(len(dec_ch) - 1, len(enc_ch) - 2 - k)]
            dec_blocks.append(ResBlock(cur + enc_ch[k], out_c))
            cur = out_c
        self.dec = nn.ModuleList(dec_blocks)

        self.fuse_s2 = ResBlock(cur + 48, 48)
        self.fuse_s1 = ResBlock(48 + 32, 32)
        self.head = nn.Conv2d(32, 4, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x4 = _ensure_4ch_coord(x)
        rgb = x4[:, :3]
        s1 = self.stem_s1((x4 - 0.5) / 0.5)          # stride 1: (B, 32, H, W)
        s2 = self.stem_s2(s1)                         # stride 2: (B, 48, H/2, W/2)

        mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        feats = self.encoder((rgb - mean) / std)

        h = feats[-1]
        for idx, block in enumerate(self.dec):
            skip = feats[len(feats) - 2 - idx]
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = block(torch.cat([h, skip], dim=1))

        # Fuse stride-2 detail (upsample first if encoder stopped at stride 4, e.g. ConvNeXt)
        if h.shape[-2:] != s2.shape[-2:]:
            h = F.interpolate(h, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        h = self.fuse_s2(torch.cat([h, s2], dim=1))

        # Fuse stride-1 full native pixel detail
        h = F.interpolate(h, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        h = self.fuse_s1(torch.cat([h, s1], dim=1))
        return self.head(h)


def build_model(arch: str = "resunet", pretrained: bool = True) -> nn.Module:
    if arch == "resunet":
        return ResUNetMultiHead()
    return TimmUNetMultiHead(backbone=arch, pretrained=pretrained)
