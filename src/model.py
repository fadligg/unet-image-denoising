"""U-Net Denoising architecture aligned with the project specification.

Encoder: Conv2d(3x3) + BatchNorm2d + ReLU (DoubleConv) + MaxPool2d(2),
         channels 64 -> 128 -> 256 -> 512.
Bottleneck: DoubleConv 512 -> 1024.
Decoder: ConvTranspose2d(2x2) + skip connections (torch.cat) + DoubleConv.
Output: Conv2d(1x1) -> 3 RGB channels.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive (Conv2d 3x3 -> BatchNorm2d -> ReLU) blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetDenoiser(nn.Module):
    """U-Net model for RGB image denoising and visual quality restoration."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        features: Sequence[int] = (64, 128, 256, 512),
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = tuple(features)
        self.residual = residual

        self.encoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        curr_channels = in_channels
        for feat in self.features:
            self.encoders.append(DoubleConv(curr_channels, feat))
            curr_channels = feat

        self.bottleneck = DoubleConv(self.features[-1], self.features[-1] * 2)

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for feat in reversed(self.features):
            self.upconvs.append(
                nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2)
            )
            self.decoders.append(DoubleConv(feat * 2, feat))

        self.final_conv = nn.Conv2d(self.features[0], out_channels, kernel_size=1)
        if self.residual:
            nn.init.zeros_(self.final_conv.weight)
            if self.final_conv.bias is not None:
                nn.init.zeros_(self.final_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        out = x

        for encoder in self.encoders:
            out = encoder(out)
            skips.append(out)
            out = self.pool(out)

        out = self.bottleneck(out)
        skips = skips[::-1]

        for idx, (upconv, decoder) in enumerate(zip(self.upconvs, self.decoders)):
            out = upconv(out)
            skip = skips[idx]
            if out.shape[2:] != skip.shape[2:]:
                out = F.interpolate(
                    out, size=skip.shape[2:], mode="bilinear", align_corners=False
                )
            out = torch.cat((skip, out), dim=1)
            out = decoder(out)

        out = self.final_conv(out)
        if self.residual:
            return torch.clamp(x + out, 0.0, 1.0)
        return torch.sigmoid(out)


@torch.no_grad()
def denoise_tensor_padded(
    model: nn.Module, image_tensor: torch.Tensor, divisor: int = 16
) -> torch.Tensor:
    """Run inference on an arbitrary-resolution [B, C, H, W] tensor safely."""
    _, _, h, w = image_tensor.shape
    pad_h = (divisor - h % divisor) % divisor
    pad_w = (divisor - w % divisor) % divisor

    if pad_h > 0 or pad_w > 0:
        padded = F.pad(image_tensor, (0, pad_w, 0, pad_h), mode="reflect")
    else:
        padded = image_tensor

    pred = model(padded)
    return pred[:, :, :h, :w]
