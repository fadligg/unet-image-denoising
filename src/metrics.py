"""Image quality evaluation metrics (PSNR and SSIM) in pure PyTorch."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _gaussian_window(
    window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    gauss = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    gauss = gauss / gauss.sum()
    kernel_2d = gauss.unsqueeze(1) @ gauss.unsqueeze(0)
    window = kernel_2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, window_size, window_size).contiguous()
    return window


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Compute mean PSNR (dB) over a batch of images in [0, data_range]."""
    pred = pred.detach().float().clamp(0.0, data_range)
    target = target.detach().float().clamp(0.0, data_range)
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    psnr = 10.0 * torch.log10((data_range ** 2) / torch.clamp(mse, min=1e-10))
    return float(psnr.mean().item())


def _ssim_map(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    pred = pred.float()
    target = target.float()
    channels = pred.shape[1]
    window = _gaussian_window(window_size, sigma, channels, pred.device, pred.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(pred, window, padding=pad, groups=channels)
    mu2 = F.conv2d(target, window, padding=pad, groups=channels)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = torch.clamp(F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu1_sq, min=0.0)
    sigma2_sq = torch.clamp(F.conv2d(target * target, window, padding=pad, groups=channels) - mu2_sq, min=0.0)
    sigma12 = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return numerator / torch.clamp(denominator, min=1e-8)


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute mean SSIM over a batch of [B, C, H, W] images in [0, data_range]."""
    pred = pred.detach().float().clamp(0.0, data_range)
    target = target.detach().float().clamp(0.0, data_range)
    ssim_map = _ssim_map(pred, target, data_range, window_size, sigma)
    return float(ssim_map.mean().item())


class SSIMLoss(torch.nn.Module):
    """Differentiable 1 - SSIM loss for training."""

    def __init__(self, data_range: float = 1.0, window_size: int = 11, sigma: float = 1.5) -> None:
        super().__init__()
        self.data_range = data_range
        self.window_size = window_size
        self.sigma = sigma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            pred_f = pred.float().clamp(0.0, self.data_range)
            target_f = target.float().clamp(0.0, self.data_range)
            ssim_map = _ssim_map(
                pred_f, target_f, self.data_range, self.window_size, self.sigma
            )
            return 1.0 - ssim_map.mean()
