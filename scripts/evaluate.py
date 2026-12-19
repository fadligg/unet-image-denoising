"""Evaluate trained U-Net model vs classical filters (Gaussian, Median) on test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import PairedImageDataset
from src.metrics import compute_psnr, compute_ssim
from src.model import UNetDenoiser, denoise_tensor_padded


def apply_classical_filter(batch: torch.Tensor, method: str) -> torch.Tensor:
    out = []
    arr_batch = (batch.detach().cpu().clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).astype(
        np.uint8
    )
    for img in arr_batch:
        if method == "gaussian":
            filtered = cv2.GaussianBlur(img, (5, 5), sigmaX=1.2)
        elif method == "median":
            filtered = cv2.medianBlur(img, 5)
        else:
            raise ValueError(f"Unknown method: {method}")
        out.append(torch.from_numpy(filtered.astype(np.float32) / 255.0).permute(2, 0, 1))
    return torch.stack(out, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate U-Net denoiser against classical filters.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_unet.pth"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})
    model = UNetDenoiser(
        in_channels=cfg.get("in_channels", 3),
        out_channels=cfg.get("out_channels", 3),
        features=tuple(cfg.get("features", (64, 128, 256, 512))),
        residual=cfg.get("residual", True),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_ds = PairedImageDataset(args.data_dir / "test", patch_size=args.patch_size, augment=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    stats = {
        "noisy": {"psnr": 0.0, "ssim": 0.0},
        "gaussian": {"psnr": 0.0, "ssim": 0.0},
        "median": {"psnr": 0.0, "ssim": 0.0},
        "unet": {"psnr": 0.0, "ssim": 0.0},
    }
    batches = 0
    sample_vis = None

    with torch.no_grad():
        for noisy, gt, _ in test_loader:
            noisy_dev = noisy.to(device)
            gt_dev = gt.to(device)

            pred = denoise_tensor_padded(model, noisy_dev)
            gauss = apply_classical_filter(noisy, "gaussian").to(device)
            median = apply_classical_filter(noisy, "median").to(device)

            for key, img_t in [
                ("noisy", noisy_dev),
                ("gaussian", gauss),
                ("median", median),
                ("unet", pred),
            ]:
                stats[key]["psnr"] += compute_psnr(img_t, gt_dev)
                stats[key]["ssim"] += compute_ssim(img_t, gt_dev)

            if sample_vis is None:
                sample_vis = (noisy.cpu(), gauss.cpu(), median.cpu(), pred.cpu(), gt.cpu())
            batches += 1

    for key in stats:
        stats[key]["psnr"] = round(stats[key]["psnr"] / max(1, batches), 4)
        stats[key]["ssim"] = round(stats[key]["ssim"] / max(1, batches), 4)

    summary_path = args.output_dir / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"num_test_patches": len(test_ds), "metrics": stats}, f, indent=2)

    print("Evaluation Results (Test Split):")
    for key, val in stats.items():
        print(f"  {key:<10} | PSNR: {val['psnr']:.2f} dB | SSIM: {val['ssim']:.4f}")

    if sample_vis is not None:
        noisy_s, gauss_s, median_s, pred_s, gt_s = sample_vis
        rows = min(3, noisy_s.shape[0])
        fig, axes = plt.subplots(rows, 5, figsize=(16, 3.2 * rows))
        if rows == 1:
            axes = axes[None, :]
        cols = [
            ("Noisy Input", noisy_s),
            ("Gaussian (5x5)", gauss_s),
            ("Median (5x5)", median_s),
            ("U-Net (Ours)", pred_s),
            ("Ground Truth", gt_s),
        ]
        for r in range(rows):
            for c, (title, tensor_b) in enumerate(cols):
                arr = tensor_b[r].clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                axes[r, c].imshow(arr)
                if r == 0:
                    axes[r, c].set_title(title)
                axes[r, c].axis("off")
        plt.tight_layout()
        fig.savefig(args.output_dir / "before_after_grid.png", dpi=150)
        plt.close(fig)
        print(f"Saved visual grid to {args.output_dir / 'before_after_grid.png'}")


if __name__ == "__main__":
    main()
