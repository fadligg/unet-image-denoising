"""Train U-Net Denoising model on paired noisy/ground-truth 256x256 RGB patches."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import PairedImageDataset
from src.metrics import SSIMLoss, compute_psnr, compute_ssim
from src.model import UNetDenoiser


def build_criterion(loss_name: str) -> nn.Module:
    if loss_name == "l1":
        return nn.L1Loss()
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name == "l1_ssim":
        l1 = nn.L1Loss()
        ssim_loss = SSIMLoss()

        class CombinedLoss(nn.Module):
            def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                return 0.85 * l1(pred, target) + 0.15 * ssim_loss(pred, target)

        return CombinedLoss()
    raise ValueError(f"Unsupported loss: {loss_name}")


def save_preview_grid(
    noisy: torch.Tensor,
    pred: torch.Tensor,
    gt: torch.Tensor,
    out_path: Path,
    max_samples: int = 3,
) -> None:
    count = min(max_samples, noisy.shape[0])
    fig, axes = plt.subplots(count, 3, figsize=(10, 3.3 * count))
    if count == 1:
        axes = axes[None, :]

    titles = ["Noisy Input", "U-Net Denoised", "Ground Truth"]
    for row in range(count):
        imgs = [noisy[row], pred[row], gt[row]]
        for col, img_t in enumerate(imgs):
            arr = img_t.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
            axes[row, col].imshow(arr)
            if row == 0:
                axes[row, col].set_title(titles[col])
            axes[row, col].axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_curves(history: list[Dict[str, float]], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, [h["val_psnr"] for h in history], color="tab:green", label="Val PSNR")
    axes[1].set_title("Validation PSNR (dB)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    axes[2].plot(epochs, [h["val_ssim"] for h in history], color="tab:orange", label="Val SSIM")
    axes[2].set_title("Validation SSIM")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    max_batches: int = 0,
) -> Tuple[float, float, float, Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    steps = 0
    preview = None
    use_amp = device.type == "cuda"

    pbar = tqdm(loader, desc="Train" if is_train else "Val", leave=False)
    for batch_idx, (noisy, gt, _) in enumerate(pbar):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        noisy = noisy.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(noisy)
            loss = criterion(pred.float(), gt.float())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered during training: {loss.item()}")
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        else:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(noisy)
            loss = criterion(pred.float(), gt.float())

        total_loss += float(loss.item())
        if not is_train:
            total_psnr += compute_psnr(pred, gt)
            total_ssim += compute_ssim(pred, gt)
            if preview is None:
                preview = (noisy.cpu(), pred.cpu(), gt.cpu())
        steps += 1
        pbar.set_postfix(loss=f"{total_loss / steps:.4f}")

    if steps == 0:
        return 0.0, 0.0, 0.0, None
    return (
        total_loss / steps,
        total_psnr / steps if not is_train else 0.0,
        total_ssim / steps if not is_train else 0.0,
        preview,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train U-Net Denoiser on paired image patches.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--loss", choices=["l1", "mse", "l1_ssim"], default="l1_ssim")
    parser.add_argument("--optimizer", choices=["adamw", "adam"], default="adamw")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-residual", action="store_true", help="Predict RGB directly instead of residual.")
    parser.add_argument("--max-batches", type=int, default=0, help="Limit batches per epoch (0 = all).")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    previews_dir = args.output_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    train_ds = PairedImageDataset(args.data_dir / "train", patch_size=args.patch_size, augment=True)
    val_ds = PairedImageDataset(args.data_dir / "val", patch_size=args.patch_size, augment=False)

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    residual = not args.no_residual
    model_config = {
        "in_channels": 3,
        "out_channels": 3,
        "features": [64, 128, 256, 512],
        "residual": residual,
        "patch_size": args.patch_size,
    }
    model = UNetDenoiser(
        in_channels=3,
        out_channels=3,
        features=tuple(model_config["features"]),
        residual=residual,
    ).to(device)

    criterion = build_criterion(args.loss)
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    print(
        f"Training U-Net on {device} | train={len(train_ds)} patches | val={len(val_ds)} patches | "
        f"loss={args.loss} | residual={residual}"
    )

    best_psnr = -1.0
    history: list[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss, _, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            max_batches=args.max_batches,
        )
        val_loss, val_psnr, val_ssim, preview = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            max_batches=args.max_batches,
        )
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_psnr": val_psnr,
            "val_ssim": val_ssim,
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_PSNR={val_psnr:.2f} dB | val_SSIM={val_ssim:.4f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": model_config,
            "val_psnr": val_psnr,
            "val_ssim": val_ssim,
        }
        torch.save(checkpoint, args.output_dir / "last_unet.pth")

        if math.isfinite(val_loss) and val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(checkpoint, args.output_dir / "best_unet.pth")
            if preview is not None:
                save_preview_grid(*preview, previews_dir / f"best_preview_epoch_{epoch:03d}.png")

    with open(args.output_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    with open(args.output_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_val_psnr": best_psnr,
                "epochs": args.epochs,
                "config": model_config,
                "history": history,
            },
            f,
            indent=2,
        )

    save_curves(history, args.output_dir / "training_curves.png")
    print(f"Done. Best val PSNR: {best_psnr:.2f} dB -> saved to {args.output_dir / 'best_unet.pth'}")


if __name__ == "__main__":
    main()
