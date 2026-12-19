"""PyTorch Dataset for paired noisy/ground-truth RGB image patches."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(directory: Path) -> List[Path]:
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL Image into a float32 tensor in [0, 1] of shape [3, H, W]."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a [3, H, W] or [1, 3, H, W] tensor in [0, 1] to an RGB PIL Image."""
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    arr = (tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(
        np.uint8
    )
    return Image.fromarray(arr, mode="RGB")


class PairedImageDataset(Dataset):
    """Loads aligned (noisy, gt) image pairs from `<root>/<split>/noisy` and `<root>/<split>/gt`."""

    def __init__(
        self,
        split_dir: str | Path,
        patch_size: int = 256,
        augment: bool = False,
        transform: Optional[Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.noisy_dir = self.split_dir / "noisy"
        self.gt_dir = self.split_dir / "gt"
        self.patch_size = patch_size
        self.augment = augment
        self.transform = transform

        noisy_files = {p.stem: p for p in _list_images(self.noisy_dir)}
        gt_files = {p.stem: p for p in _list_images(self.gt_dir)}
        common_keys = sorted(noisy_files.keys() & gt_files.keys())

        if not common_keys:
            raise FileNotFoundError(
                f"No matching noisy/gt image pairs found in {self.split_dir}. "
                "Expected subdirectories 'noisy' and 'gt' with matching filenames."
            )

        self.pairs: List[Tuple[Path, Path]] = [
            (noisy_files[k], gt_files[k]) for k in common_keys
        ]

    def __len__(self) -> int:
        return len(self.pairs)

    def _sync_crop_or_resize(
        self, noisy: Image.Image, gt: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        w, h = noisy.size
        ps = self.patch_size
        if w == ps and h == ps:
            return noisy, gt
        if w < ps or h < ps:
            noisy = noisy.resize((max(w, ps), max(h, ps)), Image.BICUBIC)
            gt = gt.resize((max(w, ps), max(h, ps)), Image.BICUBIC)
            w, h = noisy.size

        if self.augment:
            left = random.randint(0, w - ps)
            top = random.randint(0, h - ps)
        else:
            left = (w - ps) // 2
            top = (h - ps) // 2
        box = (left, top, left + ps, top + ps)
        return noisy.crop(box), gt.crop(box)

    def _sync_augment(
        self, noisy: torch.Tensor, gt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < 0.5:
            noisy = torch.flip(noisy, dims=[2])
            gt = torch.flip(gt, dims=[2])
        if random.random() < 0.5:
            noisy = torch.flip(noisy, dims=[1])
            gt = torch.flip(gt, dims=[1])
        k = random.randint(0, 3)
        if k > 0:
            noisy = torch.rot90(noisy, k=k, dims=[1, 2])
            gt = torch.rot90(gt, k=k, dims=[1, 2])
        return noisy, gt

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        noisy_path, gt_path = self.pairs[idx]
        with Image.open(noisy_path) as n_img, Image.open(gt_path) as g_img:
            noisy_img, gt_img = self._sync_crop_or_resize(n_img.convert("RGB"), g_img.convert("RGB"))

        noisy_t = pil_to_tensor(noisy_img)
        gt_t = pil_to_tensor(gt_img)

        if self.augment:
            noisy_t, gt_t = self._sync_augment(noisy_t, gt_t)
        if self.transform is not None:
            noisy_t, gt_t = self.transform(noisy_t, gt_t)

        return noisy_t, gt_t, noisy_path.name
