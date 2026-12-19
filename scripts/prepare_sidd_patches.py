"""Prepare 256x256 paired patches from SIDD (or generate synthetic sample data for smoke tests).

Supports:
1) Official / HuggingFace SIDD layout: <raw_dir>/Data/<scene_id>/*NOISY* & *GT*
   (or <raw_dir>/<scene_id>/*NOISY* & *GT*)
2) Flat paired layout: <raw_dir>/NOISY_SRGB/* & <raw_dir>/GT_SRGB/* (or noisy/ & gt/)
3) Synthetic sample mode (--generate-sample) for immediate end-to-end verification.

Scene-level train/val/test splitting ensures patches from the same scene never leak across splits.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS


def discover_sidd_pairs(raw_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Discover (scene_name, noisy_path, gt_path) tuples from SIDD directory layouts."""
    pairs: List[Tuple[str, Path, Path]] = []

    # Check flat folders first: NOISY_SRGB/GT_SRGB or noisy/gt
    for noisy_name, gt_name in [("NOISY_SRGB", "GT_SRGB"), ("noisy", "gt")]:
        n_dir = raw_dir / noisy_name
        g_dir = raw_dir / gt_name
        if n_dir.is_dir() and g_dir.is_dir():
            n_map = {p.stem.replace("_NOISY_SRGB", "").replace("_NOISY", ""): p for p in n_dir.iterdir() if _is_image(p)}
            g_map = {p.stem.replace("_GT_SRGB", "").replace("_GT", ""): p for p in g_dir.iterdir() if _is_image(p)}
            for key in sorted(n_map.keys() & g_map.keys()):
                pairs.append((key, n_map[key], g_map[key]))
            if pairs:
                return pairs

    # Check scene-based folder recursively (supports SIDD_Medium_Srgb/Data/<scene>, Data/<scene>, etc.)
    for candidate_dir in sorted(p for p in raw_dir.rglob("*") if p.is_dir()):
        imgs = sorted(p for p in candidate_dir.iterdir() if _is_image(p))
        if not imgs:
            continue
        noisy_files = [p for p in imgs if "NOISY" in p.name.upper()]
        gt_files = [p for p in imgs if "GT" in p.name.upper()]
        if noisy_files and gt_files:
            for idx, (n_path, g_path) in enumerate(zip(noisy_files, gt_files)):
                scene_id = (
                    f"{candidate_dir.name}_{idx:02d}"
                    if len(noisy_files) > 1
                    else candidate_dir.name
                )
                pairs.append((scene_id, n_path, g_path))

    return pairs


def generate_synthetic_sample_dataset(raw_dir: Path, num_scenes: int = 12, seed: int = 42) -> None:
    """Create realistic synthetic clean/noisy RGB scenes (768x512) for pipeline testing."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    noisy_dir = raw_dir / "noisy"
    gt_dir = raw_dir / "gt"
    noisy_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    w, h = 768, 512
    for i in range(num_scenes):
        # Build a clean scene with smooth gradients, sharp edges, and fine textures
        x = np.linspace(0, 1, w, dtype=np.float32)
        y = np.linspace(0, 1, h, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)

        base = np.zeros((h, w, 3), dtype=np.float32)
        base[..., 0] = 0.20 + 0.55 * xx + 0.15 * np.sin(6.0 * yy + i)
        base[..., 1] = 0.25 + 0.45 * yy + 0.15 * np.cos(5.0 * xx - i)
        base[..., 2] = 0.30 + 0.40 * (1.0 - xx * yy)
        base = np.clip(base, 0.05, 0.92)

        img = Image.fromarray((base * 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)
        for _ in range(18):
            x0 = py_rng.randint(0, w - 80)
            y0 = py_rng.randint(0, h - 80)
            x1 = x0 + py_rng.randint(30, 160)
            y1 = y0 + py_rng.randint(30, 160)
            color = tuple(py_rng.randint(25, 240) for _ in range(3))
            if py_rng.random() < 0.5:
                draw.rectangle([x0, y0, x1, y1], fill=color, outline=(255, 255, 255))
            else:
                draw.ellipse([x0, y0, x1, y1], fill=color)
        for _ in range(12):
            pts = [(py_rng.randint(0, w), py_rng.randint(0, h)) for _ in range(2)]
            draw.line(pts, fill=tuple(py_rng.randint(40, 255) for _ in range(3)), width=py_rng.randint(2, 5))

        gt_img = img.filter(ImageFilter.GaussianBlur(radius=0.3))
        gt_arr = np.asarray(gt_img, dtype=np.float32) / 255.0

        # Simulate realistic camera sensor noise: signal-dependent shot + read + chroma noise
        shot_std = 0.04 + 0.03 * np.sqrt(np.clip(gt_arr, 0.0, 1.0))
        read_noise = rng.normal(0.0, 0.055, size=gt_arr.shape).astype(np.float32)
        chroma_noise = rng.normal(0.0, 0.03, size=(h // 2, w // 2, 3)).astype(np.float32)
        chroma_noise = np.repeat(np.repeat(chroma_noise, 2, axis=0), 2, axis=1)
        noisy_arr = np.clip(gt_arr + rng.normal(0.0, 1.0, gt_arr.shape) * shot_std + read_noise + chroma_noise, 0.0, 1.0)

        scene_name = f"sample_scene_{i:03d}.png"
        gt_img.save(gt_dir / scene_name)
        Image.fromarray((noisy_arr * 255).astype(np.uint8), mode="RGB").save(noisy_dir / scene_name)


def extract_patches(
    pairs: List[Tuple[str, Path, Path]],
    out_split_dir: Path,
    patch_size: int,
    stride: int,
    max_patches_per_image: int,
    rng: random.Random,
) -> int:
    noisy_out = out_split_dir / "noisy"
    gt_out = out_split_dir / "gt"
    noisy_out.mkdir(parents=True, exist_ok=True)
    gt_out.mkdir(parents=True, exist_ok=True)

    saved = 0
    for scene_id, noisy_path, gt_path in pairs:
        with Image.open(noisy_path) as n_im, Image.open(gt_path) as g_im:
            noisy_rgb = n_im.convert("RGB")
            gt_rgb = g_im.convert("RGB")
            w, h = noisy_rgb.size
            if w < patch_size or h < patch_size:
                scale = max(patch_size / w, patch_size / h)
                new_size = (int(round(w * scale)), int(round(h * scale)))
                noisy_rgb = noisy_rgb.resize(new_size, Image.BICUBIC)
                gt_rgb = gt_rgb.resize(new_size, Image.BICUBIC)
                w, h = noisy_rgb.size

            coords = [
                (x, y)
                for y in range(0, h - patch_size + 1, stride)
                for x in range(0, w - patch_size + 1, stride)
            ]
            if max_patches_per_image > 0 and len(coords) > max_patches_per_image:
                coords = rng.sample(coords, max_patches_per_image)

            for p_idx, (x, y) in enumerate(coords):
                box = (x, y, x + patch_size, y + patch_size)
                fname = f"{scene_id}_p{p_idx:04d}.png"
                noisy_rgb.crop(box).save(noisy_out / fname)
                gt_rgb.crop(box).save(gt_out / fname)
                saved += 1
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 256x256 paired patches from SIDD.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/SIDD_Small_sRGB_Only"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--max-images", type=int, default=0, help="0 = use all discovered pairs")
    parser.add_argument("--max-patches-per-image", type=int, default=20, help="0 = extract all grid patches")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate synthetic noisy/clean sample dataset to test the pipeline immediately.",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    if args.generate_sample:
        sample_dir = Path("data/sample_raw")
        print(f"Generating synthetic sample scenes into {sample_dir}...")
        generate_synthetic_sample_dataset(sample_dir, num_scenes=12, seed=args.seed)
        args.raw_dir = sample_dir

    pairs = discover_sidd_pairs(args.raw_dir)
    if not pairs:
        raise FileNotFoundError(
            f"No SIDD noisy/gt pairs found under {args.raw_dir}. "
            "Check the directory layout or pass --generate-sample for a local smoke test."
        )

    rng.shuffle(pairs)
    if args.max_images > 0:
        pairs = pairs[: args.max_images]

    n = len(pairs)
    n_train = max(1, int(round(n * args.train_ratio)))
    n_val = max(1, int(round(n * args.val_ratio))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_train = n - 2
        n_val = 1

    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train : n_train + n_val]
    test_pairs = pairs[n_train + n_val :]

    print(f"Discovered {n} scene pairs -> train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}")

    for split_name, split_pairs in [("train", train_pairs), ("val", val_pairs), ("test", test_pairs)]:
        if not split_pairs:
            continue
        count = extract_patches(
            split_pairs,
            args.out_dir / split_name,
            patch_size=args.patch_size,
            stride=args.stride,
            max_patches_per_image=args.max_patches_per_image,
            rng=rng,
        )
        print(f"Saved {count} patches to {args.out_dir / split_name}")


if __name__ == "__main__":
    main()
