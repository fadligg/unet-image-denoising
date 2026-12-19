"""Streamlit Deployment App: Deep Learning Image Denoising (U-Net)."""

from __future__ import annotations

import io
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import streamlit as st
import torch

from src.dataset import pil_to_tensor, tensor_to_pil
from src.metrics import compute_psnr, compute_ssim
from src.model import UNetDenoiser, denoise_tensor_padded

DEFAULT_CKPT = Path("checkpoints/best_unet.pth")
SAMPLE_TEST_DIR = Path("data/processed/test/noisy")
SAMPLE_GT_DIR = Path("data/processed/test/gt")


@st.cache_resource
def load_unet_model(ckpt_path_str: str) -> tuple[UNetDenoiser, dict, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(ckpt_path_str)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})
    model = UNetDenoiser(
        in_channels=cfg.get("in_channels", 3),
        out_channels=cfg.get("out_channels", 3),
        features=tuple(cfg.get("features", (64, 128, 256, 512))),
        residual=cfg.get("residual", True),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt, device


def apply_classical_baseline(pil_img: Image.Image, method: str) -> Image.Image:
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    if method == "Gaussian Filter":
        out = cv2.GaussianBlur(arr, (5, 5), sigmaX=1.2)
    elif method == "Median Filter":
        out = cv2.medianBlur(arr, 5)
    else:
        out = arr
    return Image.fromarray(out, mode="RGB")


def pil_to_png_bytes(pil_img: Image.Image) -> bytes:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="U-Net Image Denoiser",
        page_icon="✨",
        layout="wide",
    )

    st.title("Otomatisasi Peningkatan Kualitas Visual & Penghilangan Noise (U-Net)")
    st.caption(
        "Deep Learning Image Restoration berbasis U-Net (Encoder-Decoder + Skip Connections) "
        "dengan evaluasi metrik PSNR & SSIM."
    )

    with st.sidebar:
        st.header("Konfigurasi Model")
        ckpt_input = st.text_input("Path Checkpoint (.pth)", value=str(DEFAULT_CKPT))
        ckpt_exists = Path(ckpt_input).is_file()
        if ckpt_exists:
            st.success("Checkpoint ditemukan.")
        else:
            st.warning(
                "Checkpoint belum ditemukan. Jalankan `scripts/train.py` atau latih di Google Colab, "
                "lalu simpan `best_unet.pth` ke folder `checkpoints/`."
            )

        compare_classical = st.selectbox(
            "Bandingkan dengan Filter Konvensional",
            ["Tidak ada", "Gaussian Filter", "Median Filter"],
        )
        max_dim = st.slider(
            "Resize sisi terpanjang saat inferensi (px, 0 = ukuran asli)",
            min_value=0,
            max_value=1536,
            value=768,
            step=128,
        )

    col_up1, col_up2 = st.columns(2)
    with col_up1:
        uploaded_noisy = st.file_uploader(
            "Unggah Citra Noisy / Low-Light", type=["png", "jpg", "jpeg", "bmp"]
        )
    with col_up2:
        uploaded_gt = st.file_uploader(
            "(Opsional) Unggah Ground Truth untuk hitung PSNR & SSIM",
            type=["png", "jpg", "jpeg", "bmp"],
        )

    sample_files = sorted(SAMPLE_TEST_DIR.glob("*.png")) if SAMPLE_TEST_DIR.is_dir() else []
    use_sample = False
    if uploaded_noisy is None and sample_files:
        use_sample = st.checkbox("Gunakan contoh citra dari `data/processed/test`", value=True)
        if use_sample:
            selected_name = st.selectbox("Pilih patch uji:", [p.name for p in sample_files[:20]])
            noisy_img = Image.open(SAMPLE_TEST_DIR / selected_name).convert("RGB")
            gt_candidate = SAMPLE_GT_DIR / selected_name
            gt_img = Image.open(gt_candidate).convert("RGB") if gt_candidate.is_file() else None
        else:
            noisy_img = None
            gt_img = None
    elif uploaded_noisy is not None:
        noisy_img = Image.open(uploaded_noisy).convert("RGB")
        gt_img = Image.open(uploaded_gt).convert("RGB") if uploaded_gt is not None else None
    else:
        st.info("Silakan unggah citra noisy terlebih dahulu untuk memulai proses denoising.")
        return

    if noisy_img is None:
        st.info("Silakan unggah citra noisy atau aktifkan contoh citra uji.")
        return

    if max_dim > 0 and max(noisy_img.size) > max_dim:
        noisy_img.thumbnail((max_dim, max_dim), Image.BICUBIC)
        if gt_img is not None:
            gt_img = gt_img.resize(noisy_img.size, Image.BICUBIC)

    if not ckpt_exists:
        st.image(noisy_img, caption="Citra Noisy Input", width="stretch")
        return

    model, ckpt, device = load_unet_model(ckpt_input)
    st.sidebar.info(
        f"Device: `{device}` | Epoch: `{ckpt.get('epoch', '-')}` | "
        f"Best Val PSNR: `{ckpt.get('val_psnr', 0.0):.2f} dB`"
    )

    noisy_t = pil_to_tensor(noisy_img).unsqueeze(0).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        pred_t = denoise_tensor_padded(model, noisy_t)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    denoised_img = tensor_to_pil(pred_t)

    classical_img = (
        apply_classical_baseline(noisy_img, compare_classical)
        if compare_classical != "Tidak ada"
        else None
    )

    cols = st.columns(3 if classical_img is not None else 2)
    with cols[0]:
        st.subheader("Before (Citra Noisy)")
        st.image(noisy_img, width="stretch")
    if classical_img is not None:
        with cols[1]:
            st.subheader(compare_classical)
            st.image(classical_img, width="stretch")
        out_col = cols[2]
    else:
        out_col = cols[1]

    with out_col:
        st.subheader("After (U-Net Denoised)")
        st.image(denoised_img, width="stretch")
        st.download_button(
            "Download Hasil Bersih (.png)",
            data=pil_to_png_bytes(denoised_img),
            file_name="denoised_unet.png",
            mime="image/png",
        )

    st.caption(f"Waktu inferensi U-Net: {elapsed_ms:.1f} ms | Resolusi: {noisy_img.size[0]}x{noisy_img.size[1]} px")

    if gt_img is not None:
        gt_resized = gt_img.resize(noisy_img.size, Image.BICUBIC)
        gt_t = pil_to_tensor(gt_resized).unsqueeze(0).to(device)
        psnr_before = compute_psnr(noisy_t, gt_t)
        ssim_before = compute_ssim(noisy_t, gt_t)
        psnr_after = compute_psnr(pred_t, gt_t)
        ssim_after = compute_ssim(pred_t, gt_t)

        st.subheader("Evaluasi Kuantitatif (vs Ground Truth)")
        m1, m2, m3 = st.columns(3)
        m1.metric("PSNR (U-Net)", f"{psnr_after:.2f} dB", f"{psnr_after - psnr_before:+.2f} dB vs Noisy")
        m2.metric("SSIM (U-Net)", f"{ssim_after:.4f}", f"{ssim_after - ssim_before:+.4f} vs Noisy")
        if classical_img is not None:
            cl_t = pil_to_tensor(classical_img).unsqueeze(0).to(device)
            psnr_cl = compute_psnr(cl_t, gt_t)
            ssim_cl = compute_ssim(cl_t, gt_t)
            m3.metric(f"{compare_classical}", f"{psnr_cl:.2f} dB", f"SSIM {ssim_cl:.4f}")
        else:
            m3.metric("Baseline Noisy", f"{psnr_before:.2f} dB", f"SSIM {ssim_before:.4f}")


if __name__ == "__main__":
    main()
