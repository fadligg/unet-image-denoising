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
CURVES_IMG = Path("checkpoints/training_curves.png")
EVAL_GRID_IMG = Path("outputs/evaluation/before_after_grid.png")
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


def render_demo_tab(
    ckpt_input: str,
    ckpt_exists: bool,
    compare_classical: str,
    max_dim: int,
) -> None:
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

    model, _, device = load_unet_model(ckpt_input)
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

    st.caption(
        f"Waktu inferensi U-Net: {elapsed_ms:.1f} ms | Resolusi: {noisy_img.size[0]}x{noisy_img.size[1]} px"
    )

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


def render_architecture_tab() -> None:
    st.subheader("Arsitektur UNetDenoiser")
    st.markdown(
        "Model menggunakan arsitektur **U-Net (Encoder-Decoder + Skip Connections)** dengan "
        "**Residual Learning** (`output = clamp(input + residual, 0, 1)`) dan total sekitar "
        "**31 juta parameter**."
    )

    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.code(
            """Input RGB (3 x H x W)
  │  [Reflection Pad ke kelipatan 16 saat inferensi]
  ▼
Encoder 1 : DoubleConv (3 -> 64)    + MaxPool2d(2) ──┐ skip 1
Encoder 2 : DoubleConv (64 -> 128)  + MaxPool2d(2) ──┼──┐ skip 2
Encoder 3 : DoubleConv (128 -> 256) + MaxPool2d(2) ──┼──┼──┐ skip 3
Encoder 4 : DoubleConv (256 -> 512) + MaxPool2d(2) ──┼──┼──┼──┐ skip 4
  ▼                                                  │  │  │  │
Bottleneck: DoubleConv (512 -> 1024)                 │  │  │  │
  ▼                                                  │  │  │  │
Decoder 4 : ConvTranspose2d + cat(skip 4) + DoubleConv(512) ◄─┘
Decoder 3 : ConvTranspose2d + cat(skip 3) + DoubleConv(256) ◄─┘
Decoder 2 : ConvTranspose2d + cat(skip 2) + DoubleConv(128) ◄─┘
Decoder 1 : ConvTranspose2d + cat(skip 1) + DoubleConv(64)  ◄─┘
  ▼
Head      : Conv2d 1x1 (64 -> 3, zero-init)
  ▼
Residual  : clamp(Input + Prediksi Residual, 0.0, 1.0)""",
            language="text",
        )
    with col_b:
        st.markdown("**Konfigurasi Training (Google Colab T4)**")
        st.markdown(
            """
- **Dataset:** SIDD-CC sRGB (80 scene)
- **Split (scene-level):** 70% Train (1.400 patch) / 15% Val (300 patch) / 15% Test (300 patch)
- **Ukuran Patch:** `256 x 256` px
- **Augmentasi:** Flip horizontal/vertikal & rotasi 90°/180°/270° sinkron
- **Loss Function:** `0.85 * L1 + 0.15 * SSIMLoss` (FP32)
- **Optimizer:** `AdamW` (`lr=2e-4`, `weight_decay=1e-4`)
- **Scheduler:** `CosineAnnealingLR` (30 epoch, `batch_size=16`)
- **Best Val PSNR:** `37.67 dB` (Epoch 27)
            """
        )

    st.subheader("Hasil Evaluasi pada 300 Test Patch SIDD-CC")
    eval_rows = [
        {"Metode": "Noisy Input (Baseline)", "PSNR (dB)": 32.07, "SSIM": 0.7032, "Selisih PSNR": "-"},
        {"Metode": "Gaussian Filter (5x5)", "PSNR (dB)": 36.88, "SSIM": 0.9001, "Selisih PSNR": "+4.81 dB"},
        {"Metode": "Median Filter (5x5)", "PSNR (dB)": 37.71, "SSIM": 0.9229, "Selisih PSNR": "+5.65 dB"},
        {"Metode": "U-Net (Ours, Epoch 27)", "PSNR (dB)": 41.68, "SSIM": 0.9715, "Selisih PSNR": "+9.61 dB"},
    ]
    st.table(eval_rows)

    if CURVES_IMG.is_file():
        st.subheader("Kurva Training & Validasi (30 Epoch)")
        st.image(str(CURVES_IMG), width="stretch")

    if EVAL_GRID_IMG.is_file():
        st.subheader("Contoh Perbandingan Visual (Test Split)")
        st.image(str(EVAL_GRID_IMG), width="stretch")


def render_team_tab() -> None:
    st.subheader("Tim Pengembang Proyek")
    st.markdown(
        "**Mata Kuliah:** Deep Learning (TA 2026/2027)  \n"
        "**Judul Proyek:** Otomatisasi Peningkatan Kualitas Visual dan Penghilangan Noise Berbasis Deep Learning (U-Net)  \n"
        "**Repository GitHub:** https://github.com/fadligg/unet-image-denoising"
    )

    members = [
        (
            "Agung Permana",
            "Arsitektur Model & Pipeline Inti",
            "Perancangan arsitektur U-Net residual learning (`src/model.py`), modul dataset (`src/dataset.py`), dan koordinasi proyek.",
        ),
        (
            "Hasbi",
            "Strategi Dataset & Training Pipeline",
            "Ekstraksi patch SIDD 256x256, scene-level split anti-leakage (`prepare_sidd_patches.py`), dan konfigurasi training Colab GPU T4.",
        ),
        (
            "Dhowi",
            "Evaluasi & Analisis Eksperimen",
            "Pengujian kuantitatif PSNR/SSIM (`evaluate.py`), benchmarking vs Gaussian/Median Filter, dan analisis performa visual.",
        ),
        (
            "Fauzi",
            "Deployment & Aplikasi Web Streamlit",
            "Pengembangan antarmuka interaktif Streamlit (`app.py`), integrasi inferensi padding otomatis, serta publikasi aplikasi.",
        ),
    ]

    cols = st.columns(2)
    for idx, (name, role, desc) in enumerate(members):
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"### {name}")
                st.caption(role)
                st.write(desc)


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
            _, ckpt, device = load_unet_model(ckpt_input)
            st.info(
                f"Device: `{device}` | Epoch: `{ckpt.get('epoch', '-')}` | "
                f"Best Val PSNR: `{ckpt.get('val_psnr', 0.0):.2f} dB`"
            )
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

    tab_demo, tab_arch, tab_team = st.tabs(
        ["✨ Demo Denoising", "🧠 Arsitektur & Hasil", "👥 Tim"]
    )
    with tab_demo:
        render_demo_tab(ckpt_input, ckpt_exists, compare_classical, max_dim)
    with tab_arch:
        render_architecture_tab()
    with tab_team:
        render_team_tab()


if __name__ == "__main__":
    main()
