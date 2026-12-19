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


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1220px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0b2545 0%, #134074 52%, #1e6091 100%);
            border-radius: 16px;
            padding: 1.5rem 1.8rem;
            color: #ffffff;
            margin-bottom: 1.15rem;
            box-shadow: 0 10px 26px rgba(11, 37, 69, 0.22);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.65rem;
        }
        .hero-badge {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.24);
            color: #f8fafc;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            line-height: 1.25;
            margin: 0 0 0.35rem 0;
            color: #ffffff;
        }
        .hero-subtitle {
            font-size: 0.94rem;
            color: rgba(241, 245, 249, 0.9);
            margin: 0;
            line-height: 1.45;
        }
        .kpi-card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-left: 4px solid #1e6091;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.5rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            opacity: 0.78;
            margin-bottom: 0.15rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            font-weight: 600;
        }
        .kpi-value {
            font-size: 1.35rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #10b981;
            font-weight: 600;
            margin-top: 0.15rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: var(--secondary-background-color);
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.2);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.45rem 1rem;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background: #134074 !important;
            color: #ffffff !important;
        }
        .team-header {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            margin-bottom: 0.55rem;
        }
        .avatar-circle {
            width: 44px;
            height: 44px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.95rem;
            color: #ffffff;
            flex-shrink: 0;
        }
        .role-pill {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            background: rgba(30, 96, 145, 0.15);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.25);
        }
        .col-pill {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.35rem;
        }
        .pill-noisy { background: rgba(239, 68, 68, 0.14); color: #f87171; }
        .pill-classic { background: rgba(245, 158, 11, 0.14); color: #fbbf24; }
        .pill-unet { background: rgba(16, 185, 129, 0.14); color: #34d399; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badges">
                <span class="hero-badge">PyTorch U-Net (31M Params)</span>
                <span class="hero-badge">Dataset SIDD-CC sRGB</span>
                <span class="hero-badge">Test PSNR 41.68 dB • SSIM 0.9715</span>
            </div>
            <div class="hero-title">Otomatisasi Peningkatan Kualitas Visual &amp; Penghilangan Noise</div>
            <p class="hero-subtitle">
                Restorasi citra digital berbasis arsitektur U-Net (Encoder-Decoder, Skip Connections &amp; Residual Learning)
                dengan perbandingan langsung terhadap filter konvensional serta evaluasi kuantitatif PSNR &amp; SSIM.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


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
    with st.container(border=True):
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
        st.info(
            "Silakan unggah citra noisy (PNG / JPG / BMP) pada kotak di kiri untuk memulai proses denoising. "
            "Anda juga dapat mengunggah Ground Truth (opsional) di kanan untuk melihat perhitungan PSNR & SSIM."
        )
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
        with st.container(border=True):
            st.markdown('<span class="col-pill pill-noisy">INPUT</span>', unsafe_allow_html=True)
            st.subheader("Before (Citra Noisy)")
            st.image(noisy_img, width="stretch")
    if classical_img is not None:
        with cols[1]:
            with st.container(border=True):
                st.markdown('<span class="col-pill pill-classic">PEMBANDING</span>', unsafe_allow_html=True)
                st.subheader(compare_classical)
                st.image(classical_img, width="stretch")
        out_col = cols[2]
    else:
        out_col = cols[1]

    with out_col:
        with st.container(border=True):
            st.markdown('<span class="col-pill pill-unet">DEEP LEARNING</span>', unsafe_allow_html=True)
            st.subheader("After (U-Net Denoised)")
            st.image(denoised_img, width="stretch")
            st.download_button(
                "Download Hasil Bersih (.png)",
                data=pil_to_png_bytes(denoised_img),
                file_name="denoised_unet.png",
                mime="image/png",
                type="primary",
                width="stretch",
            )

    st.caption(
        f"Waktu inferensi U-Net: **{elapsed_ms:.1f} ms** | Resolusi proses: **{noisy_img.size[0]} x {noisy_img.size[1]} px**"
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
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Parameter U-Net", "~31 Juta", "Encoder 64->512 + Bottleneck 1024")
    with k2:
        render_kpi_card("Best Val PSNR", "37.67 dB", "Tercapai di Epoch 27 / 30")
    with k3:
        render_kpi_card("Test PSNR (300 Patch)", "41.68 dB", "+9.61 dB vs Noisy Input")
    with k4:
        render_kpi_card("Test SSIM (300 Patch)", "0.9715", "+0.2683 vs Noisy Input")

    st.subheader("Alur Arsitektur UNetDenoiser")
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
        with st.container(border=True):
            st.markdown("**Konfigurasi Training (Google Colab Tesla T4)**")
            st.markdown(
                """
- **Dataset:** SIDD-CC sRGB (80 scene)
- **Scene-Level Split:** 70% Train (1.400) / 15% Val (300) / 15% Test (300)
- **Patch Size:** `256 x 256` px
- **Augmentasi:** Flip H/V & Rotasi 90°/180°/270° sinkron
- **Loss Function:** `0.85 * L1 + 0.15 * SSIMLoss` (FP32)
- **Optimizer:** `AdamW` (`lr=2e-4`, `weight_decay=1e-4`)
- **Scheduler:** `CosineAnnealingLR` (30 epoch, `batch_size=16`)
                """
            )

    st.subheader("Benchmark Kuantitatif (300 Test Patch SIDD-CC)")
    eval_rows = [
        {"Metode": "Noisy Input (Baseline)", "PSNR (dB)": 32.07, "SSIM": 0.7032, "Selisih PSNR": "-"},
        {"Metode": "Gaussian Filter (5x5)", "PSNR (dB)": 36.88, "SSIM": 0.9001, "Selisih PSNR": "+4.81 dB"},
        {"Metode": "Median Filter (5x5)", "PSNR (dB)": 37.71, "SSIM": 0.9229, "Selisih PSNR": "+5.65 dB"},
        {"Metode": "U-Net (Ours, Epoch 27)", "PSNR (dB)": 41.68, "SSIM": 0.9715, "Selisih PSNR": "+9.61 dB"},
    ]
    st.table(eval_rows)

    if CURVES_IMG.is_file():
        with st.container(border=True):
            st.subheader("Kurva Training & Validasi (30 Epoch)")
            st.image(str(CURVES_IMG), width="stretch")

    if EVAL_GRID_IMG.is_file():
        with st.container(border=True):
            st.subheader("Contoh Perbandingan Visual (Test Split)")
            st.image(str(EVAL_GRID_IMG), width="stretch")


def render_team_tab() -> None:
    with st.container(border=True):
        st.markdown(
            """
**Mata Kuliah:** Deep Learning — TA 2026/2027  
**Judul Proyek:** Otomatisasi Peningkatan Kualitas Visual dan Penghilangan Noise Berbasis Deep Learning (U-Net)  
**Repository GitHub:** https://github.com/fadligg/unet-image-denoising
            """
        )

    members = [
        (
            "AP",
            "#1d4ed8",
            "Agung Permana",
            "Arsitektur Model & Pipeline Inti",
            "Perancangan arsitektur U-Net residual learning (`src/model.py`), modul dataset (`src/dataset.py`), dan koordinasi proyek.",
        ),
        (
            "HS",
            "#0f766e",
            "Hasbi",
            "Strategi Dataset & Training Pipeline",
            "Ekstraksi patch SIDD 256x256, scene-level split anti-leakage (`prepare_sidd_patches.py`), dan konfigurasi training Colab GPU T4.",
        ),
        (
            "DW",
            "#7c3aed",
            "Dhowi",
            "Evaluasi & Analisis Eksperimen",
            "Pengujian kuantitatif PSNR/SSIM (`evaluate.py`), benchmarking vs Gaussian/Median Filter, dan analisis performa visual.",
        ),
        (
            "FZ",
            "#b45309",
            "Fauzi",
            "Deployment & Aplikasi Web Streamlit",
            "Pengembangan antarmuka interaktif Streamlit (`app.py`), integrasi inferensi padding otomatis, serta publikasi aplikasi.",
        ),
    ]

    cols = st.columns(2)
    for idx, (initials, color, name, role, desc) in enumerate(members):
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="team-header">
                        <div class="avatar-circle" style="background:{color};">{initials}</div>
                        <div>
                            <div style="font-size:1.1rem;font-weight:700;line-height:1.2;">{name}</div>
                            <span class="role-pill">{role}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.write(desc)


def main() -> None:
    st.set_page_config(
        page_title="U-Net Image Denoiser",
        page_icon="✨",
        layout="wide",
    )
    inject_custom_css()
    render_hero()

    with st.sidebar:
        st.header("Konfigurasi Model")
        ckpt_input = st.text_input("Path Checkpoint (.pth)", value=str(DEFAULT_CKPT))
        ckpt_exists = Path(ckpt_input).is_file()
        if ckpt_exists:
            st.success("Checkpoint siap digunakan.")
            _, ckpt, device = load_unet_model(ckpt_input)
            st.info(
                f"Device: `{device}`  \nEpoch terbaik: `{ckpt.get('epoch', '-')}`  \n"
                f"Val PSNR: `{ckpt.get('val_psnr', 0.0):.2f} dB`"
            )
        else:
            st.warning(
                "Checkpoint belum ditemukan. Jalankan `scripts/train.py` atau latih di Google Colab, "
                "lalu simpan `best_unet.pth` ke folder `checkpoints/`."
            )

        st.divider()
        compare_classical = st.selectbox(
            "Bandingkan dengan Filter Konvensional",
            ["Gaussian Filter", "Median Filter", "Tidak ada"],
        )
        max_dim = st.slider(
            "Resize sisi terpanjang saat inferensi (px, 0 = ukuran asli)",
            min_value=0,
            max_value=1536,
            value=768,
            step=128,
        )
        with st.expander("Panduan Demo Cepat"):
            st.markdown(
                "1. Unggah foto noisy (PNG/JPG/BMP).\n"
                "2. Pilih filter pembanding di atas.\n"
                "3. (Opsional) Unggah Ground Truth untuk hitung PSNR & SSIM.\n"
                "4. Klik **Download Hasil Bersih (.png)**."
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
