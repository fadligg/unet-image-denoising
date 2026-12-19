# Otomatisasi Peningkatan Kualitas Visual dan Penghilangan Noise Berbasis Deep Learning (U-Net)

Implementasi pipeline lengkap untuk restorasi dan denoising citra RGB berkualitas rendah menggunakan arsitektur **U-Net** (`64 -> 128 -> 256 -> 512` + bottleneck `1024` + skip connections) dengan **PyTorch**, dataset **SIDD**, evaluasi **PSNR & SSIM**, serta deployment **Streamlit**.

## Struktur Proyek

```text
agung/
├── app.py                        # Aplikasi web Streamlit (upload, denoise, bandingkan, download)
├── requirements.txt              # Dependensi Python
├── notebooks/
│   └── SIDD_UNet_Colab.ipynb     # Notebook training siap pakai di Google Colab GPU T4
├── scripts/
│   ├── prepare_sidd_patches.py   # Ekstraksi patch 256x256 & split scene-level train/val/test
│   ├── train.py                  # Training U-Net + simpan best_unet.pth + grafik training
│   └── evaluate.py               # Evaluasi PSNR/SSIM (U-Net vs Gaussian vs Median Filter)
└── src/
    ├── model.py                  # Arsitektur UNetDenoiser
    ├── dataset.py                # PairedImageDataset & augmentasi sinkron
    └── metrics.py                # Perhitungan PSNR, SSIM, dan SSIMLoss
```

## Quickstart Lokal (Smoke Test & Demo)

1. **Siapkan patch contoh (tanpa menunggu download GB):**
   ```bash
   python scripts/prepare_sidd_patches.py --generate-sample --out-dir data/processed
   ```
2. **Jalankan training singkat:**
   ```bash
   python scripts/train.py --data-dir data/processed --output-dir checkpoints --epochs 3 --batch-size 4 --num-workers 0
   ```
3. **Evaluasi metrik PSNR & SSIM vs filter konvensional:**
   ```bash
   python scripts/evaluate.py --data-dir data/processed --checkpoint checkpoints/best_unet.pth --output-dir outputs/evaluation
   ```
4. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```

## Penggunaan Dataset SIDD Asli

- **SIDD Small sRGB Only** (~6.6 GB) atau **SIDD Medium sRGB** (~12 GB) dari:
  - Halaman resmi SIDD: <https://abdokamel.github.io/sidd/>
  - Hugging Face: `MhdMohammadi/SIDD-CC`
  - Kaggle: `rajatgupta3d/smartphone-image-denoising-dataset-sidd`
- Ekstrak ke `data/raw/SIDD_Small_sRGB_Only/` lalu jalankan:
  ```bash
  python scripts/prepare_sidd_patches.py --raw-dir data/raw/SIDD_Small_sRGB_Only --out-dir data/processed --max-images 80 --max-patches-per-image 25
  ```
- Untuk training penuh dengan GPU gratis, upload project & gunakan `notebooks/SIDD_UNet_Colab.ipynb` di Google Colab (T4 GPU).
