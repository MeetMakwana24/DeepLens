# DeepLens — Deepfake & Image Tampering Forensic Pipeline

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/framework-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/backend-PyTorch-EE4C2C.svg)](https://pytorch.org/)
[![License MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)

**DeepLens** is a multi-stage image forensics pipeline and Streamlit dashboard that determines whether an image is a genuine photograph or has been artificially generated or manipulated — using GANs, Diffusion Models, inpainting, or localized edits.

Rather than relying on a single black-box model, DeepLens combines **neural network classification** with **7 parallel physical, geometric, and statistical forensic analyzers**. Signals are fused by a content-aware engine, calibrated for confidence, and mapped to source attribution (provenance) and specific generator fingerprints.

---

## Features

- **Dual-Model ViT/SigLIP Ensemble** — Vision Transformer checkpoints analyze global semantic features and high-level AI-generation artifacts.
- **7 Parallel Forensic Analyzers**:
  - **FFT Spectral** — Detects GAN periodic grids, diffusion spectral flatness, and high-frequency energy ratios.
  - **Noise (PRNU/VAE)** — Correlates Photo Response Non-Uniformity patterns and checks for VAE grid stride anomalies.
  - **Error Level Analysis (ELA)** — Re-compresses JPEGs to surface localized compression mismatches from copy-paste edits or inpainting.
  - **Face Consistency** — Checks asymmetry, boundary gradients, and iris noise on detected faces.
  - **CFA** — Analyzes Color Filter Array interpolation patterns; synthetic images lack physical sensor footprints.
  - **Metadata** — Parses EXIF, XMP, and MakerNotes keywords via `ExifTool`.
  - **Patch** — Measures sub-patch uniformity to catch hyper-uniform regions typical of diffusion generators.
- **Content-Aware Fusion Engine** — Dynamically adjusts module weights based on image type (portrait, screenshot, low-quality, upscaled).
- **Provenance & Model Fingerprinting** — Soft-votes across 9 signals to attribute images to `Real Camera`, `Diffusion`, `GAN`, or `Edited`, and identifies the specific model family (Stable Diffusion, Midjourney, DALL-E, Gemini, Flux, StyleGAN, etc.).
- **Explainability Heatmaps** — Blends ViT Attention Rollouts with input gradient maps to highlight regions that triggered the detector.
- **Batch Benchmarking Suite** — Evaluate pipeline performance in the Streamlit UI with ROC curves, PR curves, confusion matrices, and calibration plots on your own labeled datasets.
- **PDF Forensic Reports** — Compile the verdict, provenance profile, module scores, and heatmaps into a downloadable PDF.

---

## Installation

### Prerequisites

- **Python 3.9–3.11**
- **ExifTool** (highly recommended for full metadata extraction):
  - **Windows**: Download from [exiftool.org](https://exiftool.org/), rename to `exiftool.exe`, and add to your system PATH.
  - **macOS**: `brew install exiftool`
  - **Linux**: `sudo apt-get install exiftool`

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/MeetMakwana24/DeepLens.git
cd DeepLens

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

## Running the App

```bash
streamlit run app.py
```

Opens the dashboard at `http://localhost:8501`.

### UI Walkthrough

**Forensic Scanner (sidebar)** — Upload an image (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`). The pipeline runs automatically and displays:

| Output | Description |
|---|---|
| Verdict Badge | `REAL`, `SUSPICIOUS`, or `FAKE / AI-GENERATED` |
| AI Probability | Final calibrated confidence score |
| Provenance | Suspected origin with voting breakdown (Camera / Diffusion / GAN / Edited) |
| Model Fingerprint | Estimated generator family (e.g., Stable Diffusion, Midjourney, Flux) |
| Explainability Heatmap | Spatial visualization of regions that contributed to the verdict |
| Detailed Tabs | Per-module scores, spectrum images, ELA grids, raw metadata, fusion details |
| PDF Export | Downloadable forensic audit report |

**Performance Metrics (sidebar option)** — Point the app to a labeled validation set:

```
Dataset/test/
├── real/
└── fake/
```

Set your sample size, click **Run Benchmark**, and view ROC curves, PR curves, confusion matrices, and reliability diagrams.

---

## Fusion Module Weights

Default calibration weights used by the `ScoreFusionEngine`. These are dynamically adjusted by the `ImageTypeClassifier` (e.g., CFA weight is reduced for screenshots; Face Consistency is boosted for portrait crops).

| Module | Default Weight | Primary Role |
|:---|:---:|:---|
| Deep Model (ViT) | 0.45 | Semantic AI-generation signatures |
| FFT Spectral | 0.12 | GAN grid artifacts and diffusion frequency smoothing |
| Noise (PRNU/VAE) | 0.10 | Camera sensor fingerprints and VAE reconstruction strides |
| Face Consistency | 0.10 | Facial texture and boundary asymmetry |
| Compression (ELA) | 0.08 | JPEG inconsistencies indicating localized edits |
| CFA Analysis | 0.08 | Physical sensor Color Filter Array pattern verification |
| Patch Analysis | 0.04 | Statistical uniformity across image sub-patches |
| Metadata | 0.03 | Software names, prompt strings, or model tags in EXIF/XMP |

---

## Provenance & Fingerprinting

### Provenance signals

| Label | Triggered by |
|---|---|
| `real_camera` | Valid EXIF headers, camera make/model, natural CFA patterns, organic FFT power curves |
| `diffusion` | Flat high-frequency spectral falloff, high patch uniformity, diffusion metadata tags |
| `gan` | Periodic grid spikes in the 2D FFT plane, GAN-related metadata |
| `edited` | Localized ELA peaks, anomalous patch variance, high spatial gradient maps |

### Supported model families

Stable Diffusion (SD / SDXL / SD3), Midjourney, DALL-E (ChatGPT), Google Gemini / Imagen, Adobe Firefly, Flux, Leonardo AI, RunwayML, StyleGAN, BigGAN.

---

## Glossary

| Term | Definition |
|---|---|
| CFA | Color Filter Array — hardware pixel interpolation layout on camera sensors |
| ELA | Error Level Analysis — JPEG re-compression inspection for localized edits |
| EXIF | Exchangeable Image File Format — embedded camera metadata |
| FFT | Fast Fourier Transform — converts image space to frequency domain |
| GAN | Generative Adversarial Network |
| PRNU | Photo Response Non-Uniformity — unique sensor noise fingerprint per camera |
| VAE | Variational Autoencoder — image synthesis/decoder that introduces grid artifacts |
| ViT | Vision Transformer |

---

## Contributing

Contributions are welcome. Please open an issue before submitting a pull request for significant changes.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## License

This project is licensed under the [MIT License](LICENSE).
