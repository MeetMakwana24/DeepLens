# Image Tampering Detection — Project Infrastructure

## Overview

A **Streamlit** web application that accepts image uploads and runs them through a multi-stage AI-detection forensic pipeline.
The application focuses on **Deepfake & AI Image Detection**, identifying whether an image is a real photograph or has been artificially generated or manipulated using deep learning techniques.

Each forensic module independently produces a `confidence_score` (0–1) and a spatial heatmap. A fusion engine combines all signals into a single **fused score** and a **fused heatmap**. A post-fusion calibration and explainability layer refine the score further. Results are presented in the UI and exported to a PDF report.

---

## Directory Structure

```
DeepfakeDetection/
├── app.py                        # Streamlit UI entry-point
├── visualize_attention.py        # Standalone attention-rollout visualizer
├── requirements.txt              # Python dependencies
└── src/
    ├── __init__.py
    ├── pipeline.py               # ForensicsPipeline — top-level orchestrator
    ├── fusion.py                 # ScoreFusionEngine + ModuleCalibrator + ImageTypeClassifier
    ├── provenance.py             # ProvenanceClassifier (source attribution)
    ├── model_fingerprint.py      # ModelFingerprinter (specific AI model ID)
    ├── report.py                 # ForensicReportGenerator (Markdown + PDF)
    ├── benchmark.py              # BenchmarkRunner (batch evaluation & metrics)
    └── forensics/
        ├── __init__.py
        ├── deepfake.py           # DeepfakeAnalyzer (ViT classifier)
        ├── fft_spectral.py       # FFTSpectralAnalyzer (3-branch frequency analysis)
        ├── face_consistency.py   # FaceConsistencyAnalyzer (asymmetry & texture)
        ├── face_detection.py     # FaceDetector (MTCNN / MediaPipe / Haar fallback)
        ├── noise.py              # NoiseAnalyzer (PRNU + VAE grid + diffusion detectors)
        ├── cfa.py                # CFAAnalyzer (Color Filter Array interpolation)
        ├── ela.py                # ELAAnalyzer (Error Level Analysis)
        ├── metadata.py           # MetadataAnalyzer (EXIF, XMP, AI fingerprints)
        ├── patch_analysis.py     # PatchAnalysisAnalyzer (localized uniformity)
        ├── attention_rollout.py  # AttentionRollout (ViT explainability heatmaps)
        └── heatmap_utils.py      # Shared heatmap normalization & colorization utilities
```

---

## Component Descriptions

| Component | Class | Role |
|---|---|---|
| `app.py` | — | Streamlit UI: file upload, per-module progress, results cards, heatmap display, PDF download |
| `src/pipeline.py` | `ForensicsPipeline` | Top-level orchestrator: image normalization → parallel module execution → fusion → calibration → explainability → provenance |
| `src/pipeline.py` | `ConfidenceCalibrator` | Post-fusion calibration: adjusts anchored score using module agreement, AI-support boost, and metadata/patch shifts |
| `src/pipeline.py` | `ExplainabilityEngine` | Builds top-contributor evidence lines from fusion contributions for report display |
| `src/fusion.py` | `ScoreFusionEngine` | Adaptive weighted fusion of all module scores; content-aware weight adjustment; heatmap blending |
| `src/fusion.py` | `ModuleCalibrator` | Per-module score calibration (slope + bias correction) to align heuristic modules with the DL model |
| `src/fusion.py` | `ImageTypeClassifier` | Classifies image as portrait / screenshot / low-quality / upscaled to enable adaptive fusion thresholds |
| `src/provenance.py` | `ProvenanceClassifier` | 9-signal soft-vote classifier assigning one of: Real Camera, Diffusion, GAN, Edited, Unknown |
| `src/model_fingerprint.py` | `ModelFingerprinter` | Identifies the specific AI model family (Midjourney, DALL-E, Flux, SDXL, StyleGAN, etc.) from 6 signal families |
| `src/report.py` | `ForensicReportGenerator` | Produces Markdown + downloadable PDF with verdict, provenance, model fingerprint, calibration, and heatmaps |
| `src/benchmark.py` | `BenchmarkRunner` | Batch evaluation: runs the full pipeline on labelled datasets and computes accuracy, F1, AUC-ROC, confusion matrix |
| `src/forensics/deepfake.py` | `DeepfakeAnalyzer` | ViT/SigLIP-based binary classifier for AI-generated vs. real images; primary detection signal |
| `src/forensics/fft_spectral.py` | `FFTSpectralAnalyzer` | 3-branch FFT analysis: GAN periodic grid peaks, diffusion spectral flatness, HF energy ratio |
| `src/forensics/face_consistency.py` | `FaceConsistencyAnalyzer` | Left-right asymmetry, iris noise, boundary gradients on detected face crops; falls back to global texture |
| `src/forensics/face_detection.py` | `FaceDetector` | Shared face detector used by multiple modules; tries MTCNN → MediaPipe → Haar Cascade in order |
| `src/forensics/noise.py` | `NoiseAnalyzer` | Multi-signal noise engine: PRNU cross-correlation, VAE grid artifact detection (stride-8 / stride-16), gradient isotropy, Laplacian bimodality |
| `src/forensics/cfa.py` | `CFAAnalyzer` | CFA demosaicing pattern analysis; absence of sensor pattern is a strong AI-generation indicator |
| `src/forensics/ela.py` | `ELAAnalyzer` | Error Level Analysis via JPEG re-compression; localized ELA spikes indicate inpainting or copy-paste editing |
| `src/forensics/metadata.py` | `MetadataAnalyzer` | EXIF, MakerNotes, XMP extraction via exiftool; AI fingerprint keyword matching; camera make/model detection |
| `src/forensics/patch_analysis.py` | `PatchAnalysisAnalyzer` | Sub-patch uniformity and anomaly scoring; hyper-uniform patches are consistent with diffusion generation |
| `src/forensics/attention_rollout.py` | `AttentionRollout` | ViT attention rollout via forward hooks; generates spatial explainability heatmap showing decision regions |
| `src/forensics/heatmap_utils.py` | — | Shared utilities: robust percentile normalization, Gaussian blur, gamma shaping, Turbo/Magma colorization |

---

## Pipeline Stages

The `ForensicsPipeline.analyze()` method runs the following stages in sequence:

| # | Stage | Description |
|---|---|---|
| 1 | **Normalization** | EXIF orientation fix, RGB conversion, resize to max 2048px edge; creates both a JPEG (q=95) and PNG temp copy |
| 2 | **Metadata Analysis** | Runs on the original file (pre-normalization) to preserve EXIF/XMP byte headers |
| 3 | **Parallel Feature Extraction** | All 7 forensic modules run concurrently via `ThreadPoolExecutor` |
| 4 | **Image Type Classification** | `ImageTypeClassifier` classifies the image (portrait / screenshot / low-quality / upscaled) for adaptive weighting |
| 5 | **Score Fusion** | `ScoreFusionEngine` computes adaptive weights, calibrates per-module scores, blends heatmaps, computes agreement & uncertainty |
| 6 | **Confidence Calibration** | `ConfidenceCalibrator` adjusts the fused score using cross-module agreement and AI-support signals |
| 7 | **Explainability** | `ExplainabilityEngine` extracts top-3 contributing modules and generates evidence text |
| 8 | **Provenance Classification** | `ProvenanceClassifier` assigns a source label + runs `ModelFingerprinter` for AI-generated images |

---

## Module Weights (Fusion Engine)

> Weights reflect the **default** configuration. They are dynamically adjusted by `ImageTypeClassifier` context (portrait, screenshot, low-quality, etc.) and CFA reliability gating.

| Module | Default Weight | Role in Fusion |
|---|---|---|
| Deep Model (ViT) | **0.45** | Primary AI detector — anchor weight |
| FFT Spectral | 0.12 | FFT falloff is reliable AI discriminator |
| Noise (PRNU + VAE) | 0.10 | PRNU & VAE grid anomaly detection |
| Face Consistency | 0.10 | Effective for portrait-type images |
| Compression (ELA) | 0.08 | Uniform low-ELA is an AI signature |
| CFA Analysis | 0.08 | Sensor pattern absence; gated by reliability |
| Patch Analysis | 0.04 | Supporting evidence (patch uniformity) |
| Metadata | 0.03 | Weak signal; AI tools may strip metadata |

---

## Provenance Labels

The `ProvenanceClassifier` assigns one of five mutually exclusive labels using a 9-signal soft-vote system:

| Label | Icon | Trigger Signals |
|---|---|---|
| `real_camera` | 📷 | Camera EXIF make/model, CFA sensor present, low PRNU anomaly, natural FFT slope |
| `diffusion` | 🎨 | FFT flat falloff, low HF ratio, high patch uniformity, diffusion metadata keywords |
| `gan` | 🤖 | FFT periodic grid peaks, GAN metadata keywords |
| `edited` | ✂️ | Localized ELA spikes + high heatmap spatial variance |
| `unknown` | ❓ | Insufficient or conflicting evidence (winner vote < 30%) |

---

## AI Model Fingerprinting

When provenance is `diffusion` or `gan`, `ModelFingerprinter` identifies the specific model family using 6 signal families:

| Signal | Weight | Description |
|---|---|---|
| Metadata keywords | 0.60 | Highest confidence; matches software/XMP against known tool names |
| VAE grid stride | 0.30 | Stride-8 → SD/SDXL/Leonardo; stride-16 → Flux/SD3 |
| Image dimensions | 0.25 | Matches against each model's typical output resolutions (±8% tolerance) |
| Spectral profile | 0.20 | HF ratio + falloff slope + diffusion flatness per-model expected ranges |
| GAN mode | 0.40 | FFT periodic grid peaks → StyleGAN/BigGAN families |
| Patch hyper-uniformity | 0.12/0.08 | Very uniform patches → Midjourney / DALL-E |

**Supported model families:** Stable Diffusion, SDXL/SD3, Midjourney, DALL-E/ChatGPT, Google Gemini/Imagen, Adobe Firefly, Flux, Leonardo AI, RunwayML Gen, StyleGAN/BigGAN.

---

## Flowchart

```mermaid
flowchart TD
    A([🖼️ User Uploads Image]) --> B[Streamlit UI\napp.py]

    B --> N[Image Normalization\nExif fix · RGB · Resize ≤ 2048px\nJPEG + PNG temp copies]

    N --> META[MetadataAnalyzer\nOriginal file - EXIF / XMP]

    N --> E[Parallel Feature Extraction\nThreadPoolExecutor]
    E --> E1[DeepfakeAnalyzer\nViT / SigLIP]
    E --> E2[FFTSpectralAnalyzer\n3-branch: GAN · Diffusion · HF]
    E --> E3[FaceConsistencyAnalyzer\nMTCNN / MediaPipe / Haar]
    E --> E4[NoiseAnalyzer\nPRNU + VAE Grid + Isotropy]
    E --> E5[CFAAnalyzer\nSensor demosaicing pattern]
    E --> E6[ELAAnalyzer\nJPEG re-compression · JPEG copy]
    E --> E7[PatchAnalyzer\nUniformity · Anomaly ratio]

    META & E1 & E2 & E3 & E4 & E5 & E6 & E7 --> ITC[ImageTypeClassifier\nPortrait · Screenshot · LQ · Upscaled]
    ITC --> G[ScoreFusionEngine\nAdaptive weights · Heatmap blend\nAgreement · Uncertainty · CI]

    G --> CAL[ConfidenceCalibrator\nAgreement shift · AI-support boost]
    CAL --> EXP[ExplainabilityEngine\nTop-3 contributors · Evidence lines]

    EXP --> PC[ProvenanceClassifier\n9-signal soft-vote]
    PC --> MF[ModelFingerprinter\nSD · MJ · DALL-E · Flux · GAN…]

    MF --> RPT[ForensicReportGenerator\nMarkdown + PDF]
    MF --> UI[Streamlit UI Display\nVerdict · Heatmap · Provenance card]
```

---

## Data Flow Summary

```
Input Image
      │
      ├─▶ Normalization (JPEG + PNG copies)
      │         │
      │         ├─▶ MetadataAnalyzer (original file)
      │         └─▶ [7 modules in parallel] ──────────────────────────────┐
      │                                                                    │
      └─▶ ImageTypeClassifier ──▶ ScoreFusionEngine ──▶ ConfidenceCalibrator
                                                              │
                                                     ExplainabilityEngine
                                                              │
                                                    ProvenanceClassifier
                                                              │
                                                    ModelFingerprinter (if AI)
                                                              │
                                              UI Display & PDF Report
```

---

## Glossary / Abbreviations

| Abbreviation | Full Form | Context in Project |
|---|---|---|
| **AI** | Artificial Intelligence | General term for deep learning / synthetic generation models. |
| **CFA** | Color Filter Array | Sensor hardware grid; lack of CFA patterns indicates an AI-generated image. |
| **CI** | Confidence Interval | 95% CI around the fused score, computed by the fusion engine. |
| **DCT** | Discrete Cosine Transform | Frequency transform used in JPEG compression analysis (ELA). |
| **ELA** | Error Level Analysis | Technique to detect localized edits by re-compressing JPEGs. |
| **EXIF** | Exchangeable Image File Format | Standard for metadata tags embedded by hardware cameras or software. |
| **FFT** | Fast Fourier Transform | Mathematical method used to detect spectral anomalies and GAN grid artifacts. |
| **GAN** | Generative Adversarial Network | A class of AI models that often leaves periodic artifacts in the frequency domain. |
| **HF** | High Frequency | Upper spectral frequencies; diffusion models often lack HF energy (over-smoothing). |
| **JPEG** | Joint Photographic Experts Group | Common lossy image format; used in compression/ELA forensics. |
| **MTCNN** | Multi-Task Cascaded Convolutional Network | Deep learning face detector used as the primary face detection backend. |
| **PDF** | Portable Document Format | Format used for the generated final forensic reports. |
| **PRNU** | Photo Response Non-Uniformity | Unique sensor noise pattern; used in the Noise Analyzer to find inconsistencies. |
| **SD / SDXL** | Stable Diffusion / Stable Diffusion XL | Latent diffusion model families detectable via stride-8 VAE grid artifacts. |
| **UI** | User Interface | The Streamlit web frontend. |
| **VAE** | Variational Autoencoder | Decoder component of diffusion models; leaves characteristic grid artifacts. |
| **ViT** | Vision Transformer | The deep learning architecture used for the primary deepfake classification model. |
| **XMP** | Extensible Metadata Platform | Advanced metadata standard often used by AI tools to store generation prompts. |

---

## Key External Dependencies

| Library | Purpose |
|---|---|
| `streamlit` | Web UI framework |
| `opencv-python` (cv2) | Image processing, heatmap colormaps, resize, face detection (Haar fallback) |
| `Pillow` (PIL) | Image open/convert/save |
| `numpy`, `scipy` | Array math for heatmaps, correlations and score fusion |
| `torch`, `torchvision`, `transformers`, `timm`, `safetensors` | Deep learning models and inference for ViT |
| `facenet-pytorch` | MTCNN face detector (primary face detection backend) |
| `matplotlib` | Plotting for benchmark result charts |
| `scikit-learn` | ROC/AUC and precision-recall curve computation in the benchmark |
| `fpdf2` | PDF report generation |
| `exiftool` (external executable) | Extracts raw EXIF/XMP metadata (not a pip package; must be installed separately) |

---
