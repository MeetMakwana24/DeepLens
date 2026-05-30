"""
FFT Spectral Analysis Module — Deepfake / AI-Image Detection.

AI-generated images (GANs, diffusion models) typically leave distinctive
fingerprints in the Fourier frequency domain:

  • Grid-like spectral peaks (from GAN upsampling / convolutional strides)
  • Abnormal spectral energy distribution vs. natural photographic roll-off
  • Checkerboard artefacts visible as cross/grid patterns in magnitude spectrum
  • Anomalously low or high high-frequency energy relative to low-frequency
  • Deviant frequency falloff exponent  (real images obey a 1/f² power law;
    AI images are too flat or kinked)
  • Mid-frequency bumps and plateaus (diffusion model denoising artefacts)
  • Irregular spectral curvature (non-monotonic decay from iterative generation)

Additions in this version
-------------------------
1. _radial_power_spectrum()
   Computes the mean squared magnitude in each integer-radius ring from the
   DC centre outward.  This is the foundational "curve" shared by all
   frequency-domain features.  Previously each feature recomputed distance
   maps independently; now they all consume a single pre-built profile.

2. _frequency_falloff()
   Fits log P(f) = α·log(f) + β to the radial profile via least-squares.
   Real photographs obey the 1/f^n power law (α ≈ −2 to −3).
   GAN/diffusion outputs are routinely flatter (α > −1.5) due to upsampling
   artefacts, or show a non-monotonic kink.  Both slope α and the fit
   residual (1−R²) are exposed as discriminative scalars.

3. _hf_energy_ratio() upgraded
   Now consumes the pre-built radial profile rather than recomputing a
   distance map.  Exposes the raw ratio value alongside the [0,1] score so
   the calling ensemble can use it as an independent feature.

4. Score fusion rebalanced
   falloff_score added at weight 0.25; existing weights rescaled so they
   still sum to 1.0.

5. Content-aware normalization
   Classifies images into scene types (portrait, landscape, indoor, textured)
   and adjusts thresholds and feature weights accordingly.

6. Diffusion-aware detection (UPDATED)
   Reduced reliance on grid peaks (GAN-specific only).
   Enhanced detection of non-periodic anomalies:
   - Mid-frequency bumps (diffusion denoising artefacts)
   - Flat plateaus (scheduler noise floor)
   - Irregular curvature (non-monotonic decay)
   - Spectral asymmetry (directional biases)
   Increased importance of curvature and multi-scale FFT features.
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, NamedTuple, List

try:
    from .heatmap_utils import finalize_heatmap
except ImportError:
    from heatmap_utils import finalize_heatmap

try:
    from .face_detection import FaceDetector
except ImportError:
    from face_detection import FaceDetector


class SceneContext(NamedTuple):
    """Context information about image scene type."""

    scene_type: str  # 'portrait', 'landscape', 'indoor', 'textured'
    edge_density: float
    color_variance: float
    face_likelihood: float
    hf_tolerance: float  # adjusted HF ratio tolerance
    slope_tolerance: float  # adjusted falloff slope tolerance
    grid_weight: float  # adjusted weight for grid detection
    hf_weight: float  # adjusted weight for HF ratio
    falloff_weight: float  # adjusted weight for falloff


class FFTSpectralAnalyzer:
    """
    Detects AI/GAN-generation artefacts via Fast Fourier Transform analysis.

    Heuristics
    ----------
    1. Grid-peak detection       — sharp periodic peaks from transposed-conv strides
    2. HF energy ratio           — high-freq / total energy vs. natural roll-off baseline
    3. Azimuthal uniformity      — directional spectral bias (GANs are often anisotropic)
    4. Checkerboard artefact     — stride-2 energy at Nyquist edges / corners
    5. Frequency falloff curve   — log-log slope α of radial power spectrum;
                                   real ≈ −2; GAN/diffusion often > −1.5
    """

    # ── Tunable thresholds ────────────────────────────────────────────────────
    _GRID_PEAK_THRESHOLD = 4.0  # Peak threshold sigma multiplier
    _MIN_GRID_PEAKS = 5  # Minimum peaks to flag GAN pattern
    # HF ratio: AI images (especially diffusion) are OVER-SMOOTHED → lower HF ratio.
    # We flag images that are too flat (too low HF) as suspicious.
    _HF_RATIO_REAL_MIN = 0.25  # Below this → over-smoothed, suspicious
    _HF_RATIO_REAL_MAX = 0.55  # Above this → over-sharpened or noise-injected

    # Falloff: natural images → α ≈ −2 to −3
    # AI images often have flatter slope (less negative): α > -1.5
    # AI images can also be over-sharpened (very steep): α < -3.2
    _FALLOFF_TOLERANCE = 0.25  # After Hann windowing, real images deviate < 0.25
    _FALLOFF_TOLERANCE_DIFFUSION = 0.20  # Tighter tolerance for diffusion path
    _FALLOFF_SLOPE_NATURAL = -2.4  # Central expectation for real images

    # Scene-type specific adjustments (base values, modified by _classify_scene)
    _SCENE_ADJUSTMENTS = {
        "portrait": {
            "hf_base": 0.28,
            "slope_base": -2.0,
            "grid_w": 0.15,
            "hf_w": 0.20,
            "falloff_w": 0.25,
        },
        "landscape": {
            "hf_base": 0.35,
            "slope_base": -2.4,
            "grid_w": 0.20,
            "hf_w": 0.20,
            "falloff_w": 0.25,
        },
        "indoor": {
            "hf_base": 0.30,
            "slope_base": -2.1,
            "grid_w": 0.20,
            "hf_w": 0.18,
            "falloff_w": 0.22,
        },
        "textured": {
            "hf_base": 0.42,
            "slope_base": -2.6,
            "grid_w": 0.15,
            "hf_w": 0.15,
            "falloff_w": 0.25,
        },
    }

    def __init__(self):
        self._face_detector = FaceDetector()
        self._face_detector_backend = self._face_detector.primary_backend

    # ══════════════════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════════════════

    def analyze(self, image_path: str) -> Dict[str, Any]:
        """
        Analyse an image for spectral artefacts.

        Returns
        -------
        dict
            confidence      : float [0, 1]  — fused suspicion score
            heatmap         : np.ndarray H×W float32 [0, 1]
            spectrum_image  : np.ndarray H×W uint8 BGR (log-magnitude spectrum)
            details         : str  — human-readable diagnostic
            hf_ratio        : float — raw HF/total energy ratio (not normalised)
            falloff_alpha   : float — log-log spectral slope α
            falloff_r2      : float — goodness of fit for the power-law model
            radial_profile  : np.ndarray (R,) float32 — mean power per radius ring
        """
        try:
            img = cv2.imread(image_path)
            if img is None:
                return self._error_result("Could not read image.")

            # Crop if too large to preserve high-frequency details
            h, w = img.shape[:2]
            max_size = 1024
            if h > max_size or w > max_size:
                crop_h = min(h, max_size)
                crop_w = min(w, max_size)
                start_h = (h - crop_h) // 2
                start_w = (w - crop_w) // 2
                img = img[start_h : start_h + crop_h, start_w : start_w + crop_w]

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

            # ── Content-aware scene classification ──────────────────────────
            scene_ctx = self._classify_scene(img, gray)

            # ── Image complexity for dynamic thresholds ─────────────────────
            complexity = self._image_complexity(gray)

            # Dynamic thresholds based on scene type only (simpler = more robust)
            hf_real_max = scene_ctx.hf_tolerance
            # Use scene-only expected slope to avoid absorbing the AI signal
            expected_alpha = self._expected_falloff_slope(gray, complexity, scene_ctx)

            # ── Core FFT ────────────────────────────────────────────────────
            spectrum, magnitude = self._compute_spectrum(gray)

            # ── Shared radial profile (computed ONCE, reused everywhere) ───
            radial_profile, r_max = self._radial_power_spectrum(magnitude)

            # ── Per-feature scores ──────────────────────────────────────────
            # RELIABLE signals (used in main fusion):
            grid_score, n_peaks = self._grid_peak_score(magnitude)
            checkerboard_score = self._checkerboard_score(magnitude, gray)
            falloff_score, alpha, r2 = self._frequency_falloff(
                radial_profile, expected_alpha
            )
            azimuth_score = self._azimuthal_variance_score(magnitude)
            # HF ratio (secondary, two-sided: flags over-smoothed OR over-sharpened)
            hf_score, hf_ratio = self._hf_energy_ratio(
                radial_profile, r_max, hf_real_max, self._HF_RATIO_REAL_MIN
            )

            # ── Diffusion sub-detectors (activated) ────────────────────────────
            diffusion_flatness = self._diffusion_flatness_score(radial_profile)
            spectral_asymmetry = self._spectral_asymmetry_score(radial_profile)
            multi_scale_fft = self._multi_scale_fft_score(gray)

            # ── New sub-detectors ─────────────────────────────────────
            band_ratio_score = self._band_energy_ratio_score(radial_profile)
            piecewise_score, alpha_low, alpha_high = self._piecewise_slope_score(
                radial_profile, expected_alpha
            )
            phase_coherence = self._phase_coherence_score(spectrum)

            # Composite for diffusion detection (used as trigger in 3-branch fusion).
            # Each sub-signal must exceed a MINIMUM before contributing to the
            # composite.  This prevents many small, noise-level scores from
            # summing above the trigger threshold on perfectly normal images.
            _gated_flatness  = diffusion_flatness  if diffusion_flatness  > 0.25 else 0.0
            _gated_asymmetry = spectral_asymmetry  if spectral_asymmetry  > 0.20 else 0.0
            _gated_ms_fft    = multi_scale_fft     if multi_scale_fft     > 0.25 else 0.0
            _gated_band      = band_ratio_score    if band_ratio_score    > 0.20 else 0.0
            _gated_phase     = phase_coherence     if phase_coherence     > 0.25 else 0.0

            diffusion_composite = (
                0.30 * _gated_flatness
                + 0.25 * _gated_asymmetry
                + 0.20 * _gated_ms_fft
                + 0.15 * _gated_band
                + 0.10 * _gated_phase
            )

            # ── 3-branch Score fusion ────────────────────────────────────
            # Branch 1: GAN — requires strong periodic grid evidence
            # Branch 2: Diffusion — requires STRONG composite + falloff corroboration
            # Branch 3: Natural/Unknown — conservative fallback
            #
            # Diffusion trigger raised to 0.55 AND requires falloff_score > 0.30
            # as corroboration.  This prevents real images with a few noisy
            # sub-signals from tripping the diffusion branch.

            is_gan_trigger = grid_score > 0.60 and n_peaks >= 6
            is_diffusion_trigger = (
                diffusion_composite > 0.55
                and grid_score < 0.35
                and falloff_score > 0.30
            )

            if is_gan_trigger:
                effective_mode = "gan"
            elif is_diffusion_trigger:
                effective_mode = "diffusion"
            else:
                effective_mode = "natural"

            if effective_mode == "gan":
                raw_score = (
                    0.35 * grid_score
                    + 0.25 * falloff_score
                    + 0.20 * checkerboard_score
                    + 0.10 * azimuth_score
                    + 0.10 * piecewise_score
                )
            elif effective_mode == "diffusion":
                raw_score = (
                    0.25 * falloff_score
                    + 0.20 * diffusion_flatness
                    + 0.15 * piecewise_score
                    + 0.15 * band_ratio_score
                    + 0.10 * phase_coherence
                    + 0.10 * multi_scale_fft
                    + 0.05 * spectral_asymmetry
                )
            else:
                # ── Natural / Unknown branch ──────────────────────────────
                # CONSERVATIVE: rely primarily on the battle-tested falloff
                # signal.  Diffusion-specific features only contribute at
                # very low weight to avoid inflating scores on real images.
                raw_score = (
                    0.55 * falloff_score
                    + 0.15 * piecewise_score
                    + 0.15 * azimuth_score
                    + 0.10 * grid_score
                    + 0.05 * diffusion_flatness
                )
            confidence = float(np.clip(raw_score, 0.0, 1.0))
            mode = effective_mode

            # ── Spatial heatmap ─────────────────────────────────────────────
            heatmap = self._local_spectral_heatmap(gray, img.shape[:2])

            # ── Spectrum visualisation ──────────────────────────────────────
            spectrum_vis = self._spectrum_visualisation(magnitude)

            # ── Details string ──────────────────────────────────────────────
            details = (
                f"FFT Spectral Score: {confidence * 100:.1f}%\n"
                f"  Scene type        : {scene_ctx.scene_type} (edge={scene_ctx.edge_density:.3f}, "
                f"color_var={scene_ctx.color_variance:.1f}, face={scene_ctx.face_likelihood:.3f})\n"
                f"  Mode detection   : {mode} (composite={diffusion_composite:.3f})\n"
                f"  Grid/periodic peaks : {n_peaks} (score={grid_score:.3f})\n"
                f"  HF energy ratio     : {hf_ratio:.4f} (score={hf_score:.3f})\n"
                f"  Falloff slope α     : {alpha:.3f}  expected={expected_alpha:.3f}  "
                f"dev={abs(alpha - expected_alpha):.3f}  R²={r2:.4f} (score={falloff_score:.3f})\n"
                f"  Diff. flatness    : {diffusion_flatness:.3f}  Band ratio: {band_ratio_score:.3f}\n"
                f"  Piecewise slopes  : α_low={alpha_low:.3f} α_high={alpha_high:.3f} (score={piecewise_score:.3f})\n"
                f"  Phase coherence   : {phase_coherence:.3f}\n"
                f"  Azimuthal anomaly   : {azimuth_score:.3f}\n"
                f"  Checkerboard        : {checkerboard_score:.3f}\n"
                + self._interpret(confidence, n_peaks, hf_ratio, alpha)
            )

            return {
                "confidence": confidence,
                "heatmap": heatmap,
                "spectrum_image": spectrum_vis,
                "details": details,
                # ── Scalar features exposed for upstream ensemble ──────────
                "hf_ratio": float(hf_ratio),
                "falloff_alpha": float(alpha),
                "falloff_r2": float(r2),
                "radial_profile": radial_profile,
                "detection_mode": mode,
                "mode_confidence": float(diffusion_composite),
                "scene_type": scene_ctx.scene_type,
                "scene_context": scene_ctx,
                # New feature scalars for upstream fusion
                "diffusion_flatness": float(diffusion_flatness),
                "band_ratio_score": float(band_ratio_score),
                "piecewise_alphas": (float(alpha_low), float(alpha_high)),
                "piecewise_score": float(piecewise_score),
                "phase_coherence": float(phase_coherence),
                "spectral_asymmetry": float(spectral_asymmetry),
                "multi_scale_fft": float(multi_scale_fft),
                "diffusion_composite": float(diffusion_composite),
            }

        except Exception as exc:
            return self._error_result(str(exc))

    # ══════════════════════════════════════════════════════════════════════════
    # Core FFT
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _compute_spectrum(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (shifted complex spectrum, magnitude map).

        A 2-D Hann window is applied BEFORE the FFT to suppress spectral
        leakage from image boundaries.  Without windowing the sharp edges add
        artificial high-frequency content, flattening the apparent slope of
        ALL images to α ≈ -1.3 to -1.6 regardless of content.  This makes
        real and AI images look identical in the frequency domain and causes
        the 40% plateau reported in testing.  With windowing, natural images
        recover their expected α ≈ -2.0 to -2.8 while AI images remain flat.
        """
        h, w = gray.shape
        win_y = np.hanning(h).astype(np.float32)
        win_x = np.hanning(w).astype(np.float32)
        window = np.outer(win_y, win_x)

        f = np.fft.fft2(gray * window)
        fsh = np.fft.fftshift(f)
        mag = np.abs(fsh) + 1e-8  # avoid log(0)
        return fsh, mag

    @staticmethod
    def _image_complexity(gray: np.ndarray) -> float:
        """Compute image complexity based on true structure, ignoring micro-noise."""
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.5).astype(np.float64)
        laplacian = cv2.Laplacian(blurred, cv2.CV_64F)
        return float(laplacian.var() * 2.0)

    def _classify_scene(self, img: np.ndarray, gray: np.ndarray) -> SceneContext:
        """
        Classify image into scene type and return content-aware adjustments.

        Scene types:
        - portrait:   smooth skin tones, face-like structures, low edge density
        - landscape:  high edge density, high color variance, outdoor characteristics
        - indoor:     moderate edge density, structured lines, lower color variance
        - textured:   very high edge density, high frequency content (foliage, fabric)

        Parameters
        ----------
        img : np.ndarray — BGR color image
        gray : np.ndarray — grayscale image

        Returns
        -------
        SceneContext — scene type and adjusted thresholds/weights
        """
        # Edge density analysis
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        edge_density = float(np.count_nonzero(edges) / edges.size)

        # Color variance (chromatic diversity)
        # Convert to LAB and compute a*/b* channel variance
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float64)
        a_var = lab[:, :, 1].var()
        b_var = lab[:, :, 2].var()
        color_variance = float((a_var + b_var) / 2.0)

        # Face detection likelihood (using hierarchical detection)
        faces = self._detect_faces(img, gray)
        # Face likelihood: based on number and size of detected faces
        face_area = sum(w * h for (_, _, w, h) in faces)
        face_likelihood = float(np.clip(face_area / (gray.size * 0.4), 0.0, 1.0))

        # Classify based on feature combination.
        # NOTE: line_density is NOT used here because straight lines appear
        # abundantly in outdoor scenes (streets, buildings, horizon) and would
        # cause systematic misclassification of outdoor photos as 'indoor'.
        # Instead, color_variance is the primary outdoor indicator:
        # natural outdoor light → wide chroma range; indoor artificial light → narrow.
        if face_likelihood > 0.15 and edge_density < 0.08:
            scene_type = "portrait"
        elif color_variance > 300 and edge_density > 0.05:
            # High chroma diversity + meaningful edges = outdoor / landscape
            scene_type = "landscape"
        elif edge_density > 0.20:
            # Very high edge density regardless of color = complex texture
            scene_type = "textured"
        elif color_variance < 120 and edge_density > 0.04:
            # Low chroma + moderate structured edges = typical indoor scene
            scene_type = "indoor"
        else:
            # Default: landscape covers the widest range of real-world content
            scene_type = "landscape"

        # Get base adjustments for this scene type
        adj = self._SCENE_ADJUSTMENTS[scene_type]

        # Fine-tune based on continuous features
        # Adjust HF tolerance: portraits allow less HF, textured allows more
        hf_tolerance = adj["hf_base"] + (edge_density * 0.5)
        hf_tolerance = float(np.clip(hf_tolerance, 0.20, 0.50))

        # Adjust slope tolerance: portraits more tolerant of flatter slopes
        slope_adjust = (
            -0.1
            if scene_type == "portrait"
            else 0.1
            if scene_type == "textured"
            else 0.0
        )
        slope_tolerance = self._FALLOFF_TOLERANCE + slope_adjust

        return SceneContext(
            scene_type=scene_type,
            edge_density=edge_density,
            color_variance=color_variance,
            face_likelihood=face_likelihood,
            hf_tolerance=hf_tolerance,
            slope_tolerance=slope_tolerance,
            grid_weight=adj["grid_w"],
            hf_weight=adj["hf_w"],
            falloff_weight=adj["falloff_w"],
        )

    def _expected_falloff_slope(
        self, gray: np.ndarray, complexity: float, scene_ctx: SceneContext
    ) -> float:
        """
        Estimate the expected spectral falloff slope for this specific image.

        Natural images have slopes that vary with content:
        - Smooth/simple scenes (sky, portraits): α ≈ -1.8 to -2.0
        - Moderate texture (landscapes): α ≈ -2.2 to -2.5
        - High texture (foliage, fabric): α ≈ -2.5 to -3.0

        AI-generated images often deviate from their expected slope due to:
        - GAN upsampling artefacts (flatter spectrum, α > expected)
        - Diffusion noise floor (flatter in high frequencies)
        - Over-sharpening (α < expected, too steep)

        Parameters
        ----------
        gray : np.ndarray — input grayscale image
        complexity : float — pre-computed complexity metric
        scene_ctx : SceneContext — scene classification context

        Returns
        -------
        expected_alpha : float — expected slope for this image type
        """
        # Base slope from scene classification ONLY.
        # Fine-tuning from edge/color/face is REMOVED because it absorbs the AI signal:
        # e.g., a diffusion portrait with α=-1.8 would get expected=-1.85 due to
        # face_adjustment, masking the deviation entirely.
        scene_slopes = {
            "portrait": -2.0,  # smooth skin, less HF
            "landscape": -2.4,  # natural detail
            "indoor": -2.2,  # moderate structure
            "textured": -2.7,  # high HF content
        }
        base_alpha = scene_slopes[scene_ctx.scene_type]

        # Small complexity nudge only (+/- 0.10 max).
        complexity_factor = float(np.clip(complexity / 500.0, 0.0, 1.0))
        complexity_adjustment = (
            -0.05 + 0.10 * complexity_factor
        )  # range: -0.05 to +0.05

        expected_alpha = base_alpha + complexity_adjustment
        # Clamp to physically reasonable range
        return float(np.clip(expected_alpha, -3.0, -1.8))

    # ══════════════════════════════════════════════════════════════════════════
    # Face detection
    # ══════════════════════════════════════════════════════════════════════════

    def _init_face_detector(self) -> str:
        """
        Initialise the best available deep-learning face detector.
        """
        return self._face_detector.primary_backend
        # ── 1. MediaPipe ──────────────────────────────────────────────────
        try:
            import mediapipe as mp  # noqa: F401

            self._mp_face_detection = mp.solutions.face_detection.FaceDetection(
                min_detection_confidence=0.40,
                model_selection=1,
            )
            return "mediapipe"
        except Exception:
            pass

        # ── 2. MTCNN (facenet-pytorch) ────────────────────────────────────
        try:
            from facenet_pytorch import MTCNN  # noqa: F401
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._mtcnn_detector = MTCNN(
                keep_all=True,
                min_face_size=40,
                device=device,
                post_process=False,
            )
            return "mtcnn"
        except Exception:
            pass

        # ── 3. Haar cascade (fallback) ────────────────────────────
        self._haar_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_profileface.xml"
        )
        return "haar"

    def _detect_faces(
        self, img: np.ndarray, gray: np.ndarray
    ) -> List[Tuple[int, int, int, int]]:
        """Return filtered face boxes using the shared detector."""
        return self._face_detector.detect_xywh(img, prominent_ratio=0.40)

    def _detect_faces_mediapipe(
        self, img: np.ndarray, h: int, w: int
    ) -> List[Tuple[int, int, int, int]]:
        image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        try:
            results = self._mp_face_detection.process(image_rgb)
        except Exception:
            return []
        if not results or not results.detections:
            return []

        faces = []
        for det in results.detections:
            bb = det.location_data.relative_bounding_box
            xmin = int(bb.xmin * w)
            ymin = int(bb.ymin * h)
            bw = int(bb.width * w)
            bh = int(bb.height * h)
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            bw = min(w - xmin, bw)
            bh = min(h - ymin, bh)
            if bw > 0 and bh > 0:
                faces.append((xmin, ymin, bw, bh))
        return faces

    def _detect_faces_mtcnn(
        self, img: np.ndarray, h: int, w: int
    ) -> List[Tuple[int, int, int, int]]:
        from PIL import Image

        image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        try:
            detected_boxes, _ = self._mtcnn_detector.detect(pil_image)
        except Exception:
            return []
        if detected_boxes is None:
            return []

        faces = []
        for box in detected_boxes:
            x0, y0, x1, y1 = (int(v) for v in box)
            fw = x1 - x0
            fh = y1 - y0
            x0 = max(0, x0)
            y0 = max(0, y0)
            fw = min(w - x0, fw)
            fh = min(h - y0, fh)
            if fw > 0 and fh > 0:
                faces.append((x0, y0, fw, fh))
        return faces

    def _detect_faces_haar(
        self, gray: np.ndarray, h: int, w: int
    ) -> List[Tuple[int, int, int, int]]:
        return []

    # ══════════════════════════════════════════════════════════════════════════
    # NEW ① — Radial power spectrum
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _radial_power_spectrum(
        magnitude: np.ndarray,
    ) -> Tuple[np.ndarray, int]:
        """
        Compute the mean squared magnitude in each integer-radius ring.

        This is the foundational "frequency curve" of the image.  Every
        other frequency-domain feature that depends on radial distance now
        reads from this single pre-built array rather than recomputing a
        distance map independently.

        Parameters
        ----------
        magnitude : (H, W) float32 — shifted FFT magnitude

        Returns
        -------
        radial_profile : float32 array of shape (r_max,)
            radial_profile[r] = mean( magnitude[ring_r]² )
            Indexed from r=0 (DC) to r=r_max−1 (Nyquist).
        r_max : int
            Radius of the inscribed circle (= min(cx, cy)).

        Implementation note
        -------------------
        We use integer-bin accumulation with np.bincount rather than a loop,
        so this is O(H·W) with a single pass over the distance array.
        """
        h, w = magnitude.shape
        cy, cx = h // 2, w // 2
        r_max = int(min(cy, cx))

        # Build integer distance map (rounded, clipped to [0, r_max−1])
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt(
            (X - cx).astype(np.float64) ** 2 + (Y - cy).astype(np.float64) ** 2
        )
        r_idx = np.clip(np.round(dist).astype(np.int32), 0, r_max - 1)

        power = magnitude.astype(np.float64) ** 2  # squared magnitude = power
        # Sum and count per ring, then divide
        ring_sum = np.bincount(r_idx.ravel(), weights=power.ravel(), minlength=r_max)
        ring_count = np.bincount(r_idx.ravel(), minlength=r_max)
        ring_count = np.maximum(ring_count, 1)  # avoid /0

        radial_profile = (ring_sum / ring_count).astype(np.float32)
        return radial_profile, r_max

    # ══════════════════════════════════════════════════════════════════════════
    # NEW ② — Frequency falloff curve
    # ══════════════════════════════════════════════════════════════════════════

    def _frequency_falloff(
        self,
        radial_profile: np.ndarray,
        expected_alpha: float,
    ) -> Tuple[float, float, float]:
        """
        Fit the log-log power law  log P(f) = α·log(f) + β  to the radial
        profile and return a suspicion score based on deviation from expected.

        Physics of the 1/f² law
        -----------------------
        Natural photographs obey  P(f) ∝ 1/f^n  with n typically in
        [2.0, 3.0].  In log-log space this is a straight line with
        slope α = −n.  Sources of deviation in synthetic images:

        • GAN transposed-convolution upsampling injects periodic energy at
          stride frequencies → kink or plateau in the high-frequency tail
          (α becomes less negative, e.g. −1.0 to −0.5).

        • Diffusion model denoising produces a noise floor that is nearly
          flat at high frequencies (scheduler artefact) → α → 0 in the tail.

        • Over-sharpened or stylised outputs can produce α > 0 (rising HF).

        We fit over the useful range [r_lo, r_hi] = [2 % to 90 %] of r_max
        to avoid the DC spike at r=0 and the noisy edge pixels.

        Parameters
        ----------
        radial_profile : (r_max,) float32 from _radial_power_spectrum
        expected_alpha : float — expected slope for this image type

        Returns
        -------
        score   : float [0, 1]   — suspicion (higher = more likely synthetic)
        alpha   : float          — fitted log-log slope
        r2      : float          — coefficient of determination of the fit
        """
        r_max = len(radial_profile)
        r_lo = max(2, int(0.02 * r_max))
        r_hi = max(r_lo + 4, int(0.90 * r_max))

        f_vals = np.arange(r_lo, r_hi, dtype=np.float64)
        p_vals = radial_profile[r_lo:r_hi].astype(np.float64)

        # Guard: skip zero or negative bins (shouldn't happen, but be safe)
        valid = p_vals > 0
        if valid.sum() < 8:
            return 0.0, float(expected_alpha), 0.0

        log_f = np.log(f_vals[valid])
        log_p = np.log(p_vals[valid])

        # Least-squares fit: [log_f, 1] · [α, β]ᵀ = log_p
        A = np.column_stack([log_f, np.ones_like(log_f)])
        result = np.linalg.lstsq(A, log_p, rcond=None)
        alpha, beta = result[0]

        # R² — goodness of fit
        log_p_pred = alpha * log_f + beta
        ss_res = float(np.sum((log_p - log_p_pred) ** 2))
        ss_tot = float(np.sum((log_p - log_p.mean()) ** 2))
        r2 = float(1.0 - ss_res / (ss_tot + 1e-12))

        # ── Score mapping ─────────────────────────────────────────────────
        # Two independent sub-signals, then averaged:
        #
        # (a) Slope deviation from the expected value for this image type.
        #     We measure |α - expected| and penalize deviations beyond tolerance.
        #     This is relative, not absolute: a textured scene with α=-1.8
        #     may be normal if expected=-1.9, but suspicious if expected=-2.4.
        slope_dev = abs(alpha - expected_alpha)
        slope_score = float(
            np.clip(
                (slope_dev - self._FALLOFF_TOLERANCE) / (2 * self._FALLOFF_TOLERANCE),
                0.0,
                1.0,
            )
        )

        # (b) Poor fit quality (low R²) → spectrum is kinked, non-monotonic,
        #     or multi-modal → suspicious even if slope looks OK.
        fit_score = float(np.clip(1.0 - r2, 0.0, 1.0))

        score = float(np.clip(0.65 * slope_score + 0.35 * fit_score, 0.0, 1.0))
        return score, float(alpha), float(r2)

    def _diffusion_flatness_score(self, radial_profile: np.ndarray) -> float:
        """
        Detect spectral flatness characteristic of AI-generated images.

        AI-generated images (especially diffusion models) have flatter spectra
        than natural photographs:
        - Over-smoothing → less high-frequency energy (too flat)
        - Noise floor from denoising scheduler → unusually uniform mid/high frequencies
        - Non-monotonic decay (bumps) from iterative generation

        Natural images have a steep, smooth, monotonic 1/f^n rolloff.

        This replaces the old 'diffusion_bump_score' which had inverted logic.
        Returns higher scores for AI-generated images.
        """
        if len(radial_profile) < 20:
            return 0.0

        r_max = len(radial_profile)
        log_profile = np.log(radial_profile.astype(np.float64) + 1e-8)

        # ── 1. Spectral flatness (AI images are more uniform) ──────────────
        # Measure the ratio of geometric mean to arithmetic mean of the profile
        # (classic spectral flatness measure).
        # Natural images: very low flatness (steep rolloff)
        # AI images: higher flatness (flatter spectrum)
        mid_start = int(r_max * 0.10)
        tail_end = int(r_max * 0.90)
        profile_mid = radial_profile[mid_start:tail_end].astype(np.float64) + 1e-8
        geo_mean = float(np.exp(np.log(profile_mid).mean()))
        arith_mean = float(profile_mid.mean())
        flatness = geo_mean / (arith_mean + 1e-8)  # 0=tonal, 1=white noise
        # Real images: flatness < 0.05; AI over-smoothed: 0.05–0.30
        flatness_score = float(np.clip((flatness - 0.03) / 0.20, 0.0, 1.0))

        # ── 2. Tail flatness (noise floor from scheduler) ──────────────────
        # Compute slope of the tail section only (70-90% of r_max)
        tail_start = int(r_max * 0.70)
        tail_slice = log_profile[tail_start:tail_end]
        if len(tail_slice) > 4:
            x = np.arange(len(tail_slice), dtype=np.float64)
            # Tail slope: natural images have steeply falling tail; AI have flat tail
            A = np.column_stack([x, np.ones_like(x)])
            tail_alpha, _ = np.linalg.lstsq(A, tail_slice, rcond=None)[0]
            # tail_alpha < -0.05 → decaying (natural); > -0.01 → flat (AI)
            tail_flatness_score = float(np.clip((tail_alpha + 0.08) / 0.12, 0.0, 1.0))
        else:
            tail_flatness_score = 0.0

        # ── 3. Non-monotonicity (bumps from iterative denoising) ───────────
        first_deriv = np.gradient(log_profile)
        # Natural: mostly negative derivatives (always falling)
        # AI: some positive derivatives = bumps
        positive_slope_fraction = float(np.mean(first_deriv[mid_start:tail_end] > 0.0))
        nonmonotonic_score = float(np.clip(positive_slope_fraction / 0.25, 0.0, 1.0))

        return float(
            np.clip(
                0.40 * flatness_score
                + 0.35 * tail_flatness_score
                + 0.25 * nonmonotonic_score,
                0.0,
                1.0,
            )
        )

    @staticmethod
    def _midfreq_bump_detect(
        radial_profile: np.ndarray, mid_start: int, tail_start: int
    ) -> float:
        """
        Detect mid-frequency bumps: local energy excess in 30-70% frequency range.
        (Kept for backwards compatibility; not called in main pipeline.)
        """
        r_max = len(radial_profile)
        if r_max < 30:
            return 0.0

        low_end = max(2, int(r_max * 0.15))
        mid_start_det = int(r_max * 0.35)
        mid_end_det = int(r_max * 0.65)
        high_start = int(r_max * 0.75)

        low_band = radial_profile[low_end:mid_start_det]
        mid_band = radial_profile[mid_start_det:mid_end_det]
        high_band = radial_profile[high_start : int(r_max * 0.90)]

        if len(low_band) < 3 or len(mid_band) < 3 or len(high_band) < 3:
            return 0.0

        low_avg = float(low_band.mean())
        mid_avg = float(mid_band.mean())
        high_avg = float(high_band.mean())

        expected_mid = np.sqrt(low_avg * high_avg)
        bump_magnitude = (mid_avg - expected_mid) / (low_avg + 1e-8)
        is_nonmonotonic = mid_avg > low_avg * 0.85 or mid_avg < high_avg * 1.1

        score = float(np.clip(bump_magnitude * 5.0, 0.0, 1.0))
        if is_nonmonotonic:
            score = min(1.0, score + 0.3)
        return score

    def _spectral_asymmetry_score(self, radial_profile: np.ndarray) -> float:
        """
        Detect directional spectral bias via azimuthal non-uniformity.

        Natural images: relatively isotropic energy distribution across angles.
        GAN/Diffusion: often show directional biases (e.g. horizontal/vertical
        emphasis from convolutional strides or denoising direction).

        NOTE: This uses the magnitude map from the main FFT (passed as radial_profile
        here only because of the method signature — actual azimuthal analysis requires
        the 2-D magnitude which is computed independently in _azimuthal_variance_score).
        We use this slot for a simpler 1-D regularity check instead.
        """
        r_max = len(radial_profile)
        if r_max < 20:
            return 0.0

        # Measure smoothness of the log-radial profile vs a fitted power law.
        # Natural images follow a smooth power law → low residuals.
        # AI images have kinks, plateaus → higher residuals relative to the fit.
        log_profile = np.log(radial_profile.astype(np.float64) + 1e-8)
        lo = max(2, int(r_max * 0.05))
        hi = max(lo + 4, int(r_max * 0.90))
        x = np.arange(lo, hi, dtype=np.float64)
        y = log_profile[lo:hi]

        if len(x) < 6:
            return 0.0

        A = np.column_stack([np.log(x), np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        y_hat = A @ coef
        residuals = y - y_hat
        rmse = float(np.sqrt(np.mean(residuals**2)))

        # Natural images: RMSE < 0.3 (smooth power law)
        # AI images with kinks/plateaus: RMSE > 0.5
        score = float(np.clip((rmse - 0.25) / 0.50, 0.0, 1.0))
        return score

    def _band_energy_ratio_score(self, radial_profile: np.ndarray) -> float:
        """
        Measure uniformity of energy decay across frequency bands.
        Diffusion models → uniform decay; natural photos → variable decay.
        Higher score → more AI-like.

        IMPORTANT: Natural images with steep 1/f^n rolloff naturally produce
        HIGHLY VARIABLE band ratios (CV ≈ 0.4–0.9) because the energy drops
        steeply then levels off.  AI/diffusion images have more UNIFORM
        ratios (CV ≈ 0.05–0.25) because the denoiser smooths all bands.

        Therefore: LOW CV → suspicious (AI), HIGH CV → natural.
        This is the OPPOSITE of what you might naively expect.
        """
        r_max = len(radial_profile)
        if r_max < 32:
            return 0.0

        n_bands = 8
        band_edges = np.logspace(0, np.log10(r_max), n_bands + 1).astype(int)
        band_edges = np.clip(band_edges, 0, r_max)
        band_energies = []
        for i in range(n_bands):
            band = radial_profile[band_edges[i] : band_edges[i + 1]]
            if len(band) > 0:
                band_energies.append(float(band.mean()))
            else:
                band_energies.append(0.0)

        band_energies = np.array(band_energies, dtype=np.float64) + 1e-8
        ratios = []
        for i in range(len(band_energies) - 1):
            if band_energies[i] > 0:
                ratios.append(band_energies[i + 1] / band_energies[i])
            else:
                ratios.append(0.0)

        if len(ratios) < 2:
            return 0.0

        ratios = np.array(ratios, dtype=np.float64)
        cv = float(np.std(ratios) / (np.mean(ratios) + 1e-8))

        # Natural images: CV ≈ 0.4–0.9 (variable band ratios from steep rolloff)
        # AI/diffusion:   CV ≈ 0.05–0.25 (uniform band ratios from smooth denoising)
        # Score: LOW CV → suspicious, HIGH CV → natural
        natural_cv_min = 0.35   # Below this → suspiciously uniform
        score = float(np.clip((natural_cv_min - cv) / 0.25, 0.0, 1.0))
        return score

    def _piecewise_slope_score(
        self, radial_profile: np.ndarray, expected_alpha: float
    ) -> Tuple[float, float, float]:
        """
        Fit separate slopes to low-mid and mid-high bands.
        Score based on slope divergence between the two regions.
        Returns: (score, alpha_low, alpha_high)
        """
        r_max = len(radial_profile)
        if r_max < 20:
            return 0.0, expected_alpha, expected_alpha

        log_profile = np.log(radial_profile.astype(np.float64) + 1e-8)

        r_low_start = int(r_max * 0.05)
        r_low_end = int(r_max * 0.40)
        r_high_start = int(r_max * 0.40)
        r_high_end = int(r_max * 0.90)

        x_low = np.arange(r_low_start, r_low_end, dtype=np.float64)
        y_low = log_profile[r_low_start:r_low_end]
        if len(x_low) < 4:
            return 0.0, expected_alpha, expected_alpha

        A_low = np.column_stack([np.log(x_low + 1), np.ones_like(x_low)])
        try:
            alpha_low, _ = np.linalg.lstsq(A_low, y_low, rcond=None)[0]
        except Exception:
            alpha_low = expected_alpha

        x_high = np.arange(r_high_start, r_high_end, dtype=np.float64)
        y_high = log_profile[r_high_start:r_high_end]
        if len(x_high) < 4:
            return 0.0, expected_alpha, expected_alpha

        A_high = np.column_stack([np.log(x_high + 1), np.ones_like(x_high)])
        try:
            alpha_high, _ = np.linalg.lstsq(A_high, y_high, rcond=None)[0]
        except Exception:
            alpha_high = expected_alpha

        divergence = abs(alpha_low - alpha_high)
        # Natural images can have up to 0.35 divergence due to content
        # transitions (e.g., textured foreground + smooth sky).
        # Only flag as suspicious above this generous threshold.
        natural_div = 0.35
        ai_div = 0.80
        score = float(
            np.clip((divergence - natural_div) / (ai_div - natural_div), 0.0, 1.0)
        )

        return score, float(alpha_low), float(alpha_high)

    def _phase_coherence_score(self, spectrum: np.ndarray) -> float:
        """
        Measure local phase coherence in the FFT phase spectrum.
        Diffusion VAE decoders → higher local phase correlation.
        Higher score → more AI-like.
        """
        h, w = spectrum.shape
        if h < 64 or w < 64:
            return 0.0

        phase = np.angle(spectrum)

        block_size = 16
        coherence_scores = []
        for y in range(0, h - block_size, block_size // 2):
            for x in range(0, w - block_size, block_size // 2):
                block = phase[y : y + block_size, x : x + block_size]
                if block.size < 4:
                    continue

                center_phase = block[
                    block_size // 4 : 3 * block_size // 4,
                    block_size // 4 : 3 * block_size // 4,
                ]
                neighbors = []
                if y > 0:
                    neighbors.append(phase[y - block_size : y, x : x + block_size])
                if y + block_size < h:
                    neighbors.append(
                        phase[y + block_size : y + 2 * block_size, x : x + block_size]
                    )
                if x > 0:
                    neighbors.append(phase[y : y + block_size, x - block_size : x])
                if x + block_size < w:
                    neighbors.append(
                        phase[y : y + block_size, x + block_size : x + 2 * block_size]
                    )

                if len(neighbors) == 0:
                    continue

                neighbor_phases = np.array([n.mean() for n in neighbors if n.size > 0])
                if len(neighbor_phases) == 0:
                    continue

                center_mean = float(np.mean(center_phase))
                corr = float(
                    np.mean(np.abs(np.abs(neighbor_phases - center_mean) < 0.5))
                )
                coherence_scores.append(corr)

        if not coherence_scores:
            return 0.0

        avg_coherence = float(np.mean(coherence_scores))
        # Real images (especially textured / repeating patterns) can easily
        # reach 0.45–0.55 coherence.  Only flag above 0.55 to avoid FP.
        natural_coherence = 0.55
        ai_coherence = 0.80
        score = float(
            np.clip(
                (avg_coherence - natural_coherence)
                / (ai_coherence - natural_coherence),
                0.0,
                1.0,
            )
        )
        return score

    @staticmethod
    def _multi_scale_fft_score(gray: np.ndarray) -> float:
        """
        Multi-scale spectral flatness detection.

        Measures how closely the radial energy profile matches the expected
        natural-image power law at multiple scales.  AI images deviate from
        the natural rolloff more consistently across scales.

        Higher score → more AI-like (the original version was INVERTED:
        natural images have high energy variance across rings due to steep
        rolloff, so they scored high; AI images with flat spectra scored low).
        """
        h, w = gray.shape
        scales = [256, 512] if min(h, w) >= 256 else [min(h, w)]
        scores = []

        for target_size in scales:
            if min(h, w) > target_size:
                cy, cx = h // 2, w // 2
                half = target_size // 2
                scale_img = gray[
                    max(0, cy - half) : cy + half, max(0, cx - half) : cx + half
                ]
            else:
                scale_img = gray.copy()

            fsh = np.fft.fftshift(np.fft.fft2(scale_img))
            mag = np.abs(fsh)

            cy2, cx2 = mag.shape[0] // 2, mag.shape[1] // 2
            r_max = min(cy2, cx2)

            Y, X = np.ogrid[: mag.shape[0], : mag.shape[1]]
            dist = np.sqrt((X - cx2) ** 2 + (Y - cy2) ** 2)

            # Build radial profile (8 rings)
            ring_edges = np.linspace(1, r_max, 9)
            ring_energies = []
            for i in range(len(ring_edges) - 1):
                mask = (dist >= ring_edges[i]) & (dist < ring_edges[i + 1])
                ring_energies.append(float(mag[mask].mean()) if mask.any() else 0.0)

            ring_energies = np.array(ring_energies, dtype=np.float64) + 1e-8
            if len(ring_energies) < 4:
                continue

            log_e = np.log(ring_energies)
            log_r = np.log(ring_edges[:-1] + 1.0)

            # Fit power law slope
            A = np.column_stack([log_r, np.ones_like(log_r)])
            coef, *_ = np.linalg.lstsq(A, log_e, rcond=None)
            slope = float(coef[0])  # natural ≈ -2 to -3

            # Compute spectral flatness of this ring profile
            geo_mean = float(np.exp(log_e.mean()))
            arith_mean = float(ring_energies.mean())
            flatness = geo_mean / (arith_mean + 1e-8)

            # Slope too flat (> -1.5) → AI-like
            slope_deviation = float(np.clip((slope + 1.5) / 1.5, 0.0, 1.0))

            # High flatness → AI-like
            flatness_score = float(np.clip((flatness - 0.05) / 0.30, 0.0, 1.0))

            scores.append(0.6 * slope_deviation + 0.4 * flatness_score)

        if not scores:
            return 0.0
        return float(np.clip(np.mean(scores), 0.0, 1.0))

    @staticmethod
    def _detect_gan_vs_diffusion(
        grid_score: float,
        falloff_score: float,
        n_peaks: int,
    ) -> Tuple[str, float]:
        """
        Classify likely generator type from primary signals.

        Only call GAN when there is STRONG periodic grid evidence.
        Only call diffusion when the slope deviation is LARGE and unambiguous.
        Default to 'natural' in all ambiguous cases to avoid false positives.

        Thresholds are intentionally high to prevent real images from being
        misclassified as synthetic.
        """
        # GAN: requires clear periodic grid peaks (transposed-convolution signature)
        if grid_score > 0.60 and n_peaks >= 6:
            return "gan", float(grid_score)

        # Diffusion: requires a very large slope deviation with no GAN signature.
        # Threshold raised to 0.65 to prevent real images from being classified
        # as diffusion (falloff_score > 0.65 means slope deviated by > 4.5×tolerance).
        if falloff_score > 0.65 and grid_score < 0.35:
            return "diffusion", float(falloff_score)

        # Everything else is 'natural' (unknown / uncertain)
        return "natural", float(max(grid_score, falloff_score))

    # ══════════════════════════════════════════════════════════════════════════
    # UPGRADED ③ — HF energy ratio (uses shared radial profile)
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _hf_energy_ratio(
        radial_profile: np.ndarray,
        r_max: int,
        hf_real_max: float,
        hf_real_min: float = 0.25,
    ) -> Tuple[float, float]:
        """
        High-frequency / total energy ratio, computed from the radial profile.

        Consuming the pre-built profile avoids recomputing a full H×W
        distance array and ensures all features share an identical definition
        of "radius ring", eliminating small numerical inconsistencies.

        The split point is r = 50 % of r_max (same as the original method).
        Values below the split count as low-frequency; above as high-frequency.

        Parameters
        ----------
        radial_profile : (r_max,) float32 mean power per ring
        r_max          : int
        hf_real_max    : float — dynamic threshold for natural max HF ratio

        Returns
        -------
        score    : float [0, 1]   — suspicion (higher = more HF than expected)
        hf_ratio : float          — raw HF / total power ratio
        """
        split = r_max // 2

        # Each ring r contributes ~ 2π r pixels.  Weight by ring circumference
        # so that the sum approximates the actual 2-D integral correctly.
        weights = np.arange(len(radial_profile), dtype=np.float64) * (2 * np.pi)
        weights[0] = 1.0  # DC ring has area ~1 pixel, not 0

        total_energy = float((radial_profile * weights).sum()) + 1e-8
        hf_energy = float((radial_profile[split:] * weights[split:]).sum())
        hf_ratio = hf_energy / total_energy

        # AI images (especially diffusion) are OVER-SMOOTHED → too little HF energy.
        # We also flag images with too MUCH HF (over-sharpened AI or noise injection).
        # Suspicious if hf_ratio < hf_real_min (over-smoothed) OR
        #             if hf_ratio > hf_real_max (over-sharpened / noise)
        too_smooth = float(
            np.clip((hf_real_min - hf_ratio) / (hf_real_min - 0.05), 0.0, 1.0)
        )
        too_sharp = float(
            np.clip((hf_ratio - hf_real_max) / (1.0 - hf_real_max), 0.0, 1.0)
        )
        score = float(np.clip(max(too_smooth, too_sharp), 0.0, 1.0))
        return score, float(hf_ratio)

    # ══════════════════════════════════════════════════════════════════════════
    # Unchanged helpers
    # ══════════════════════════════════════════════════════════════════════════

    def _grid_peak_score(self, magnitude: np.ndarray) -> Tuple[float, int]:
        """Detect sharp periodic peaks indicating GAN upsampling strides."""
        log_mag = np.log1p(magnitude)
        h, w = log_mag.shape
        cy, cx = h // 2, w // 2
        r = int(min(h, w) * 0.05)
        log_mag_copy = log_mag.copy()
        log_mag_copy[cy - r : cy + r, cx - r : cx + r] = 0.0

        mean_val = log_mag_copy.mean()
        std_val = log_mag_copy.std() + 1e-8
        threshold = mean_val + self._GRID_PEAK_THRESHOLD * std_val

        peak_mask = (log_mag_copy > threshold).astype(np.uint8)
        n_labels, _ = cv2.connectedComponents(peak_mask)
        n_peaks = max(0, n_labels - 1)

        score = min(1.0, n_peaks / max(1, self._MIN_GRID_PEAKS * 4))
        return score, n_peaks

    @staticmethod
    def _azimuthal_variance_score(magnitude: np.ndarray) -> float:
        """Spectral directional bias; GAN images tend to be anisotropic."""
        h, w = magnitude.shape
        cy, cx = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        angle = np.arctan2(Y - cy, X - cx)
        r_max = min(cx, cy)
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)

        mask = (dist > 0.10 * r_max) & (dist < 0.80 * r_max)
        n_bins = 36
        bins = np.linspace(-np.pi, np.pi, n_bins + 1)
        profile = np.zeros(n_bins, dtype=np.float64)
        for i in range(n_bins):
            sector = mask & (angle >= bins[i]) & (angle < bins[i + 1])
            if sector.any():
                profile[i] = magnitude[sector].mean()

        cv = profile.std() / (profile.mean() + 1e-8)
        score = float(np.clip((cv - 0.5) / 1.0, 0.0, 1.0))
        return score

    @staticmethod
    def _checkerboard_score(magnitude: np.ndarray, gray: np.ndarray) -> float:
        """Stride-2 energy at Nyquist edges / corners → checkerboard pattern."""
        h, w = gray.shape
        target = 512

        if max(h, w) > target:
            cy, cx = h // 2, w // 2
            half = target // 2
            gray_s = gray[max(0, cy - half) : cy + half, max(0, cx - half) : cx + half]
        else:
            gray_s = gray.copy()

        hs, ws = gray_s.shape
        fsh = np.fft.fftshift(np.fft.fft2(gray_s))
        mag = np.abs(fsh)
        cy, cx = hs // 2, ws // 2
        r = max(2, int(min(hs, ws) * 0.02))

        def _patch_energy(py: int, px: int) -> float:
            patch = mag[max(0, py - r) : py + r, max(0, px - r) : px + r]
            return float(patch.mean()) if patch.size > 0 else 0.0

        e_mid_h = _patch_energy(cy, 0) + _patch_energy(cy, ws - 1)
        e_mid_v = _patch_energy(0, cx) + _patch_energy(hs - 1, cx)
        e_corner = (
            _patch_energy(0, 0)
            + _patch_energy(0, ws - 1)
            + _patch_energy(hs - 1, 0)
            + _patch_energy(hs - 1, ws - 1)
        )
        e_total = mag.mean() + 1e-8
        cb_ratio = (e_mid_h + e_mid_v + e_corner / 4) / e_total

        return float(np.clip((cb_ratio - 1.0) / 9.0, 0.0, 1.0))

    # ══════════════════════════════════════════════════════════════════════════
    # Spatial heatmap
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _local_spectral_heatmap(
        gray: np.ndarray, orig_shape: tuple, block_size: int = 64
    ) -> np.ndarray:
        """Block-level local HF ratio heatmap at original image resolution."""
        h, w = gray.shape
        if max(h, w) > 512:
            scale = 512.0 / float(max(h, w))
            work = cv2.resize(
                gray,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work = gray.copy()

        wh, ww = work.shape[:2]
        bh = max(24, min(block_size, wh))
        bw = max(24, min(block_size, ww))
        n_rows = max(1, int(np.ceil(wh / bh)))
        n_cols = max(1, int(np.ceil(ww / bw)))
        score_map = np.zeros((n_rows, n_cols), dtype=np.float32)

        wy = np.hanning(bh).astype(np.float32)
        wx = np.hanning(bw).astype(np.float32)
        window = np.outer(wy, wx)
        if np.all(window == 0):
            window = np.ones((bh, bw), dtype=np.float32)

        for r in range(n_rows):
            for c in range(n_cols):
                block = work[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
                if block.size == 0:
                    continue
                ph, pw = block.shape[:2]
                padded = np.zeros((bh, bw), dtype=np.float32)
                padded[:ph, :pw] = block.astype(np.float32)
                centered = padded - float(np.mean(padded))
                tapered = centered * window

                fsh = np.fft.fftshift(np.fft.fft2(tapered))
                mag = np.abs(fsh)
                cy2, cx2 = mag.shape[0] // 2, mag.shape[1] // 2
                Y2, X2 = np.ogrid[: mag.shape[0], : mag.shape[1]]
                dist2 = np.sqrt((X2 - cx2) ** 2 + (Y2 - cy2) ** 2)
                r_max2 = min(cx2, cy2) + 1e-8
                hf_mask = dist2 > 0.5 * r_max2
                total = (mag**2).sum() + 1e-8
                hf = (mag[hf_mask] ** 2).sum()
                score_map[r, c] = float(np.clip(hf / total, 0, 1))

        oh, ow = orig_shape[:2]
        return finalize_heatmap(
            score_map,
            target_shape=(oh, ow),
            blur_ratio=0.012,
            lower_pct=4.0,
            upper_pct=99.2,
            gamma=0.88,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Visualisation
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _spectrum_visualisation(magnitude: np.ndarray) -> np.ndarray:
        """Log-magnitude spectrum as a colourised uint8 BGR image."""
        log_mag = np.log1p(magnitude).astype(np.float64)
        norm = np.zeros_like(log_mag, dtype=np.float64)
        cv2.normalize(log_mag, norm, 0, 255, cv2.NORM_MINMAX)
        spec_col = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_MAGMA)
        return spec_col

    # ══════════════════════════════════════════════════════════════════════════
    # Interpretation
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _interpret(score: float, n_peaks: int, hf_ratio: float, alpha: float) -> str:
        if score > 0.65:
            verdict = "Strong spectral artefacts — likely AI/GAN-generated."
        elif score > 0.35:
            verdict = "Moderate spectral anomalies — possible AI generation."
        else:
            verdict = "Spectral profile consistent with natural photography."

        notes = []
        if n_peaks >= 4:
            notes.append(f"{n_peaks} periodic peaks (GAN upsampling strides)")
        if hf_ratio > 0.30:
            notes.append(f"elevated HF energy ({hf_ratio:.3f} > 0.30 natural limit)")
        if alpha > -1.5:
            notes.append(
                f"flat power-law slope α={alpha:.3f} "
                f"(natural approx -2.2; synthetic generators are flatter)"
            )

        if notes:
            verdict += "  Indicators: " + "; ".join(notes) + "."
        return verdict

    # ══════════════════════════════════════════════════════════════════════════
    # Error result
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _error_result(msg: str) -> Dict[str, Any]:
        return {
            "confidence": 0.0,
            "heatmap": None,
            "spectrum_image": None,
            "details": f"FFT Spectral analysis failed: {msg}",
            "hf_ratio": 0.0,
            "falloff_alpha": 0.0,
            "falloff_r2": 0.0,
            "radial_profile": np.zeros(1, dtype=np.float32),
            "detection_mode": "unknown",
            "mode_confidence": 0.0,
            "scene_type": "unknown",
            "scene_context": None,
            # New feature scalars
            "diffusion_flatness": 0.0,
            "band_ratio_score": 0.0,
            "piecewise_alphas": (0.0, 0.0),
            "piecewise_score": 0.0,
            "phase_coherence": 0.0,
            "spectral_asymmetry": 0.0,
            "multi_scale_fft": 0.0,
            "diffusion_composite": 0.0,
        }


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python fft_spectral.py <image_path>")
        sys.exit(0)

    analyzer = FFTSpectralAnalyzer()
    res = analyzer.analyze(sys.argv[1])

    print(f"\nConfidence    : {res['confidence']:.4f}")
    print(f"HF ratio      : {res['hf_ratio']:.4f}")
    print(f"Falloff α     : {res['falloff_alpha']:.4f}  (natural ≈ −2.2)")
    print(f"Falloff R²    : {res['falloff_r2']:.4f}")
    print(f"\n{res['details']}")

    if res["spectrum_image"] is not None:
        cv2.imwrite("spectrum_vis.jpg", res["spectrum_image"])
        print("Spectrum saved → spectrum_vis.jpg")

    if res["heatmap"] is not None:
        cv2.imwrite("spectral_heatmap.jpg", (res["heatmap"] * 255).astype(np.uint8))
        print("Heatmap saved  → spectral_heatmap.jpg")
