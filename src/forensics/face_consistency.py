"""
Face Consistency Check Module — Deepfake / AI-Image Detection.

Deepfake images and AI-generated portraits exhibit subtle but measurable
inconsistencies in facial regions that real photographs do not:

  1. **Ear / boundary asymmetry** – GAN face synthesisers often fail to
     render ears and hair-face boundaries consistently.
  2. **Eye region spectral noise** – Deepfakes frequently have irregular
     noise patterns around irises and eyelids.
  3. **Left-right facial asymmetry** – Authentic human faces are mildly
     asymmetric; AI generators tend to produce either hyper-symmetric or
     randomly inconsistent faces.
  4. **Skin texture frequency** – Natural skin has a characteristic
     mid-frequency texture; AI-generated skin is often either too smooth
     or too noisy.
  5. **Local gradient inconsistency** – Region edges around the face
     boundary (jaw, temples) often show blending artefacts in deepfakes.

Falls back gracefully when no face is detected.
"""

import cv2
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

try:
    from .heatmap_utils import finalize_heatmap
except ImportError:
    from heatmap_utils import finalize_heatmap

try:
    from .face_detection import FaceDetector
except ImportError:
    from face_detection import FaceDetector


class FaceConsistencyAnalyzer:
    """
    Analyses facial regions for consistency anomalies indicative of deepfakes.

    Strategy
    --------
    - Uses MTCNN/MediaPipe face detection when available, with Haar as fallback.
    - For each detected face, computes left-right symmetry, local texture,
      gradient consistency, and eye-region noise.
    - Falls back to whole-image texture analysis when no face is found.
    """

    # Minimum face size (pixels) to analyse
    _MIN_FACE_PX = 48

    def __init__(self):
        self._eye_cascade  = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
        self._face_detector = FaceDetector()
        self._face_detector_backend = self._face_detector.primary_backend

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, image_path: str) -> Dict[str, Any]:
        """
        Analyse an image for face consistency anomalies.

        Returns
        -------
        dict
            confidence : float [0, 1]
            heatmap         : np.ndarray H×W float32 [0, 1]
            details         : str
            faces_found     : int
        """
        try:
            img = cv2.imread(image_path)
            if img is None:
                return self._error_result("Could not read image.")

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h, w = img.shape[:2]

            faces = self._detect_faces(img, gray)
            heatmap = np.zeros((h, w), dtype=np.float32)

            if not faces:
                # No face detected → whole-image texture check only
                score = self._whole_image_texture_score(gray)
                heatmap = self._texture_heatmap(gray, (h, w))
                details = (
                    f"Face Consistency Score: {score*100:.1f}%\n"
                    "  No faces detected — fallback to full-image texture analysis.\n"
                    + self._interpret(score, faces_found=0)
                )
                return {
                    'confidence': float(np.clip(score, 0, 1)),
                    'heatmap':         heatmap,
                    'details':         details,
                    'faces_found':     0,
                }

            face_scores  = []
            face_details = []

            for (fx, fy, fw, fh) in faces:
                if fw < self._MIN_FACE_PX or fh < self._MIN_FACE_PX:
                    continue

                face_roi  = img[fy:fy+fh, fx:fx+fw]
                gray_roi  = gray[fy:fy+fh, fx:fx+fw]

                asym_score      = self._asymmetry_score(gray_roi)
                texture_score   = self._skin_texture_score(gray_roi)
                gradient_score  = self._boundary_gradient_score(gray_roi)
                eye_noise_score = self._eye_noise_score(gray_roi, gray, fx, fy, fw, fh)

                face_score = (
                    0.30 * asym_score +
                    0.25 * texture_score +
                    0.25 * gradient_score +
                    0.20 * eye_noise_score
                )
                face_score = float(np.clip(face_score, 0.0, 1.0))
                face_scores.append(face_score)

                # Paint heatmap over face region
                face_hm = self._face_region_heatmap(gray_roi, (fh, fw))
                heatmap[fy:fy+fh, fx:fx+fw] = np.maximum(
                    heatmap[fy:fy+fh, fx:fx+fw],
                    face_hm * face_score
                )

                face_details.append(
                    f"  Face at ({fx},{fy}) {fw}×{fh}px → "
                    f"asym={asym_score:.2f} tex={texture_score:.2f} "
                    f"grad={gradient_score:.2f} eye_noise={eye_noise_score:.2f} "
                    f"→ score={face_score:.2f}"
                )

            if not face_scores:
                overall = self._whole_image_texture_score(gray)
            else:
                overall = float(np.mean(face_scores))

            # Robust post-processing keeps regions localized while removing block edges.
            heatmap = finalize_heatmap(
                heatmap,
                target_shape=(h, w),
                blur_ratio=0.01,
                lower_pct=4.0,
                upper_pct=99.0,
                gamma=0.9,
            )

            details = (
                f"Face Consistency Score: {overall*100:.1f}%\n"
                f"  Faces found: {len(face_scores)}\n"
                + "\n".join(face_details) + "\n"
                + self._interpret(overall, faces_found=len(face_scores))
            )

            return {
                'confidence': float(np.clip(overall, 0, 1)),
                'heatmap':         heatmap.astype(np.float32),
                'details':         details,
                'faces_found':     len(face_scores),
            }

        except Exception as exc:
            return self._error_result(str(exc))

    # ------------------------------------------------------------------
    # Face detection
    # ------------------------------------------------------------------

    def _init_face_detector(self) -> str:
        """
        Initialise the best available deep-learning face detector.
        """
        return self._face_detector.primary_backend
        # ── 1. MediaPipe ──────────────────────────────────────────────────
        try:
            import mediapipe as mp  # noqa: F401
            self._mp_face_detection = (
                mp.solutions.face_detection.FaceDetection(
                    min_detection_confidence=0.35,
                    model_selection=1,
                )
            )
            self._face_detector_backends.append("mediapipe")
        except Exception:
            pass

        # ── 2. MTCNN (facenet-pytorch) ────────────────────────────────────
        try:
            from facenet_pytorch import MTCNN  # noqa: F401
            import torch
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self._mtcnn_detector = MTCNN(
                keep_all=True,
                min_face_size=32,
                device=device,
                post_process=False,
            )
            self._face_detector_backends.insert(0, "mtcnn")
        except Exception:
            pass

        # ── 3. Haar cascade (fallback) ────────────────────────────
        self._haar_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_profileface.xml"
        )
        if not self._haar_detector.empty():
            self._face_detector_backends.append("haar")

        return self._face_detector_backends[0] if self._face_detector_backends else "none"

    def _detect_faces(self, img: np.ndarray, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Return filtered face boxes using the shared detector."""
        return self._face_detector.detect_xywh(img, prominent_ratio=0.40)

    # ------------------------------------------------------------------
    # Per-face metrics
    # ------------------------------------------------------------------

    @staticmethod
    def _soft_band_anomaly(
        value: float,
        inner_low: float,
        inner_high: float,
        outer_low: float,
        outer_high: float,
    ) -> float:
        """
        Return a soft anomaly score for values that should stay near a band.

        Values inside the inner band are treated as natural. Suspicion rises
        gradually outside that band and saturates at the outer limits.
        """
        if inner_low <= value <= inner_high:
            return 0.0

        if value < inner_low:
            denom = max(inner_low - outer_low, 1e-6)
            return float(np.clip((inner_low - value) / denom, 0.0, 1.0))

        denom = max(outer_high - inner_high, 1e-6)
        return float(np.clip((value - inner_high) / denom, 0.0, 1.0))

    @staticmethod
    def _asymmetry_score(gray_roi: np.ndarray) -> float:
        """
        Left-right pixel asymmetry normalised to [0, 1].
        RETUNED for modern generators (v2):
        Real faces: 0.05–0.18; AI hyper-symmetric or inconsistent: outside range.

        KEY INSIGHT: Modern AI generators (Midjourney v5+, SDXL, Flux) produce
        faces that are EITHER hyper-symmetric (uncanny valley) OR have subtle
        left-right inconsistencies in features (ears, eyes, jaw line).
        """
        h, w = gray_roi.shape
        left  = gray_roi[:, :w//2].astype(np.float32)
        right = np.fliplr(gray_roi[:, w//2:w//2*2]).astype(np.float32)

        if left.shape != right.shape:
            right = cv2.resize(right, (left.shape[1], left.shape[0]))

        diff = np.abs(left - right)
        mean_asym = float(diff.mean()) / 255.0  # 0-1

        left_lap = cv2.Laplacian(left, cv2.CV_32F)
        right_lap = cv2.Laplacian(right, cv2.CV_32F)
        left_var = float(left_lap.var())
        right_var = float(right_lap.var())
        texture_ratio = max(left_var, right_var) / (min(left_var, right_var) + 1e-6)

        # Raw intensity asymmetry is highly pose-dependent, so only large values
        # should trigger. Texture imbalance between mirrored halves is more
        # stable for AI face artifacts.
        intensity_score = float(np.clip((mean_asym - 0.17) / 0.10, 0.0, 1.0))
        texture_balance_score = float(np.clip((texture_ratio - 1.20) / 0.80, 0.0, 1.0))

        return float(
            np.clip(
                0.65 * texture_balance_score + 0.35 * intensity_score,
                0.0,
                1.0,
            )
        )

    @staticmethod
    def _skin_texture_score(gray_roi: np.ndarray) -> float:
        """
        Analyse skin texture via Laplacian variance.
        AI skin: too-smooth (low variance) or salt-pepper-noisy (high).
        Natural skin: mid-band variance.
        RETUNED for modern generators (v2).

        KEY INSIGHT: AI-generated skin has characteristic artifacts:
        - Diffusion models: Over-smooth skin with uniform texture (var < 50)
        - GANs: Grainy artifacts from generator noise (var > 2000)
        - Natural skin: Pores, fine lines create mid-range variance (100-1500)
        """
        lap = cv2.Laplacian(gray_roi, cv2.CV_32F)
        var = float(lap.var())

        # Soft scoring works better than a hard zero-band because many generated
        # faces sit near the edge of natural texture rather than in extreme tails.
        return FaceConsistencyAnalyzer._soft_band_anomaly(
            var,
            inner_low=55.0,
            inner_high=320.0,
            outer_low=15.0,
            outer_high=1400.0,
        )

    @staticmethod
    def _boundary_gradient_score(gray_roi: np.ndarray) -> float:
        """
        Detects unnatural blending artefacts along face boundaries.
        Uses Sobel gradients; looks for unusual edge density at the
        periphery of the ROI compared with the interior.
        """
        h, w = gray_roi.shape
        if h < 20 or w < 20:
            return 0.0

        sobel_x = cv2.Sobel(gray_roi.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray_roi.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        grad    = np.sqrt(sobel_x**2 + sobel_y**2)

        margin  = max(5, int(min(h, w) * 0.12))
        # Boundary ring
        boundary_mask = np.zeros_like(grad, dtype=bool)
        boundary_mask[:margin, :]  = True
        boundary_mask[-margin:, :] = True
        boundary_mask[:, :margin]  = True
        boundary_mask[:, -margin:] = True

        interior_mean  = grad[~boundary_mask].mean() + 1e-8
        boundary_mean  = grad[boundary_mask].mean()  + 1e-8
        ratio          = boundary_mean / interior_mean

        return FaceConsistencyAnalyzer._soft_band_anomaly(
            ratio,
            inner_low=0.82,
            inner_high=1.14,
            outer_low=0.55,
            outer_high=1.55,
        )

    def _eye_noise_score(self, gray_roi: np.ndarray,
                         full_gray: np.ndarray,
                         fx: int, fy: int, fw: int, fh: int) -> float:
        """
        Detects noise inconsistency around eye regions using local SNR.
        """
        try:
            eyes = self._eye_cascade.detectMultiScale(
                gray_roi,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(int(fw * 0.10), int(fh * 0.08)),
            )

            if len(eyes) == 0:
                return 0.12  # weak prior only; face detection already succeeded

            snr_values = []
            for (ex, ey, ew, eh) in eyes[:2]:  # only analyse first 2 eyes
                # Map eye coords to full image
                abs_x = fx + ex
                abs_y = fy + ey
                eye_patch = full_gray[abs_y:abs_y+eh, abs_x:abs_x+ew].astype(np.float32)
                if eye_patch.size < 16:
                    continue
                signal = eye_patch.mean()
                noise  = eye_patch.std() + 1e-8
                snr    = signal / noise
                snr_values.append(snr)

            if not snr_values:
                return 0.0

            avg_snr = float(np.mean(snr_values))
            snr_spread = float(np.std(snr_values)) if len(snr_values) > 1 else 0.0

            # Eye mismatch is more discriminative than absolute SNR alone for
            # modern deepfakes, which often render one eye slightly differently.
            avg_score = self._soft_band_anomaly(
                avg_snr,
                inner_low=3.3,
                inner_high=6.8,
                outer_low=2.0,
                outer_high=11.0,
            )
            spread_score = float(np.clip((snr_spread - 0.45) / 1.75, 0.0, 1.0))

            return float(np.clip(0.55 * spread_score + 0.45 * avg_score, 0.0, 1.0))

        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # Heatmaps
    # ------------------------------------------------------------------

    @staticmethod
    def _face_region_heatmap(gray_roi: np.ndarray,
                              out_shape: Tuple[int, int]) -> np.ndarray:
        """
        Simple block-level gradient variance heatmap for a face ROI.
        Returns float32 [0,1] at out_shape resolution.
        """
        bh, bw = max(8, gray_roi.shape[0]//8), max(8, gray_roi.shape[1]//8)
        rows = max(1, gray_roi.shape[0] // bh)
        cols = max(1, gray_roi.shape[1] // bw)
        hm   = np.zeros((rows, cols), dtype=np.float32)

        for r in range(rows):
            for c in range(cols):
                blk = gray_roi[r*bh:(r+1)*bh, c*bw:(c+1)*bw].astype(np.float32)
                lap = cv2.Laplacian(blk, cv2.CV_32F)
                hm[r, c] = float(np.clip(lap.var() / 3000.0, 0, 1))

        return finalize_heatmap(
            hm,
            target_shape=out_shape,
            blur_ratio=0.015,
            lower_pct=3.0,
            upper_pct=99.0,
            gamma=0.92,
        )

    @staticmethod
    def _texture_heatmap(gray: np.ndarray,
                          out_shape: Tuple[int, int],
                          block_size: int = 64) -> np.ndarray:
        """Whole-image texture heatmap for the no-face fallback."""
        h, w = gray.shape
        rows = max(1, h // block_size)
        cols = max(1, w // block_size)
        hm   = np.zeros((rows, cols), dtype=np.float32)

        for r in range(rows):
            for c in range(cols):
                blk = gray[r*block_size:(r+1)*block_size,
                           c*block_size:(c+1)*block_size].astype(np.float32)
                lap = cv2.Laplacian(blk, cv2.CV_32F)
                hm[r, c] = float(np.clip(lap.var() / 3000.0, 0, 1))

        return finalize_heatmap(
            hm,
            target_shape=out_shape,
            blur_ratio=0.015,
            lower_pct=3.0,
            upper_pct=99.0,
            gamma=0.92,
        )

    # ------------------------------------------------------------------
    # Fallback (no face detected)
    # ------------------------------------------------------------------

    @staticmethod
    def _whole_image_texture_score(gray: np.ndarray) -> float:
        """Global texture anomaly score when no face is found."""
        lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
        var = float(lap.var())
        if var < 15.0:
            return min(1.0, 1.0 - var/15.0)
        elif var > 4000.0:
            return min(1.0, (var - 4000.0) / 4000.0)
        return 0.05  # neutral when no face, no extremes

    # ------------------------------------------------------------------
    # Interpretations
    # ------------------------------------------------------------------

    @staticmethod
    def _interpret(score: float, faces_found: int) -> str:
        if faces_found == 0:
            prefix = "No human face detected — performing texture-only check. "
        else:
            prefix = f"{faces_found} face(s) analysed. "

        if score > 0.60:
            return prefix + "⚠️ High facial inconsistency — strong deepfake indicators."
        elif score > 0.30:
            return prefix + "⚡ Moderate inconsistency — possible AI face generation or heavy editing."
        else:
            return prefix + "✅ Face regions appear consistent with authentic photography."

    # ------------------------------------------------------------------
    # Error helper
    # ------------------------------------------------------------------

    @staticmethod
    def _error_result(msg: str) -> Dict[str, Any]:
        return {
            'confidence': 0.0,
            'heatmap':         None,
            'details':         f"Face Consistency analysis failed: {msg}",
            'faces_found':     0,
        }
