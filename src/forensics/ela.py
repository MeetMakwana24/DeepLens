"""
Error Level Analysis (ELA) Module for deepfake / AI-image detection.

ELA highlights compression inconsistencies by re-saving an image as JPEG and
measuring the difference from the original. In this project we treat two
different suspicious patterns as useful:

1. Uniformly low error: often seen in synthetic images that lack a natural
   camera/compression history.
2. Localized high error: often seen in edited or composited regions.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from scipy.stats import entropy

try:
    from .heatmap_utils import finalize_heatmap
except ImportError:
    from heatmap_utils import finalize_heatmap


class ELAAnalyzer:
    """
    Error Level Analysis for detecting edited regions and synthetic imagery.

    Parameters
    ----------
    quality : int
        JPEG quality to use for re-compression. If omitted for JPEG inputs,
        the module estimates the source quality and recompresses slightly lower.
    block_size : int
        Block size for local variance analysis.
    """

    def __init__(self, quality: int | None = None, block_size: int = 32):
        self.quality = quality
        self.block_size = block_size
        self._image_ext: str = ""

    def _estimate_jpeg_quality(self, image: np.ndarray) -> int:
        """Estimate JPEG quality from DCT coefficient distribution."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape
        h8 = (h // 8) * 8
        w8 = (w // 8) * 8
        gray = gray[:h8, :w8]

        if h8 < 16 or w8 < 16:
            return 85

        gray_norm = gray / 255.0
        dct_coeffs = np.zeros_like(gray)
        for i in range(0, h8, 8):
            for j in range(0, w8, 8):
                block = gray_norm[i : i + 8, j : j + 8]
                dct_block = cv2.dct(block)
                dct_coeffs[i : i + 8, j : j + 8] = dct_block

        ac_coeffs = dct_coeffs[:, 1:]
        ac_flat = ac_coeffs.ravel()
        ac_nz = ac_flat[np.abs(ac_flat) > 1e-6]
        if len(ac_nz) < 100:
            return 85

        coeff_entropy = entropy(np.abs(ac_nz), base=2)
        dc_variance = float(np.var(dct_coeffs[::8, ::8]))

        quant_tables = {
            50: {"high": 16, "low": 3, "var": 50, "entropy": 2.5},
            60: {"high": 14, "low": 2.5, "var": 80, "entropy": 3.0},
            70: {"high": 12, "low": 2, "var": 150, "entropy": 3.5},
            75: {"high": 10, "low": 1.8, "var": 250, "entropy": 4.0},
            80: {"high": 8, "low": 1.5, "var": 400, "entropy": 4.5},
            85: {"high": 6, "low": 1.2, "var": 600, "entropy": 5.0},
            90: {"high": 4, "low": 0.8, "var": 1000, "entropy": 5.5},
            95: {"high": 2, "low": 0.5, "var": 2000, "entropy": 6.5},
        }

        quality_scores = {}
        for q, params in quant_tables.items():
            score = 0.0
            for c in ac_nz:
                expected_step = params["high"] if abs(c) > 5 else params["low"]
                nearest_q = abs(c) / expected_step
                nearest_q = max(0.5, min(2.0, nearest_q))
                score += abs(np.log2(nearest_q + 1e-6))

            avg_error = score / len(ac_nz)
            var_diff = abs(dc_variance - params["var"]) / params["var"]
            entropy_diff = abs(coeff_entropy - params["entropy"])
            quality_scores[q] = avg_error * 0.6 + var_diff * 0.2 + entropy_diff * 0.2

        best_quality = min(quality_scores, key=quality_scores.get)
        return int(np.clip(best_quality, 50, 98))

    def analyze(self, image_path: str) -> Dict[str, Any]:
        """Perform Error Level Analysis on the given image."""
        try:
            original = cv2.imread(image_path)
            if original is None:
                return self._error_result("Could not read image.")

            ext = os.path.splitext(image_path)[1].lower()
            self._image_ext = ext
            is_lossless = ext in (".png", ".bmp", ".tiff", ".tif", ".webp")
            is_jpeg = ext in (".jpg", ".jpeg")

            h, w = original.shape[:2]

            if is_jpeg and self.quality is None:
                estimated_quality = self._estimate_jpeg_quality(original)
                recompress_quality = max(50, estimated_quality - 10)
            elif self.quality is not None:
                estimated_quality = self.quality
                recompress_quality = self.quality
            else:
                estimated_quality = 95
                recompress_quality = 85

            ela_weight = 0.3 if is_lossless else 1.0

            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp_path = tmp.name

            try:
                cv2.imwrite(tmp_path, original, [cv2.IMWRITE_JPEG_QUALITY, recompress_quality])
                recompressed = cv2.imread(tmp_path)
                if recompressed is None:
                    return self._error_result("Could not read re-compressed image.")

                orig_float = original.astype(np.float32)
                recomp_float = recompressed.astype(np.float32)
                error = np.abs(orig_float - recomp_float)

                # Channel-mean error is less biased toward natural texture than channel max.
                error_gray = np.mean(error, axis=2)
                error_normalized = np.clip(error_gray, 0, 255).astype(np.uint8)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

            error_mean = float(np.mean(error_gray))
            error_std = float(np.std(error_gray))
            block_variance = self._compute_block_variance(error_gray)
            benford_score, benford_distance = self._benford_score(original)
            is_screenshot, screenshot_score = self._detect_screenshot(original)

            if is_screenshot:
                ela_weight = min(ela_weight, 0.25)

            # Low ELA mean is only suspicious when paired with spatial uniformity.
            # This prevents pristine real photos from scoring high simply because
            # they recompress cleanly.
            if is_lossless:
                low_error_score = float(np.clip((4.0 - error_mean) / 4.0, 0.0, 1.0))
            elif is_screenshot:
                low_error_score = float(np.clip((2.2 - error_mean) / 4.4, 0.0, 0.55))
            else:
                low_error_score = float(np.clip((2.2 - error_mean) / 2.2, 0.0, 1.0))

            uniformity_score = float(np.clip((30.0 - block_variance) / 30.0, 0.0, 1.0))
            uniform_low_error_score = float(
                np.clip(low_error_score * (0.20 + 0.80 * uniformity_score), 0.0, 1.0)
            )

            high_error_score = float(np.clip((error_mean - 22.0) / 45.0, 0.0, 1.0))
            localized_variance_score = float(
                np.clip((block_variance - 260.0) / 700.0, 0.0, 1.0)
            )
            edge_score = self._edge_concentration_score(error_gray)
            edit_signature = float(
                np.clip(
                    0.55 * localized_variance_score
                    + 0.25 * high_error_score
                    + 0.20 * edge_score,
                    0.0,
                    1.0,
                )
            )

            # Benford is supporting evidence only; it should not dominate ELA by itself.
            support_score = float(
                np.clip(
                    benford_score * max(uniform_low_error_score, edit_signature),
                    0.0,
                    1.0,
                )
            )

            if is_lossless:
                confidence = float(
                    np.clip(
                        0.72 * uniform_low_error_score
                        + 0.18 * edit_signature
                        + 0.10 * support_score,
                        0.0,
                        1.0,
                    )
                )
                if error_mean < 2.0 and block_variance < 20.0:
                    confidence = max(confidence, 0.55)
            elif is_screenshot:
                confidence = float(
                    np.clip(
                        0.40 * uniform_low_error_score
                        + 0.45 * edit_signature
                        + 0.15 * support_score,
                        0.0,
                        1.0,
                    )
                )
            else:
                confidence = float(
                    np.clip(
                        0.58 * uniform_low_error_score
                        + 0.32 * edit_signature
                        + 0.10 * support_score,
                        0.0,
                        1.0,
                    )
                )

            heatmap = self._generate_heatmap(error_gray, (h, w))
            ela_image = cv2.applyColorMap(error_normalized, cv2.COLORMAP_JET)
            details = self._build_details(
                confidence,
                error_mean,
                error_std,
                block_variance,
                edge_score,
                benford_score,
                benford_distance,
                estimated_quality,
                recompress_quality,
                is_lossless,
                is_screenshot,
                screenshot_score,
                ela_weight,
            )

            return {
                "confidence": confidence,
                "heatmap": heatmap,
                "details": details,
                "ela_image": ela_image,
                "error_mean": error_mean,
                "error_std": error_std,
                "block_variance": block_variance,
                "uniform_low_error_score": uniform_low_error_score,
                "edit_signature": edit_signature,
                "benford_score": benford_score,
                "benford_distance": benford_distance,
                "estimated_quality": estimated_quality,
                "recompress_quality": recompress_quality,
                "format": "lossless" if is_lossless else "jpeg",
                "is_screenshot": is_screenshot,
                "screenshot_score": round(screenshot_score, 4),
                "ela_weight": ela_weight,
            }
        except Exception as exc:
            return self._error_result(str(exc))

    def _detect_screenshot(self, image: np.ndarray) -> Tuple[bool, float]:
        """Detect if image is likely a screenshot based on visual characteristics."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

        flat_ratio = self._compute_flat_region_ratio(gray)
        edge_density = self._compute_edge_density(gray)
        noise_level = self._estimate_noise_level(gray)

        if edge_density < 0.10:
            return False, 0.0

        screenshot_score = (
            0.35 * flat_ratio
            + 0.30 * edge_density
            + 0.35 * (1.0 - noise_level)
        )
        return screenshot_score > 0.55, float(screenshot_score)

    def _compute_flat_region_ratio(self, gray: np.ndarray) -> float:
        """Compute ratio of image that is relatively flat."""
        local_mean = cv2.blur(gray, (7, 7))
        local_sq_mean = cv2.blur(gray ** 2, (7, 7))
        local_var = np.maximum(local_sq_mean - local_mean ** 2, 0)
        return float(np.mean(local_var < 25.0))

    def _compute_edge_density(self, gray: np.ndarray) -> float:
        """Compute density of sharp edges."""
        gray_uint8 = np.clip(gray, 0, 255).astype(np.uint8) if gray.dtype != np.uint8 else gray
        edges = cv2.Canny(gray_uint8, 50, 150)
        return min(float(np.mean(edges > 0)) * 5.0, 1.0)

    def _estimate_noise_level(self, gray: np.ndarray) -> float:
        """Estimate sensor noise level."""
        h, w = gray.shape
        if h < 64 or w < 64:
            return 0.5

        gray_small = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
        dct = cv2.dct(gray_small / 255.0)
        high_freq_energy = np.mean(np.abs(dct[32:, 32:]))
        return float(np.clip(high_freq_energy * 50, 0, 1))

    def _compute_block_variance(self, error_gray: np.ndarray) -> float:
        """Compute spatial variance of error levels across blocks."""
        h, w = error_gray.shape
        bs = self.block_size

        n_blocks_h = max(1, h // bs)
        n_blocks_w = max(1, w // bs)

        block_means = []
        for i in range(n_blocks_h):
            for j in range(n_blocks_w):
                block = error_gray[i * bs : (i + 1) * bs, j * bs : (j + 1) * bs]
                if block.size > 0:
                    block_means.append(float(np.mean(block)))

        if len(block_means) < 2:
            return 0.0

        return float(np.var(block_means))

    def _benford_score(self, image: np.ndarray) -> Tuple[float, float]:
        """Compare DCT leading digits against Benford's law."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
        dct = cv2.dct(gray / 255.0)
        coeffs = np.abs(dct).ravel()
        coeffs = coeffs[coeffs > 1e-4]

        if coeffs.size < 32:
            return 0.0, 0.0

        magnitudes = np.maximum(coeffs, 1e-10)
        log_mag = np.log10(magnitudes)
        fractional = log_mag - np.floor(log_mag)
        leading_digits = np.floor(10 ** fractional).astype(np.int32)
        leading_digits = np.clip(leading_digits, 1, 9)

        counts = np.bincount(leading_digits, minlength=10)[1:10].astype(np.float32)
        observed = counts / (counts.sum() + 1e-8)
        expected = np.log10(1 + 1 / np.arange(1, 10, dtype=np.float32))
        distance = float(np.sum(np.abs(observed - expected)))
        score = float(np.clip(distance / 0.60, 0.0, 1.0))
        return score, distance

    def _edge_concentration_score(self, error_gray: np.ndarray) -> float:
        """Detect if ELA error is concentrated at edges."""
        gx = cv2.Sobel(error_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(error_gray, cv2.CV_32F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(gx ** 2 + gy ** 2)

        mean_error = np.mean(error_gray) + 1e-8
        mean_gradient = np.mean(gradient_mag) + 1e-8
        ratio = mean_gradient / (mean_error * 10 + 1e-8)

        if ratio > 2.0:
            return float(np.clip((ratio - 2.0) / 3.0, 0, 1))
        return 0.0

    def _generate_heatmap(self, error_gray: np.ndarray, orig_shape: Tuple[int, int]) -> np.ndarray:
        """Generate a spatial heatmap from error levels."""
        h, w = orig_shape
        err = error_gray.astype(np.float32)

        local_mean = cv2.GaussianBlur(err, (9, 9), 0)
        local_sq = cv2.GaussianBlur(err * err, (9, 9), 0)
        local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 0.0))
        local_z = np.maximum((err - local_mean) / (local_std + 1e-6), 0.0)

        abs_map = finalize_heatmap(err, target_shape=(h, w), blur_ratio=0.012, gamma=0.9)
        local_map = finalize_heatmap(local_z, target_shape=(h, w), blur_ratio=0.01, gamma=0.95)
        heatmap = 0.70 * abs_map + 0.30 * local_map
        return finalize_heatmap(heatmap, target_shape=(h, w), blur_ratio=0.01, gamma=0.9)

    def _build_details(
        self,
        confidence: float,
        error_mean: float,
        error_std: float,
        block_variance: float,
        edge_score: float,
        benford_score: float,
        benford_distance: float,
        estimated_quality: int,
        recompress_quality: int,
        is_lossless: bool,
        is_screenshot: bool,
        screenshot_score: float,
        ela_weight: float,
    ) -> str:
        """Build a human-readable details string."""
        ext = getattr(self, "_image_ext", "").lstrip(".")
        if is_lossless:
            ext_label = ext.upper() if ext else "Lossless"
            format_str = f"{ext_label} (lossless)"
        else:
            format_str = f"JPEG (Q{estimated_quality})"
        if is_screenshot:
            format_str += " [SCREENSHOT]"

        lines = [
            f"Error Level Analysis Score: {confidence * 100:.1f}%",
            f"  Format: {format_str}, ELA weight: {ela_weight:.2f}",
            f"  Screenshot score: {screenshot_score:.3f}",
            f"  Mean Error Level  : {error_mean:.2f}",
            f"  Error Std Dev     : {error_std:.2f}",
            f"  Block Variance    : {block_variance:.2f}",
            f"  Edge Concentration: {edge_score:.3f}",
            f"  Benford Score     : {benford_score:.3f}",
            f"  Benford Distance  : {benford_distance:.3f}",
            f"  Recompress Quality: {recompress_quality}",
        ]

        if is_screenshot:
            if error_mean > 22.0 or block_variance > 300:
                verdict = "Screenshot with localized compression anomalies."
            elif error_mean < 2.0 and block_variance < 30:
                verdict = "Uniformly low error suggests synthetic or regenerated screen content."
            else:
                verdict = "Screenshot detected; ELA confidence is intentionally conservative."
        elif is_lossless:
            if error_mean < 2.0 and block_variance < 20.0:
                verdict = "Uniformly low error plus low variance is a strong synthetic signature."
            elif error_mean > 22.0 or block_variance > 300:
                verdict = "Localized compression anomalies suggest editing on a lossless image."
            else:
                verdict = "Lossless image analyzed for uniformity and localized edit signals."
        elif error_mean < 2.2 and block_variance < 30.0:
            verdict = "Suspiciously uniform low error suggests synthetic generation."
        elif error_mean > 22.0 or block_variance > 300:
            verdict = "Localized high-error regions suggest editing or recompression artifacts."
        elif confidence < 0.2:
            verdict = "Normal ELA distribution is consistent with a real image."
        else:
            verdict = "Moderate ELA anomalies detected; combine with other forensic modules."

        lines.append("")
        lines.append(verdict)
        return "\n".join(lines)

    def _error_result(self, msg: str) -> Dict[str, Any]:
        """Return an error result dict."""
        return {
            "confidence": 0.0,
            "heatmap": None,
            "details": f"ELA analysis failed: {msg}",
            "ela_image": None,
            "error_mean": 0.0,
            "error_std": 0.0,
            "block_variance": 0.0,
            "uniform_low_error_score": 0.0,
            "edit_signature": 0.0,
            "benford_score": 0.0,
            "benford_distance": 0.0,
            "estimated_quality": 85,
            "recompress_quality": 75,
            "format": "unknown",
            "is_screenshot": False,
            "screenshot_score": 0.0,
            "ela_weight": 1.0,
        }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ela.py <image_path>")
        raise SystemExit(0)

    analyzer = ELAAnalyzer()
    res = analyzer.analyze(sys.argv[1])

    print(f"\nConfidence    : {res['confidence']:.4f}")
    print(f"Mean Error    : {res['error_mean']:.2f}")
    print(f"Block Variance: {res['block_variance']:.2f}")
    print(f"\n{res['details']}")

    if res["ela_image"] is not None:
        cv2.imwrite("ela_visualization.jpg", res["ela_image"])
        print("\nELA visualization saved -> ela_visualization.jpg")

    if res["heatmap"] is not None:
        cv2.imwrite("ela_heatmap.jpg", (res["heatmap"] * 255).astype(np.uint8))
        print("Heatmap saved -> ela_heatmap.jpg")
