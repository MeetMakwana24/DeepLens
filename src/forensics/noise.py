"""
Noise Analysis Module for Deepfake/AI-Generated Image Detection
================================================================

This module implements an enhanced PRNU (Photo Response Non-Uniformity) and
noise distribution analyzer for detecting AI-generated and manipulated images.

Key improvements over basic PRNU analysis:
- Adaptive multi-scale SRM (Steganalysis Rich Model) filters
- Content-aware kernel weight normalization
- Resolution-adaptive block sizing
- Robust JPEG quality estimation using DCT histogram analysis
- Improved statistical tests with Anderson-Darling for tail sensitivity
- Adaptive correlation thresholds based on image characteristics
- Comprehensive input validation and error handling
"""

import cv2
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import kurtosis, skew, kstest, norm, anderson
from typing import Tuple, Optional, Dict, Any, List
import warnings

try:
    from .heatmap_utils import finalize_heatmap
except ImportError:
    from heatmap_utils import finalize_heatmap


# ---------------------------------------------------------------------------
# Adaptive Multi-Scale SRM (Steganalysis Rich Model) filter bank
# ---------------------------------------------------------------------------

_SRM_KERNELS: List[np.ndarray] = [
    # sq3x3 — 3×3 square average prediction (normalized to unit L1 norm)
    np.array([[1,  1,  1], [1, -8,  1], [1,  1,  1]], dtype=np.float32) / 8.0,
    # edge3x3 — 3×3 Laplacian edge residual
    np.array([[ 0, -1,  0], [-1,  4, -1], [ 0, -1,  0]], dtype=np.float32) / 4.0,
    # linear5 — 5-tap linear prediction
    np.array([[-1, 2, -2,  2, -1]], dtype=np.float32).reshape(1, 5) / 2.0,
    # diag3x3 — 3×3 diagonal prediction
    np.array([[ 1,  0,  1], [ 0, -4,  0], [ 1,  0,  1]], dtype=np.float32) / 4.0,
]

# Multi-scale kernels with base weights for adaptive normalization
_MULTI_SCALE_KERNELS_BASE: List[Dict] = [
    # Fine-scale (3×3) — high-frequency sensor noise in flat regions
    {'size': 3, 'kernel': np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32), 'base_weight': 1.0},
    {'size': 3, 'kernel': np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32), 'base_weight': 0.25},
    {'size': 3, 'kernel': np.array([[1, 0, 1], [0, -4, 0], [1, 0, 1]], dtype=np.float32), 'base_weight': 0.25},
    # Mid-scale (5×5) — mid-frequency texture artifacts
    {'size': 5, 'kernel': np.array([[1]*5, [1]*5, [1, 1, -24, 1, 1], [1]*5, [1]*5], dtype=np.float32), 'base_weight': 1.0/24.0},
    {'size': 5, 'kernel': np.array([[-1]*5, [-1, -1, 6, -1, -1], [-1, -1, 6, -1, -1], [-1, -1, 6, -1, -1], [-1]*5], dtype=np.float32), 'base_weight': 1.0/6.0},
    # Coarse-scale (7×7) — structural/upsampling artifacts near edges
    {'size': 7, 'kernel': np.ones((7, 7), dtype=np.float32) * -1, 'base_weight': 1.0/48.0},
]
# Fix coarse kernel center value
_MULTI_SCALE_KERNELS_BASE[5]['kernel'][3, 3] = -48.0


class NoiseAnalyzer:
    """
    Enhanced PRNU and noise distribution analyzer for deepfake detection.

    The analyzer combines traditional PRNU fingerprint analysis with modern
    noise distribution statistics to detect AI-generated content that lacks
    natural sensor noise patterns.

    Parameters
    ----------
    block_size : int, optional
        Base block size for local analysis. Actual block size scales with
        image resolution (default: 64).
    min_image_dim : int, optional
        Minimum image dimension for reliable analysis (default: 256).
        Images smaller than this return a low-confidence result.
    """

    # Validated thresholds based on empirical analysis - RETUNED for modern generators
    _KURTOSIS_NORMAL_RANGE = (-0.3, 0.8)  # Tightened from (-0.5, 1.5) for better detection
    _SKEW_NORMAL_RANGE = (-0.2, 0.2)      # Tightened from (-0.3, 0.3)
    _KS_PVALUE_THRESHOLD = 0.05           # Below this = non-Gaussian
    _CORRELATION_BASELINE = 0.20          # Increased from 0.15 for better discrimination
    _JPEG_BLOCKINESS_THRESHOLD = 1.15     # Ratio indicating visible JPEG artifacts

    # Resolution scaling parameters
    _MIN_IMAGE_DIM = 256
    _TARGET_BLOCKS_PER_DIM = 16
    _MIN_BLOCK_SIZE = 24
    _MAX_BLOCK_SIZE = 160

    def __init__(self, block_size: Optional[int] = None, min_image_dim: int = 256):
        self._base_block_size = block_size
        self._min_image_dim = min_image_dim
        self._srm_kernels = _SRM_KERNELS
        self._multi_scale_kernels = _MULTI_SCALE_KERNELS_BASE.copy()

    # ------------------------------------------------------------------
    # Image validation and preprocessing
    # ------------------------------------------------------------------

    def _validate_image(self, img: np.ndarray) -> Tuple[bool, str]:
        """Validate image meets minimum requirements for analysis."""
        if img is None:
            return False, "Image could not be loaded"
        if img.ndim != 3 or img.shape[2] != 3:
            return False, f"Expected 3-channel image, got {img.ndim}D with {img.shape[2] if img.ndim == 3 else 'N/A'} channels"
        if img.shape[0] < self._min_image_dim or img.shape[1] < self._min_image_dim:
            return False, f"Image too small ({img.shape[1]}x{img.shape[0]}), minimum {self._min_image_dim}x{self._min_image_dim} required"
        return True, ""

    def _compute_adaptive_block_size(self, height: int, width: int) -> int:
        """
        Compute block size that scales with image resolution.

        This ensures consistent analysis across different image sizes,
        from thumbnails to high-resolution photos.
        """
        min_dim = min(height, width)
        target_block_size = min_dim // self._TARGET_BLOCKS_PER_DIM
        return int(np.clip(target_block_size, self._MIN_BLOCK_SIZE, self._MAX_BLOCK_SIZE))

    # ------------------------------------------------------------------
    # Adaptive SRM residual extraction with content-aware normalization
    # ------------------------------------------------------------------

    def _compute_local_features(self, channel: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Compute local image characteristics for adaptive filtering.

        Returns dict with:
            - variance: local variance (flat vs textured regions)
            - edge_strength: Sobel-based edge magnitude
            - texture: Laplacian variance for texture quantification
            - brightness: local mean for exposure-aware weighting
        """
        # Local variance using sliding window
        local_mean = uniform_filter(channel, size=5)
        local_sq_mean = uniform_filter(channel ** 2, size=5)
        local_var = np.maximum(local_sq_mean - local_mean ** 2, 1e-10)

        # Edge strength using Sobel operators
        sobel_x = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3)
        edge_strength = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

        # Texture measure using Laplacian variance
        laplacian = cv2.Laplacian(channel, cv2.CV_32F, ksize=3)
        texture = np.abs(laplacian)

        # Brightness for exposure-aware weighting
        brightness = uniform_filter(channel, size=15)

        return {
            'variance': local_var,
            'edge_strength': edge_strength,
            'texture': texture,
            'brightness': brightness,
        }

    def _compute_adaptive_kernel_weights(
        self,
        features: Dict[str, np.ndarray],
        image_characteristics: Dict[str, float]
    ) -> np.ndarray:
        """
        Compute content-adaptive weights for multi-scale kernels.

        Weights are normalized based on:
        - Local variance (flat regions → higher fine-scale weight)
        - Edge strength (strong edges → higher coarse-scale weight)
        - Image brightness (underexposed → noise-aware weighting)
        - Compression level (high compression → reduced high-frequency weight)

        Returns
        -------
        weights : np.ndarray of shape (3, H, W)
            Per-pixel weights for [fine, mid, coarse] scales
        """
        var = features['variance']
        edge = features['edge_strength']
        brightness = features['brightness']
        compression = image_characteristics.get('compression', 0.0)

        # Normalize features to [0, 1] range for consistent weighting
        var_norm = (var - var.min()) / (var.max() - var.min() + 1e-10)
        edge_norm = (edge - edge.min()) / (edge.max() - edge.min() + 1e-10)
        brightness_norm = (brightness - brightness.min()) / (brightness.max() - brightness.min() + 1e-10)

        # Compute scale weights with compression-aware adjustment
        # Fine scale: favored in flat, low-compression regions
        fine_weight = np.exp(-2.0 * var_norm) * (1.0 - edge_norm) * (1.0 - compression * 0.5)

        # Mid scale: balanced weight for textured regions
        mid_weight = (1.0 - np.exp(-3.0 * var_norm)) * edge_norm + np.exp(-3.0 * var_norm) * (1.0 - edge_norm)

        # Coarse scale: favored near edges and in compressed images
        coarse_weight = edge_norm * (1.0 + compression * 0.3)

        # Stack and normalize weights to sum to 1
        weights = np.stack([fine_weight, mid_weight, coarse_weight], axis=0)
        weight_sum = weights.sum(axis=0, keepdims=True) + 1e-10
        weights = weights / weight_sum

        return weights

    def _srm_residual_single(
        self,
        channel: np.ndarray,
        image_characteristics: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        """
        Apply adaptive multi-scale SRM kernel bank to one channel.

        Parameters
        ----------
        channel : np.ndarray
            Single color channel as float32 in [0, 1]
        image_characteristics : dict, optional
            Pre-computed image characteristics for adaptive weighting

        Returns
        -------
        residual : np.ndarray
            Noise residual as float32, same shape as input
        """
        if image_characteristics is None:
            image_characteristics = {}

        features = self._compute_local_features(channel)
        scale_weights = self._compute_adaptive_kernel_weights(features, image_characteristics)

        # Apply base SRM kernels and combine
        base_responses = []
        for kernel in self._srm_kernels:
            response = cv2.filter2D(channel, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
            base_responses.append(response)
        base_combined = np.median(base_responses, axis=0)  # Robust combination

        # Apply multi-scale kernels with adaptive weights
        scale_responses = []
        for i, ms_kernel in enumerate(self._multi_scale_kernels):
            kernel = ms_kernel['kernel']
            base_weight = ms_kernel['base_weight']

            # Apply content-adaptive normalization
            kernel_norm = np.abs(kernel).sum() + 1e-10
            normalized_kernel = kernel / kernel_norm * base_weight

            response = cv2.filter2D(channel, -1, normalized_kernel, borderType=cv2.BORDER_REFLECT_101)
            scale_responses.append(response)

        # Group responses by scale and apply adaptive weights
        fine_responses = np.stack(scale_responses[:3], axis=0).mean(axis=0)
        mid_responses = np.stack(scale_responses[3:5], axis=0).mean(axis=0)
        coarse_responses = scale_responses[5]

        # Weighted combination using adaptive weights
        fused = (
            scale_weights[0] * fine_responses +
            scale_weights[1] * mid_responses +
            scale_weights[2] * coarse_responses
        )

        # Combine with base SRM response (30% base, 70% adaptive)
        combined = 0.3 * base_combined + 0.7 * fused

        # Edge-aware suppression to avoid artifacts at strong boundaries
        edge_mask = np.exp(-10.0 * features['edge_strength'] / (features['edge_strength'].max() + 1e-10))
        combined = combined * edge_mask

        # Preserve sign from primary SRM response
        sign = np.sign(base_combined)
        sign[sign == 0] = 1.0

        return (sign * np.abs(combined)).astype(np.float32)

    def _srm_residual_batch(
        self,
        channels: np.ndarray,
        image_characteristics: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        """Apply SRM residual extraction to all color channels."""
        return np.stack([
            self._srm_residual_single(channels[c], image_characteristics)
            for c in range(channels.shape[0])
        ], axis=0)

    # ------------------------------------------------------------------
    # Block-NCC correlation analysis
    # ------------------------------------------------------------------

    def _block_ncc(self, fingerprint: np.ndarray, residual: np.ndarray) -> np.ndarray:
        """
        Compute block-level Normalized Cross-Correlation between PRNU
        fingerprint and noise residual.

        Low NCC values indicate spatial inconsistency typical of AI-generated
        content or spliced regions.
        """
        h, w = fingerprint.shape
        bs = self.block_size

        # Pad to multiple of block size
        pad_h = (bs - h % bs) % bs
        pad_w = (bs - w % bs) % bs
        fp_pad = np.pad(fingerprint, ((0, pad_h), (0, pad_w)), mode='reflect')
        res_pad = np.pad(residual, ((0, pad_h), (0, pad_w)), mode='reflect')

        # Reshape into blocks
        nh, nw = fp_pad.shape
        rows, cols = nh // bs, nw // bs

        fp_blocks = fp_pad.reshape(rows, bs, cols, bs).swapaxes(1, 2).reshape(rows, cols, -1)
        res_blocks = res_pad.reshape(rows, bs, cols, bs).swapaxes(1, 2).reshape(rows, cols, -1)

        # Compute NCC for each block
        fp_centered = fp_blocks - fp_blocks.mean(axis=2, keepdims=True)
        res_centered = res_blocks - res_blocks.mean(axis=2, keepdims=True)

        numerator = (fp_centered * res_centered).sum(axis=2)
        denominator = (
            np.linalg.norm(fp_centered, axis=2) *
            np.linalg.norm(res_centered, axis=2) + 1e-10
        )

        return numerator / denominator

    def _compute_ncc_anomaly_score(
        self,
        z_scores: np.ndarray,
        block_heatmap: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Convert block-wise NCC anomalies into a manipulation score.

        Small edited regions can occupy only a few blocks, so a pure
        suspicious-block ratio often collapses toward a middling score.
        This combines anomaly coverage, tail strength, and hotspot intensity.
        """
        if z_scores.size == 0:
            return 0.0, {
                'ratio_score': 0.0,
                'peak_score': 0.0,
                'hotspot_score': 0.0,
            }

        ratio_score = float(np.clip(np.mean(z_scores > 2.25) / 0.08, 0.0, 1.0))
        peak_score = float(
            np.clip((float(np.percentile(z_scores, 95)) - 1.25) / 2.5, 0.0, 1.0)
        )
        hotspot_score = float(
            np.clip((float(np.percentile(block_heatmap, 98)) - 0.20) / 0.65, 0.0, 1.0)
        )

        score = float(np.clip(
            0.45 * ratio_score + 0.35 * peak_score + 0.20 * hotspot_score,
            0.0,
            1.0,
        ))
        return score, {
            'ratio_score': round(ratio_score, 4),
            'peak_score': round(peak_score, 4),
            'hotspot_score': round(hotspot_score, 4),
        }

    # ------------------------------------------------------------------
    # Enhanced JPEG quality estimation using DCT histogram analysis
    # ------------------------------------------------------------------

    def _estimate_jpeg_severity(self, channel: np.ndarray) -> float:
        """
        Estimate JPEG compression severity using DCT coefficient histogram
        analysis compatible with modern encoders (libjpeg-turbo, mozjpeg).

        This method analyzes the distribution of DCT coefficients to detect
        quantization artifacts, which is more robust than simple 8x8 boundary
        discontinuity measurement.

        Returns
        -------
        severity : float in [0, 1]
            Higher values indicate stronger JPEG compression artifacts
        """
        # Convert to float and normalize
        if channel.dtype != np.float32:
            channel = channel.astype(np.float32)

        # Ensure dimensions are multiples of 8 for DCT
        h, w = channel.shape
        h8, w8 = (h // 8) * 8, (w // 8) * 8
        if h8 < 16 or w8 < 16:
            return 0.0

        channel_cropped = channel[:h8, :w8] / 255.0

        # Compute DCT for each 8x8 block
        dct_coeffs = []
        for i in range(0, h8, 8):
            for j in range(0, w8, 8):
                block = channel_cropped[i:i+8, j:j+8]
                dct_block = cv2.dct(block)
                # Extract AC coefficients (exclude DC)
                ac_coeffs = dct_block.flatten()[1:]  # Skip DC
                dct_coeffs.extend(np.abs(ac_coeffs))

        if len(dct_coeffs) < 100:
            return 0.0

        dct_coeffs = np.array(dct_coeffs)

        # Analyze coefficient distribution for quantization signatures
        # Quantized coefficients cluster around multiples of quantization step
        coeff_histogram, bin_edges = np.histogram(dct_coeffs, bins=100, range=(0, np.percentile(dct_coeffs, 99)))

        # Detect peaks in histogram (indicates quantization)
        peak_detection = np.zeros_like(coeff_histogram)
        for i in range(1, len(coeff_histogram) - 1):
            if coeff_histogram[i] > coeff_histogram[i-1] and coeff_histogram[i] > coeff_histogram[i+1]:
                peak_detection[i] = 1

        peak_ratio = peak_detection.sum() / len(peak_detection)

        # Compute coefficient clustering metric
        sorted_coeffs = np.sort(dct_coeffs)
        gaps = np.diff(sorted_coeffs)
        gap_variance = float(np.var(gaps))

        # Higher gap variance + higher peak ratio = more compression
        compression_score = 0.4 * peak_ratio + 0.3 * min(gap_variance / 0.001, 1.0)

        # Also check 8x8 boundary discontinuities (legacy method as fallback)
        diff_h = np.abs(np.diff(channel, axis=1))
        diff_v = np.abs(np.diff(channel, axis=0))

        if diff_h.shape[1] >= 8 and diff_v.shape[0] >= 8:
            h_boundary = diff_h[:, 7::8].mean() / (diff_h.mean() + 1e-8)
            v_boundary = diff_v[7::8, :].mean() / (diff_v.mean() + 1e-8)
            boundary_ratio = (h_boundary + v_boundary) / 2.0
            boundary_score = max(0, (boundary_ratio - 1.0) / 0.3)
        else:
            boundary_score = 0.0

        # Combine DCT and boundary methods
        severity = 0.6 * compression_score + 0.4 * boundary_score

        return float(np.clip(severity, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Image characteristics computation
    # ------------------------------------------------------------------

    def _compute_image_characteristics(self, channels: np.ndarray) -> Dict[str, float]:
        """
        Compute image-level characteristics for adaptive thresholding.

        These characteristics are used to adjust detection thresholds based
        on image content, ensuring consistent performance across diverse inputs.
        """
        mean_brightness = float(channels.mean())

        # Noise level estimation using local variance
        local_mean = uniform_filter(channels, size=5)
        local_sq_mean = uniform_filter(channels ** 2, size=5)
        local_var = np.maximum(local_sq_mean - local_mean ** 2, 1e-10)
        noise_level = float(np.median(local_var))

        # JPEG compression severity
        compression = self._estimate_jpeg_severity(channels[0])

        # Entropy for information content
        hist, _ = np.histogram(channels.ravel(), bins=256, range=(0, 1))
        hist = hist / (hist.sum() + 1e-10)
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        normalized_entropy = entropy / 8.0  # Normalize to [0, 1]

        # Texture richness
        laplacian_var = cv2.Laplacian(channels[0], cv2.CV_32F).var()
        texture_richness = float(np.clip(laplacian_var / 1000.0, 0, 1))

        return {
            'brightness': mean_brightness,
            'noise_level': noise_level,
            'compression': compression,
            'entropy': normalized_entropy,
            'texture_richness': texture_richness,
        }

    def _compute_adaptive_correlation_threshold(
        self,
        characteristics: Dict[str, float],
        jpeg_severity: float
    ) -> Tuple[float, float]:
        """
        Compute adaptive baseline and range for inter-channel correlation.

        Real camera correlation varies based on:
        - Bright scenes → higher ISP correlation (color processing)
        - Low-light → higher sensor noise, may decorrelate channels
        - Heavy compression → may smooth correlation patterns
        - High entropy → more texture, less predictable noise

        Returns
        -------
        baseline : float
            Expected correlation for authentic images
        range_ : float
            Acceptable deviation from baseline
        """
        brightness = characteristics['brightness']
        noise_level = characteristics['noise_level']
        entropy = characteristics['entropy']
        texture = characteristics.get('texture_richness', 0.5)

        # Base correlation for typical images
        baseline = self._CORRELATION_BASELINE

        # Adjust for brightness: bright scenes have more ISP processing
        baseline += 0.12 * brightness  # Bright → higher correlation

        # Adjust for noise: high noise decorrelates channels
        baseline -= 0.08 * min(noise_level * 50, 0.4)

        # Adjust for texture: textured regions have more complex correlations
        baseline += 0.05 * texture

        # Adjust for entropy: high entropy = more complex content
        baseline += 0.03 * entropy

        # Clamp baseline to reasonable range
        baseline = float(np.clip(baseline, 0.05, 0.35))

        # Correlation range shrinks with compression (compression smooths patterns)
        correlation_range = 0.45 - 0.20 * jpeg_severity
        correlation_range = float(np.clip(correlation_range, 0.25, 0.55))

        return baseline, correlation_range

    # ------------------------------------------------------------------
    # Enhanced residual distribution analysis
    # ------------------------------------------------------------------

    def _analyze_residual_distribution(
        self,
        residuals: np.ndarray,
        channels: np.ndarray,
        jpeg_severity: float
    ) -> Tuple[float, Dict]:
        """
        Analyze statistical distribution of noise residuals to detect
        non-Gaussian signatures characteristic of synthetic images.

        Uses Anderson-Darling test for better tail sensitivity compared
        to KS-test, especially important for detecting GAN artifacts.

        Parameters
        ----------
        residuals : np.ndarray (C, H, W)
            SRM residuals per channel
        channels : np.ndarray (C, H, W)
            Original image channels
        jpeg_severity : float
            JPEG compression severity [0, 1]

        Returns
        -------
        dist_score : float
            Higher → more likely synthetic/AI-generated
        stats : dict
            Per-channel statistics for diagnostics
        """
        C = residuals.shape[0]
        channel_names = ['B', 'G', 'R']

        # Compression reduces reliability of distribution analysis
        comp_factor = 1.0 - jpeg_severity
        kurt_weight = float(np.clip(comp_factor * 1.5, 0.0, 1.0))
        skew_weight = float(np.clip(comp_factor * 1.5, 0.0, 1.0))

        per_channel_stats = []
        kurtosis_scores = []
        skew_scores = []
        ad_scores = []

        for c in range(C):
            flat = residuals[c].ravel().astype(np.float64)

            # Excess kurtosis (natural images ≈ 0, AI often 1-6+)
            exc_kurt = float(kurtosis(flat, fisher=True))
            raw_kurt_score = float(np.clip(np.abs(exc_kurt) / 6.0, 0, 1))
            kurt_score = raw_kurt_score * kurt_weight

            # Skewness (natural ≈ 0, clipping/quantization → |skew| > 0.5)
            sk = float(skew(flat))
            raw_skew_score = float(np.clip(np.abs(sk) / 2.0, 0, 1))
            skew_score = raw_skew_score * skew_weight

            # Anderson-Darling test for normality (better tail sensitivity)
            # Use smaller sample for AD test due to O(n) complexity
            sample_size = min(5000, len(flat))
            ad_stat = 0.0
            if sample_size >= 100:
                sample = flat[np.random.choice(len(flat), sample_size, replace=False)]
                try:
                    ad_result = anderson(sample, dist='norm')
                    # AD statistic: higher = further from normal
                    ad_stat = float(ad_result.statistic)
                    # Residuals from real and fake images are both non-Gaussian,
                    # so compress the AD response instead of saturating at 1.0.
                    ad_score = float(
                        np.clip((np.log1p(ad_stat) - 0.35) / 3.2, 0.0, 1.0)
                    )
                except Exception:
                    # Fallback to KS-test if AD fails
                    mu, sigma = float(flat.mean()), float(flat.std())
                    if sigma > 1e-8:
                        _, p_val = kstest(sample, 'norm', args=(mu, sigma))
                        ad_score = float(np.clip(1.0 - p_val, 0, 1))
                    else:
                        ad_score = 0.0
            else:
                ad_score = 0.0

            per_channel_stats.append({
                'channel': channel_names[c],
                'kurtosis': round(exc_kurt, 4),
                'skewness': round(sk, 4),
                'ad_statistic': round(ad_stat, 4),
                'raw_kurt_score': round(raw_kurt_score, 4),
                'raw_skew_score': round(raw_skew_score, 4),
            })

            kurtosis_scores.append(kurt_score)
            skew_scores.append(skew_score)
            ad_scores.append(ad_score)

        # --- Adaptive inter-channel noise correlation ---
        flat_r = residuals[2].ravel().astype(np.float64)
        flat_g = residuals[1].ravel().astype(np.float64)
        flat_b = residuals[0].ravel().astype(np.float64)

        # Sample for correlation computation
        sample_size = min(50000, len(flat_r))
        idx = np.random.choice(len(flat_r), sample_size, replace=False)

        rg_corr = float(np.corrcoef(flat_r[idx], flat_g[idx])[0, 1])
        rb_corr = float(np.corrcoef(flat_r[idx], flat_b[idx])[0, 1])
        gb_corr = float(np.corrcoef(flat_g[idx], flat_b[idx])[0, 1])
        mean_cross_corr = float(np.mean(np.abs([rg_corr, rb_corr, gb_corr])))

        # Get adaptive baseline based on image characteristics
        characteristics = self._compute_image_characteristics(channels)
        baseline, corr_range = self._compute_adaptive_correlation_threshold(
            characteristics, jpeg_severity
        )

        # Score based on deviation from expected baseline
        cross_corr_score = float(np.clip((mean_cross_corr - baseline) / corr_range, 0, 1))

        # --- Fuse sub-scores - RETUNED ---
        # Anderson-Darling gets highest weight (best tail sensitivity) - INCREASED
        # Kurtosis second (strong discriminator for AI content)
        # Cross-correlation third (orthogonal signal)
        # Skewness lowest (less reliable)
        mean_kurt = float(np.mean(kurtosis_scores))
        mean_skew = float(np.mean(skew_scores))
        mean_ad = float(np.mean(ad_scores))

        dist_score = (
            0.22 * mean_ad +
            0.28 * mean_kurt +
            0.30 * cross_corr_score +
            0.20 * mean_skew
        )
        dist_score = float(np.clip(dist_score, 0, 1))

        stats = {
            'per_channel': per_channel_stats,
            'rg_corr': round(rg_corr, 4),
            'rb_corr': round(rb_corr, 4),
            'gb_corr': round(gb_corr, 4),
            'mean_cross_corr': round(mean_cross_corr, 4),
            'cross_corr_score': round(cross_corr_score, 4),
            'adaptive_baseline': round(baseline, 4),
            'adaptive_range': round(corr_range, 4),
            'image_characteristics': {k: round(v, 4) for k, v in characteristics.items()},
            'mean_kurt_score': round(mean_kurt, 4),
            'mean_skew_score': round(mean_skew, 4),
            'mean_ad_score': round(mean_ad, 4),
        }

        return dist_score, stats

    # ------------------------------------------------------------------
    # Diffusion-specific detectors (modern latent diffusion model signals)
    # ------------------------------------------------------------------

    def _detect_vae_grid_artifacts(
        self, residuals: np.ndarray, jpeg_severity: float
    ) -> Tuple[float, Dict]:
        """
        Detect periodic grid artifacts introduced by the VAE decoder in latent
        diffusion models.

        * SD / SDXL use a stride-8 VAE decoder → grid peaks at pixel period 8
        * Flux / SD3 use a stride-16 decoder  → grid peaks at pixel period 16
        * Some models also exhibit a 32-px coarse-upsampling peak

        Method: apply a 2-D Hann window to the noise residual, compute the
        magnitude spectrum, and look for statistically elevated peaks at the
        expected grid frequencies relative to the broadband background.

        Returns
        -------
        score : float [0, 1]
            0 = no grid artifact detected (real camera), 1 = strong grid
        details : dict
        """
        # Luminance-weighted residual (single channel)
        residual_gray = (
            0.299 * residuals[2] + 0.587 * residuals[1] + 0.114 * residuals[0]
        ).astype(np.float32)

        h, w = residual_gray.shape
        if h < 128 or w < 128:
            return 0.0, {
                'vae_grid_score': 0.0,
                'grid_peak_8px': 0.0, 'grid_peak_16px': 0.0, 'grid_peak_32px': 0.0,
                'background_power': 0.0,
            }

        # 2-D Hann window — suppresses spectral leakage from image edges
        window = np.outer(np.hanning(h), np.hanning(w))
        windowed = residual_gray * window

        # Magnitude spectrum (log-scale for better dynamic range)
        fft2 = np.fft.fft2(windowed)
        magnitude = np.abs(np.fft.fftshift(fft2))
        log_mag = np.log1p(magnitude)

        cy, cx = h // 2, w // 2

        # Background: all pixels more than 5% radius from DC
        Y, X = np.ogrid[:h, :w]
        dist_fc = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
        dc_r = min(h, w) * 0.05
        bg_mask = dist_fc > dc_r
        bg_mean = float(np.mean(log_mag[bg_mask]))
        bg_std = float(np.std(log_mag[bg_mask]))

        tol = max(2, min(h, w) // 64)   # ± pixel tolerance for peak search
        peak_scores: list = []

        for grid_px in [8, 16, 32]:
            # Expected FFT-space distance from center for a `grid_px` period
            freq_dist_h = h / grid_px
            freq_dist_w = w / grid_px

            peak_vals: list = []
            prominence_vals: list = []
            for sy in [-1, 1]:
                for sx in [-1, 1]:
                    py = int(cy + sy * freq_dist_h)
                    px = int(cx + sx * freq_dist_w)
                    if 0 <= py < h and 0 <= px < w:
                        yl = max(0, py - tol); yh = min(h, py + tol + 1)
                        xl = max(0, px - tol); xh = min(w, px + tol + 1)
                        patch = log_mag[yl:yh, xl:xh]
                        if patch.size > 0:
                            peak_val = float(patch.max())
                            peak_vals.append(peak_val)

                            radius = np.sqrt((Y - py) ** 2 + (X - px) ** 2)
                            local_ring = (radius >= tol * 2.0) & (radius <= tol * 4.0)
                            if np.any(local_ring):
                                ring_vals = log_mag[local_ring]
                                local_bg = float(np.median(ring_vals))
                                local_std = float(np.std(ring_vals)) + 1e-8
                                prominence_vals.append((peak_val - local_bg) / local_std)

            if peak_vals:
                peak_energy = float(np.mean(peak_vals))
                z = (peak_energy - bg_mean) / (bg_std + 1e-8)
                peak_scores.append(float(np.clip(z / 2.5, 0.0, 1.0)))  # 2.5-sigma → 1.0
            else:
                peak_scores.append(0.0)

        # Heavy JPEG smears the grid signal — down-weight accordingly
        if jpeg_severity > 0.7:
            scale = max(0.0, 1.0 - (jpeg_severity - 0.7) / 0.3)
            peak_scores = [s * scale for s in peak_scores]

        vae_score = float(np.clip(max(peak_scores) if peak_scores else 0.0, 0.0, 1.0))

        return vae_score, {
            'vae_grid_score':  round(vae_score, 4),
            'grid_peak_8px':   round(peak_scores[0] if len(peak_scores) > 0 else 0.0, 4),
            'grid_peak_16px':  round(peak_scores[1] if len(peak_scores) > 1 else 0.0, 4),
            'grid_peak_32px':  round(peak_scores[2] if len(peak_scores) > 2 else 0.0, 4),
            'background_power': round(bg_mean, 4),
        }

    def _analyze_gradient_isotropy(self, residuals: np.ndarray) -> Tuple[float, Dict]:
        """
        Measure anisotropy of noise-residual gradient orientations.

        Real camera noise is **isotropic** — gradient angles are uniformly
        distributed (high entropy orientation histogram).  Diffusion U-Net
        denoising operates along horizontal/vertical axes, introducing a subtle
        axis-aligned bias → lower orientation entropy → higher anisotropy score.

        Returns
        -------
        score : float [0, 1]
            0 = isotropic (real), 1 = strongly anisotropic (AI)
        """
        residual_gray = (
            0.299 * residuals[2] + 0.587 * residuals[1] + 0.114 * residuals[0]
        ).astype(np.float32)

        gx = cv2.Sobel(residual_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(residual_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx ** 2 + gy ** 2)

        # Only analyse pixels with meaningful gradient magnitude
        threshold = float(np.percentile(mag, 30))
        mask = mag > threshold
        if mask.sum() < 100:
            return 0.0, {'isotropy_score': 0.0, 'orientation_entropy': 1.0}

        angles = np.arctan2(gy[mask], gx[mask]) % np.pi   # [0, π)
        weights = mag[mask]

        # Weighted orientation histogram (36 bins = 5° each)
        n_bins = 36
        hist, _ = np.histogram(angles, bins=n_bins, range=(0.0, np.pi), weights=weights)
        hist = hist / (hist.sum() + 1e-10)

        # Shannon entropy; max = log2(n_bins) for a uniform distribution
        entropy_val = float(-np.sum(hist * np.log2(hist + 1e-10)))
        max_entropy = float(np.log2(n_bins))
        norm_entropy = float(np.clip(entropy_val / max_entropy, 0.0, 1.0))

        # Low entropy → anisotropic → high AI score
        # Real: norm_entropy ≈ 0.88–0.98 → raw_score ≈ 0.02–0.12
        # AI:   norm_entropy ≈ 0.70–0.83 → raw_score ≈ 0.17–0.30
        # Amplify via linear mapping: [0.05, 0.30] → [0, 1]
        raw_score = float(np.clip(1.0 - norm_entropy, 0.0, 1.0))
        isotropy_score = float(np.clip((raw_score - 0.05) / 0.25, 0.0, 1.0))

        return isotropy_score, {
            'isotropy_score': round(isotropy_score, 4),
            'orientation_entropy': round(norm_entropy, 4),
        }

    def _analyze_patch_entropy_uniformity(self, residuals: np.ndarray) -> Tuple[float, Dict]:
        """
        Detect unnaturally uniform patch-level noise entropy.

        Real camera images: patch entropy varies widely — high in textured
        areas, near-zero in smooth areas → large coefficient of variation (CV).

        Diffusion models: the iterative denoising process imposes a noise
        floor across the entire image, making the entropy distribution
        suspiciously uniform → small CV.

        Returns
        -------
        score : float [0, 1]
            0 = high entropy variation (real), 1 = unnaturally uniform (AI)
        """
        residual_gray = (
            0.299 * residuals[2] + 0.587 * residuals[1] + 0.114 * residuals[0]
        ).astype(np.float32)

        h, w = residual_gray.shape
        patch_size = 16
        entropies: list = []
        global_std = float(residual_gray.std()) + 1e-8   # amplitude reference

        for y in range(0, h - patch_size + 1, patch_size):
            for x in range(0, w - patch_size + 1, patch_size):
                patch = residual_gray[y:y + patch_size, x:x + patch_size]
                # Quantise relative to the global residual amplitude.
                # SRM residuals are tiny floats (≈ ±0.01–0.10); using a fixed
                # offset of 128 with ×127 maps everything to a single bin.
                # Instead, scale each patch by the global std so that the
                # per-patch dynamic range is preserved.
                patch_q = np.clip(
                    patch / (global_std * 3.0) * 128 + 128, 0, 255
                ).astype(np.uint8)
                hist, _ = np.histogram(patch_q, bins=32, range=(0, 256))
                hist = hist / (hist.sum() + 1e-10)
                entropies.append(float(-np.sum(hist * np.log2(hist + 1e-10))))

        if len(entropies) < 10:
            return 0.0, {
                'entropy_uniformity_score': 0.0,
                'entropy_cv': 1.0,
                'mean_patch_entropy': 0.0,
                'std_patch_entropy': 0.0,
            }

        arr = np.array(entropies)
        mean_e = float(arr.mean())
        std_e  = float(arr.std())
        cv     = float(std_e / (mean_e + 1e-8))

        # Real: CV ≈ 0.20–0.50  |  AI: CV ≈ 0.04–0.18
        # Linear mapping: CV ≤ 0.05 → score 1.0, CV ≥ 0.30 → score 0.0
        uniformity_score = float(np.clip((0.30 - cv) / 0.25, 0.0, 1.0))

        return uniformity_score, {
            'entropy_uniformity_score': round(uniformity_score, 4),
            'entropy_cv':              round(cv, 4),
            'mean_patch_entropy':      round(mean_e, 4),
            'std_patch_entropy':       round(std_e, 4),
        }

    def _analyze_laplacian_bimodality(self, channels: np.ndarray) -> Tuple[float, Dict]:
        """
        Detect bimodal Laplacian block-energy distribution — a diffusion
        model signature.

        Real camera images: the optical transfer function band-limits high
        frequencies, producing a near-Gaussian (unimodal) distribution of
        block-level Laplacian energy.

        Diffusion images: the denoising schedule alternates between
        over-smoothed patches (diffusion overshoots) and over-sharpened edges
        (classifier-free guidance), yielding a bimodal energy distribution.

        Uses the Bimodality Coefficient (Pfister 1994):
            BC = (skew² + 1) / (excess_kurtosis + 3·correction)
        Values above 0.555 suggest departures from unimodality.

        Returns
        -------
        score : float [0, 1]
            0 = unimodal (real), 1 = strongly bimodal (AI)
        """
        lum = (
            0.299 * channels[2] + 0.587 * channels[1] + 0.114 * channels[0]
        ).astype(np.float32)

        h, w = lum.shape
        block_size = 32
        block_energies: list = []

        for y in range(0, h - block_size + 1, block_size):
            for x in range(0, w - block_size + 1, block_size):
                block = lum[y:y + block_size, x:x + block_size]
                lap   = cv2.Laplacian(block, cv2.CV_32F, ksize=3)
                block_energies.append(float(np.mean(np.abs(lap))))

        if len(block_energies) < 10:
            return 0.0, {
                'bimodality_score': 0.0,
                'bimodality_coeff': 0.0,
                'lap_skewness': 0.0,
                'lap_kurtosis': 0.0,
                'n_blocks': len(block_energies),
            }

        arr = np.array(block_energies, dtype=np.float64)
        n   = len(arr)
        sk  = float(skew(arr))
        kurt_excess = float(kurtosis(arr, fisher=True))   # excess kurtosis

        # Small-sample correction term for BC denominator
        if n > 3:
            correction = 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
        else:
            correction = 3.0

        bc_denom = kurt_excess + correction
        bc = float((sk ** 2 + 1.0) / (bc_denom + 1e-10))

        # BC > 0.555 → bimodal; linear scale to [0, 1] over [0.555, 1.0]
        bimodality_score = float(np.clip((bc - 0.555) / 0.445, 0.0, 1.0))

        return bimodality_score, {
            'bimodality_score': round(bimodality_score, 4),
            'bimodality_coeff': round(bc, 4),
            'lap_skewness':     round(sk, 4),
            'lap_kurtosis':     round(kurt_excess, 4),
            'n_blocks':         n,
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, image_path: str) -> Dict[str, Any]:
        """
        Perform comprehensive noise analysis for deepfake detection.

        Parameters
        ----------
        image_path : str
            Path to the image file

        Returns
        -------
        dict with keys:
            heatmap : np.ndarray (H, W) float32 [0, 1]
                Spatial anomaly map highlighting suspicious regions
            confidence : float [0, 1]
                Fused deepfake probability (higher = more likely synthetic)
            ncc_score : float
                PRNU/NCC correlation component
            dist_score : float
                Distribution analysis component
            details : str
                Human-readable diagnostic string
            dist_details : dict
                Per-channel distribution statistics
            jpeg_severity : float
                Estimated JPEG compression level
            ncc_weight : float
                Weight assigned to NCC score in fusion
            dist_weight : float
                Weight assigned to distribution score in fusion
        """
        try:
            # Load and validate image
            img_bgr = cv2.imread(image_path)
            if img_bgr is None:
                return self._error_result("Could not read image.")

            valid, error_msg = self._validate_image(img_bgr)
            if not valid:
                return self._error_result(error_msg)

            h, w = img_bgr.shape[:2]

            # Compute adaptive block size based on image resolution
            self.block_size = self._compute_adaptive_block_size(h, w)

            # Normalize image to [0, 1] float32
            channels = (img_bgr.astype(np.float32) / 255.0).transpose(2, 0, 1)

            # Pre-compute image characteristics for adaptive processing
            image_chars = self._compute_image_characteristics(channels)

            # ── 1. SRM residual extraction ─────────────────────────────────
            residuals = self._srm_residual_batch(channels, image_chars)

            # ── 2. PRNU fingerprint estimation ─────────────────────────────
            # Normalized residual approach: K ≈ W / I
            denoms = np.maximum(channels, 0.05)
            fingerprints = residuals / denoms

            # ── 3. Block-NCC anomaly map ───────────────────────────────────
            ncc_maps = [
                self._block_ncc(fingerprints[ch], residuals[ch])
                for ch in range(3)
            ]
            avg_ncc = np.mean(ncc_maps, axis=0)
            mean_ncc = float(avg_ncc.mean())
            std_ncc = float(avg_ncc.std())

            # Compute block-level anomaly scores
            if std_ncc > 1e-8:
                z_scores = (mean_ncc - avg_ncc) / std_ncc
                block_heatmap = np.clip((z_scores - 1.0) / 3.0, 0, 1.0)
            else:
                z_scores = np.zeros_like(avg_ncc)
                block_heatmap = np.zeros_like(avg_ncc)

            # Count suspicious blocks
            bs = self.block_size
            num_blocks_h = (h + bs - 1) // bs
            num_blocks_w = (w + bs - 1) // bs
            valid_z = z_scores[:num_blocks_h, :num_blocks_w]
            suspicious_count = int(np.sum(valid_z > 2.25))
            total_blocks = num_blocks_h * num_blocks_w
            suspicious_ratio = suspicious_count / total_blocks if total_blocks > 0 else 0
            ncc_score, ncc_breakdown = self._compute_ncc_anomaly_score(
                valid_z.astype(np.float32),
                block_heatmap[:num_blocks_h, :num_blocks_w].astype(np.float32),
            )

            # ── 4. JPEG severity ───────────────────────────────────────────
            jpeg_severity = image_chars['compression']

            # ── 5. Distribution analysis ───────────────────────────────────
            dist_score, dist_stats = self._analyze_residual_distribution(
                residuals, channels, jpeg_severity
            )

            # ── 6. Diffusion-specific detectors ───────────────────────────
            vae_score, vae_details = self._detect_vae_grid_artifacts(
                residuals, jpeg_severity
            )
            isotropy_score, isotropy_details = self._analyze_gradient_isotropy(residuals)
            entropy_score, entropy_details   = self._analyze_patch_entropy_uniformity(residuals)
            bimodal_score, bimodal_details   = self._analyze_laplacian_bimodality(channels)
            vae_support = float(
                np.clip(
                    0.60 * max(isotropy_score, bimodal_score) +
                    0.40 * max(entropy_score - 0.20, 0.0),
                    0.0,
                    1.0,
                )
            )
            vae_score = float(min(vae_score, 0.25 + 0.75 * vae_support))

            # ── 7. Score fusion — additive boost model ────────────────────
            # The legacy compression-aware formula is the primary signal.
            # New diffusion-specific detectors contribute a capped additive
            # boost (max +0.30) on top, so they can only RAISE AI scores —
            # they can never lower real-image baselines.
            #
            # This avoids the dilution problem of pure weighted-averaging when
            # the new detectors are not firing on a given image class.
            comp_decay = jpeg_severity ** 0.7
            dist_weight = 0.48 * (1.0 - comp_decay * 0.9)
            ncc_weight  = 1.0 - dist_weight
            legacy_score = ncc_weight * ncc_score + dist_weight * dist_score

            # Diffusion signal: weighted combination of new detectors
            diffusion_signal = (
                0.25 * vae_score      +
                0.25 * isotropy_score +
                0.25 * entropy_score  +
                0.25 * bimodal_score
            )
            corroboration = float(
                np.clip(
                    0.50 * max(isotropy_score, entropy_score, bimodal_score) +
                    0.30 * np.mean([entropy_score, bimodal_score]) +
                    0.20 * vae_support,
                    0.0,
                    1.0,
                )
            )
            diffusion_boost = float(np.clip(diffusion_signal * corroboration * 0.32, 0.0, 0.18))

            confidence = float(np.clip(legacy_score + diffusion_boost, 0.0, 1.0))

            # ── 8. Heatmap generation ──────────────────────────────────────
            pad_h = (bs - h % bs) % bs
            pad_w = (bs - w % bs) % bs
            nh, nw = h + pad_h, w + pad_w

            heatmap = cv2.resize(
                block_heatmap.astype(np.float32),
                (nw, nh),
                interpolation=cv2.INTER_LINEAR,
            )[:h, :w]
            heatmap = finalize_heatmap(
                heatmap,
                target_shape=(h, w),
                blur_ratio=0.012,
                lower_pct=4.0,
                upper_pct=99.0,
                gamma=0.92,
            )

            # ── Build diagnostic string ───────────────────────────────────
            ch_details = " | ".join(
                f"{s['channel']}: kurt={s['kurtosis']:+.3f} "
                f"skew={s['skewness']:+.3f} "
                f"ad={s['ad_statistic']:.3f}"
                for s in dist_stats['per_channel']
            )

            details = (
                f"SRM-NCC={ncc_score:.3f}(w={ncc_weight:.2f}) mean={mean_ncc:.4f} "
                f"susp={suspicious_ratio*100:.1f}% | "
                f"Dist={dist_score:.3f}(w={dist_weight:.2f}) corr={dist_stats['mean_cross_corr']:.3f} "
                f"jpeg={jpeg_severity:.3f} | legacy={legacy_score:.3f} +boost={diffusion_boost:.3f} | "
                f"VAE-grid={vae_score:.3f} "
                f"(8px={vae_details['grid_peak_8px']:.3f} "
                f"16px={vae_details['grid_peak_16px']:.3f}) | "
                f"NCC-tail={ncc_breakdown['peak_score']:.3f} "
                f"hotspot={ncc_breakdown['hotspot_score']:.3f} | "
                f"Isotropy={isotropy_score:.3f} "
                f"(ent={isotropy_details['orientation_entropy']:.3f}) | "
                f"EntropyUnif={entropy_score:.3f} "
                f"(cv={entropy_details['entropy_cv']:.3f}) | "
                f"Bimodal={bimodal_score:.3f} "
                f"(BC={bimodal_details['bimodality_coeff']:.3f}) | "
                f"{ch_details}"
            )

            return {
                'heatmap':                  heatmap,
                'confidence':               confidence,
                'legacy_score':             round(legacy_score, 4),
                'diffusion_boost':          round(diffusion_boost, 4),
                'ncc_score':                ncc_score,
                'ncc_breakdown':            ncc_breakdown,
                'dist_score':               dist_score,
                'ncc_weight':               round(ncc_weight, 4),
                'dist_weight':              round(dist_weight, 4),
                'vae_grid_score':           vae_score,
                'vae_support':              round(vae_support, 4),
                'isotropy_score':           isotropy_score,
                'entropy_uniformity_score': entropy_score,
                'bimodality_score':         bimodal_score,
                'jpeg_severity':            jpeg_severity,
                'details':                  details,
                'dist_details':             dist_stats,
                'vae_details':              vae_details,
                'isotropy_details':         isotropy_details,
                'entropy_details':          entropy_details,
                'bimodal_details':          bimodal_details,
                'image_characteristics':    {k: round(v, 4) for k, v in image_chars.items()},
                'block_size_used':          self.block_size,
            }

        except Exception as e:
            return self._error_result(str(e))

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    def _error_result(self, msg: str) -> Dict[str, Any]:
        """Return a standardized error result."""
        return {
            'heatmap':                  None,
            'confidence':               0.0,
            'ncc_score':                0.0,
            'ncc_breakdown':            {},
            'dist_score':               0.0,
            'vae_grid_score':           0.0,
            'vae_support':              0.0,
            'isotropy_score':           0.0,
            'entropy_uniformity_score': 0.0,
            'bimodality_score':         0.0,
            'jpeg_severity':            0.0,
            'details':                  f"Error in noise analysis: {msg}",
            'dist_details':             {},
            'vae_details':              {},
            'isotropy_details':         {},
            'entropy_details':          {},
            'bimodal_details':          {},
            'image_characteristics':    {},
            'block_size_used':          0,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python noise.py <image_path>")
        sys.exit(0)

    analyzer = NoiseAnalyzer()
    res = analyzer.analyze(sys.argv[1])

    print(f"\nConfidence : {res['confidence']:.4f}")
    print(f"NCC score  : {res['ncc_score']:.4f}")
    print(f"Dist score : {res['dist_score']:.4f}")
    print(f"JPEG sev.  : {res['jpeg_severity']:.4f}")
    print(f"Weights    : NCC={res['ncc_weight']:.2f}, Dist={res['dist_weight']:.2f}")
    print(f"Block size : {res['block_size_used']}px")
    print(f"Details    : {res['details']}")
    print(f"\nDistribution stats:\n{json.dumps(res['dist_details'], indent=2)}")

    if res['heatmap'] is not None:
        cv2.imwrite("noise_heatmap.jpg", (res['heatmap'] * 255).astype(np.uint8))
        print("\nHeatmap saved → noise_heatmap.jpg")
