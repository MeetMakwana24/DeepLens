"""
Score Fusion Engine for Multi-Module Deepfake Detection
========================================================

This module fuses confidence scores and heatmaps from multiple forensic
analysis modules into a unified assessment with proper uncertainty
quantification.

Key Features
------------
- Adaptive weight adjustment based on module reliability and image content
- Weighted variance agreement metric with correlated error detection
- Graceful module failure handling with intelligent weight redistribution
- Spatially-aware heatmap fusion preserving localized anomalies
- Epistemic and aleatoric uncertainty quantification
- Confidence intervals for final scores
"""

import numpy as np
import cv2
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

from src.forensics.heatmap_utils import colorize_heatmap, finalize_heatmap


class ImageTypeClassifier:
    """
    Classify image type to apply appropriate thresholds.

    Different image types require different detection thresholds:
    - Portraits: Focus on facial artifacts, skin texture
    - Screenshots: Reduced ELA sensitivity, focus on compression artifacts
    - Low quality: Focus on robust features (noise, frequency)
    - Upscaled: Detect neural upsampling signatures
    """

    def classify(
        self, image: np.ndarray, results: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Classify image and return context for threshold adjustment.

        Parameters
        ----------
        image : np.ndarray
            Input image (BGR format)
        results : dict, optional
            Module results for cross-validation

        Returns
        -------
        context : dict
            Image classification context including:
            - is_portrait: bool
            - is_screenshot: bool
            - is_low_quality: bool
            - is_upscaled: bool
            - hf_tolerance: float (adjusted HF ratio tolerance)
            - slope_tolerance: float (adjusted falloff slope tolerance)
        """
        if image is None or image.size == 0:
            return self._default_context()

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Compute image characteristics
        edge_density = self._compute_edge_density(gray)
        color_variance = self._compute_color_variance(image)
        flat_ratio = self._compute_flat_region_ratio(gray)
        noise_level = self._estimate_noise_level(gray)

        # Classify based on characteristics
        is_screenshot = edge_density > 0.15 and flat_ratio > 0.40 and noise_level < 0.15
        is_portrait = self._detect_portrait(image)
        is_low_quality = noise_level > 0.40 or self._estimate_jpeg_severity(gray) > 0.6
        is_upscaled = self._detect_upscaled(gray)

        # Adjust tolerances based on classification
        hf_tolerance = 0.35  # Base tolerance
        slope_tolerance = 0.5  # Base tolerance

        if is_screenshot:
            hf_tolerance = 0.25  # Lower tolerance for screenshots
            slope_tolerance = 0.6
        elif is_portrait:
            hf_tolerance = 0.30  # Portraits have less HF content naturally
            slope_tolerance = 0.45
        elif is_low_quality:
            hf_tolerance = 0.45  # Higher tolerance for noisy images
            slope_tolerance = 0.7

        return {
            "is_portrait": is_portrait,
            "is_screenshot": is_screenshot,
            "is_low_quality": is_low_quality,
            "is_upscaled": is_upscaled,
            "hf_tolerance": hf_tolerance,
            "slope_tolerance": slope_tolerance,
            "edge_density": edge_density,
            "color_variance": color_variance,
            "flat_ratio": flat_ratio,
            "noise_level": noise_level,
        }

    def _default_context(self) -> Dict[str, Any]:
        """Return default context when classification fails."""
        return {
            "is_portrait": False,
            "is_screenshot": False,
            "is_low_quality": False,
            "is_upscaled": False,
            "hf_tolerance": 0.35,
            "slope_tolerance": 0.5,
            "edge_density": 0.0,
            "color_variance": 0.0,
            "flat_ratio": 0.0,
            "noise_level": 0.5,
        }

    def _compute_edge_density(self, gray: np.ndarray) -> float:
        """Compute density of sharp edges (typical of UI elements in screenshots)."""
        edges = cv2.Canny(gray, 50, 150)
        return float(np.mean(edges > 0))

    def _compute_flat_region_ratio(self, gray: np.ndarray) -> float:
        """Compute ratio of image that is relatively flat (low variance)."""
        local_mean = cv2.blur(gray.astype(np.float32), (7, 7))
        local_sq_mean = cv2.blur(gray.astype(np.float32) ** 2, (7, 7))
        local_var = np.maximum(local_sq_mean - local_mean**2, 0)
        return float(np.mean(local_var < 25.0))

    def _compute_color_variance(self, image: np.ndarray) -> float:
        """Compute color variance across channels."""
        if image.ndim != 3:
            return 0.0
        return float(np.var(image, axis=(0, 1)).mean())

    def _estimate_noise_level(self, gray: np.ndarray) -> float:
        """Estimate noise level using high-frequency DCT energy."""
        h, w = gray.shape
        if h < 64 or w < 64:
            return 0.5
        gray_small = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
        dct = cv2.dct(gray_small / 255.0)
        high_freq_energy = np.mean(np.abs(dct[32:, 32:]))
        return float(np.clip(high_freq_energy * 50, 0, 1))

    def _estimate_jpeg_severity(self, gray: np.ndarray) -> float:
        """Estimate JPEG compression severity."""
        h, w = gray.shape
        h8, w8 = (h // 8) * 8, (w // 8) * 8
        if h8 < 16 or w8 < 16:
            return 0.0
        gray_crop = gray[:h8, :w8].astype(np.float32) / 255.0
        diff_h = np.abs(np.diff(gray_crop, axis=1))
        diff_v = np.abs(np.diff(gray_crop, axis=0))
        if diff_h.shape[1] >= 8 and diff_v.shape[0] >= 8:
            h_boundary = diff_h[:, 7::8].mean() / (diff_h.mean() + 1e-8)
            v_boundary = diff_v[7::8, :].mean() / (diff_v.mean() + 1e-8)
            return float(np.clip((h_boundary + v_boundary) / 2.0 - 1.0, 0, 1))
        return 0.0

    def _detect_portrait(self, image: np.ndarray) -> bool:
        """Detect if image is likely a portrait."""
        # Use face detection if available, otherwise use aspect ratio and color
        h, w = image.shape[:2]
        # Portraits often have specific aspect ratios and skin-tone colors
        aspect_ratio = h / w if h > w else w / h
        if aspect_ratio < 1.2:  # Not portrait orientation
            return False

        # Check for skin-tone colors in HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # Skin tone range in HSV
        lower_skin = np.array([0, 48, 0])
        upper_skin = np.array([20, 255, 255])
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        skin_ratio = float(np.sum(skin_mask > 0)) / skin_mask.size
        return skin_ratio > 0.15

    def _detect_upscaled(self, gray: np.ndarray) -> bool:
        """Detect neural upscaling via frequency analysis."""
        # Neural upscalers have characteristic high-frequency cutoff
        fft = np.fft.fft2(gray.astype(float))
        mag = np.abs(np.fft.fftshift(fft))
        # Check for sharp HF cutoff (neural upscaling signature)
        hf_region = mag[-10:, -10:]
        hf_ratio = hf_region.mean() / (mag.mean() + 1e-8)
        return hf_ratio < 0.25


class ModuleCalibrator:
    """
    Calibrates module scores based on empirical bias correction.

    Calibration parameters are learned from validation data to correct
    systematic biases in each module's output scores.
    """

    # Calibration parameters: score_calibrated = score_raw * slope + bias
    # These parameters correct for known systematic biases
    #
    # KEY INSIGHT: Heuristic modules (frequency, noise, cfa, compression) are designed
    # for camera forensics and EDIT detection, not AI GENERATION detection. They need
    # aggressive calibration to align with deep_model which is trained specifically
    # for AI-generated content.
    #
    # Calibration strategy:
    # - deep_model: Already well-calibrated (trained on AI detection)
    # - frequency: Boost falloff score (primary AI discriminator)
    # - noise: Boost cross-correlation anomaly (AI images have abnormal channel correlation)
    # - compression: Boost uniform low-error detection (AI signature)
    # - face_consistency: Moderate boost (works well for portraits)
    # - patch_analysis: Boost (AI images have uniform patch statistics)
    # - cfa: REVERSED - no sensor pattern = HIGH suspicion for AI (not low suspicion)
    # - metadata: Amplify weak signals (AI tools often leave metadata traces)
    CALIBRATION_PARAMS = {
        "metadata": {
            "slope": 1.4,
            "bias": -0.08,
            "description": "Amplify weak metadata signals",
        },
        "frequency": {
            "slope": 1.35,
            "bias": -0.05,
            "description": "Boost FFT 3-branch scoring (diffusion sub-detectors activated)",
        },
        "noise": {
            "slope": 1.25,
            "bias": -0.03,
            "description": "Boost PRNU anomaly for AI detection",
        },
        "compression": {
            "slope": 1.40,
            "bias": -0.08,
            "description": "Boost uniform low-error AI signature",
        },
        "deep_model": {
            "slope": 1.0,
            "bias": 0.0,
            "description": "DL model already calibrated",
        },
        "face_consistency": {
            "slope": 1.15,
            "bias": -0.02,
            "description": "Boost facial AI artifact detection",
        },
        "patch_analysis": {
            "slope": 1.30,
            "bias": -0.05,
            "description": "Boost patch uniformity AI detection",
        },
        "cfa": {
            "slope": 1.0,
            "bias": 0.0,
            "description": "No calibration - handled by gating in fusion",
        },
    }

    def calibrate_score(self, module_name: str, raw_score: float) -> float:
        """Apply calibration to a raw module score."""
        params = self.CALIBRATION_PARAMS.get(
            module_name, {"slope": 1.0, "bias": 0.0, "description": "No calibration"}
        )
        calibrated = raw_score * params["slope"] + params["bias"]
        return float(np.clip(calibrated, 0.0, 1.0))

    def get_calibration_report(self) -> Dict[str, Dict]:
        """Return calibration parameters for all modules."""
        report = {}
        for name, params in self.CALIBRATION_PARAMS.items():
            report[name] = {
                "slope": params["slope"],
                "bias": params["bias"],
                "description": params["description"],
            }
        return report


def compute_cross_module_correlation(
    results: Dict[str, Any], threshold: float = 0.45
) -> Tuple[float, Dict[str, Any]]:
    """
    Detect correlated signals across modules.

    When multiple modules detect the same anomaly type, this indicates
    a stronger signal than isolated detections. Returns a correlation
    boost factor (1.0-1.3x) and details about correlated patterns.

    Parameters
    ----------
    results : dict
        Module results with confidence scores
    threshold : float
        Confidence threshold for considering a module "activated"

    Returns
    -------
    boost_factor : float
        Multiplier to apply to final score (1.0-1.3)
    details : dict
        Information about which correlations were detected
    """
    high_conf_modules = set(
        name
        for name, result in results.items()
        if result and float(result.get("confidence", 0)) >= threshold
    )

    # Define correlated module groups (modules that detect related artifacts)
    correlated_groups = {
        "spectral_compression": {
            "frequency",
            "compression",
        },  # Frequency domain artifacts
        "sensor_noise": {"noise", "cfa"},  # Sensor-level artifacts
        "structural": {
            "face_consistency",
            "patch_analysis",
        },  # Structural inconsistencies
        "full_pipeline": {
            "deep_model",
            "noise",
            "frequency",
        },  # Comprehensive detection
    }

    detected_correlations = {}
    for group_name, modules in correlated_groups.items():
        # Check if ALL modules in the group have high confidence
        is_correlated = modules.issubset(high_conf_modules)
        detected_correlations[group_name] = is_correlated

    # Calculate boost factor based on number of correlations
    correlation_count = sum(detected_correlations.values())
    boost_factor = 1.0 + min(0.30, correlation_count * 0.08)

    details = {
        "high_confidence_modules": list(high_conf_modules),
        "detected_correlations": {k: v for k, v in detected_correlations.items()},
        "correlation_count": correlation_count,
        "boost_factor": boost_factor,
    }

    return boost_factor, details


@dataclass
class ModuleReliability:
    """Tracks reliability metrics for a forensic module."""

    base_weight: float  # Nominal weight when module is fully reliable
    min_weight: float = 0.0  # Minimum weight (even if unreliable)
    reliability_score: float = 1.0  # Dynamic reliability [0, 1]
    failure_count: int = 0  # Number of consecutive failures
    success_count: int = 0  # Number of successful analyses


@dataclass
class FusionResult:
    """Structured result from score fusion."""

    final_score: float  # Final fused confidence [0, 1]
    raw_score: float  # Pre-calibration raw score
    agreement: float  # Inter-module agreement [0, 1]
    epistemic_uncertainty: float  # Model confidence uncertainty [0, 1]
    aleatoric_uncertainty: float  # Inherent score variance [0, 1]
    confidence_interval: Tuple[float, float]  # 95% CI for final score
    fused_heatmap: np.ndarray  # Color heatmap for visualization
    raw_heatmap: np.ndarray  # Grayscale fused heatmap
    contributions: List[Dict]  # Per-module contribution details
    active_modules: List[str]  # Modules that contributed
    failed_modules: List[str]  # Modules that failed/didn't run
    weight_adjustments: Dict[str, float]  # Weight adjustments applied


class ScoreFusionEngine:
    """
    Advanced fusion engine for multi-module forensic analysis.

    Combines scores from multiple detection modules using adaptive
    weighting that accounts for:
    - Module reliability (historical performance)
    - Image characteristics (content-aware weighting)
    - Module agreement (correlated error detection)
    - Failure handling (graceful degradation)

    Parameters
    ----------
    weights : dict, optional
        Base weights for each module. If not provided, uses defaults.
    reliability_decay : float, optional
        How quickly module reliability decays with failures (default 0.1).
    """

    # Default module weights (sum to 1.0)
    #
    # KEY DESIGN PRINCIPLE: deep_model is trained specifically for AI-generated content.
    # Heuristic modules (frequency, noise, compression, cfa, face, patch, metadata) are
    # designed for CAMERA FORENSICS and EDIT DETECTION. They provide corroborating
    # evidence but should NOT dilute strong deep_model signals.
    #
    # Weight philosophy:
    # - deep_model: Primary AI detector (trained on FaceForensics++, synthetic data)
    # - frequency: Secondary (FFT falloff is reliable for all AI types)
    # - face_consistency: Tertiary (good for portraits, irrelevant for non-faces)
    # - noise: Supporting (PRNU anomalies from AI generation)
    # - compression: Supporting (ELA uniform low-error = AI signature)
    # - cfa: Supporting (no sensor pattern = suspicious, but not definitive)
    # - patch_analysis: Minor (uniform patch statistics in AI)
    # - metadata: Minor (AI tools may leave traces, but easy to strip)
    DEFAULT_WEIGHTS = {
        "metadata": 0.03,
        "frequency": 0.12,  # Increased: falloff is reliable AI discriminator
        "noise": 0.10,  # Steady: PRNU anomaly detection
        "compression": 0.08,  # Steady: ELA uniform error
        "deep_model": 0.45,  # Primary detector - anchor weight
        "face_consistency": 0.10,  # Reduced: only relevant for portraits
        "patch_analysis": 0.04,  # Minor: supporting evidence
        "cfa": 0.08,  # Reduced: sensor detection, not AI detection
    }

    # How relevant each non-deep module is for AI-generation detection specifically.
    # Modules with weaker task alignment can support a positive decision slightly,
    # but they should not strongly drag down a deepfake-specific model.
    MODULE_AI_RELEVANCE = {
        "frequency": 1.00,
        "noise": 0.90,
        "face_consistency": 0.80,
        "patch_analysis": 0.55,
        "compression": 0.35,
        "cfa": 0.25,
        "metadata": 0.20,
    }

    # Module reliability configuration
    MODULE_RELIABILITY = {
        # High-reliability modules (DL-based, well-calibrated)
        "deep_model": {"min_weight": 0.30, "reliability_decay": 0.05},
        "face_consistency": {"min_weight": 0.05, "reliability_decay": 0.10},
        "noise": {"min_weight": 0.04, "reliability_decay": 0.10},
        "frequency": {"min_weight": 0.04, "reliability_decay": 0.10},
        # Medium-reliability modules (heuristic-based)
        "compression": {"min_weight": 0.02, "reliability_decay": 0.12},
        "cfa": {"min_weight": 0.02, "reliability_decay": 0.12},
        # Lower-reliability modules (weak signals)
        "metadata": {"min_weight": 0.0, "reliability_decay": 0.20},
        "patch_analysis": {"min_weight": 0.0, "reliability_decay": 0.15},
    }

    # Content-aware weight adjustment rules
    CONTENT_RULES = {
        # If image has faces, boost face_consistency
        "has_faces": {"face_consistency": 1.3, "deep_model": 1.1},
        # If heavily compressed, reduce compression module weight
        "high_compression": {"compression": 0.5, "noise": 1.2},
        # If low resolution, reduce deep_model weight
        "low_resolution": {"deep_model": 0.7, "frequency": 1.2, "noise": 1.2},
        # If lossless format, boost compression (for ELA) and noise
        "lossless": {"compression": 0.6, "noise": 1.1},
    }

    def __init__(
        self, weights: Optional[Dict[str, float]] = None, reliability_decay: float = 0.1
    ):
        self.base_weights = weights or self.DEFAULT_WEIGHTS.copy()
        self.reliability_decay = reliability_decay

        # Initialize calibrator for score calibration
        self.calibrator = ModuleCalibrator()

        # Initialize image type classifier for adaptive thresholds
        self.image_classifier = ImageTypeClassifier()

        # Initialize reliability tracking for each module
        self.module_reliability: Dict[str, ModuleReliability] = {}
        for module_name, base_weight in self.base_weights.items():
            min_weight = self.MODULE_RELIABILITY.get(module_name, {}).get(
                "min_weight", 0.0
            )
            self.module_reliability[module_name] = ModuleReliability(
                base_weight=base_weight,
                min_weight=min_weight,
                reliability_score=1.0,
            )

    # ------------------------------------------------------------------
    # Weight computation and adjustment
    # ------------------------------------------------------------------

    def _compute_adaptive_weights(
        self,
        results: Dict[str, Any],
        image_characteristics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """
        Compute content-adaptive weights for each module.

        Adjusts base weights based on:
        1. Module reliability (historical performance)
        2. Image characteristics (content-aware adjustment)
        3. Module availability (graceful failure handling)

        Parameters
        ----------
        results : dict
            Module results (used to determine availability)
        image_characteristics : dict, optional
            Image metadata (resolution, format, face detection, etc.)

        Returns
        -------
        weights : dict
            Adjusted weights that sum to 1.0
        """
        weights = {}
        image_chars = image_characteristics or {}

        # Start with base weights adjusted by reliability
        for module_name, reliability in self.module_reliability.items():
            adjusted = reliability.base_weight * reliability.reliability_score
            weights[module_name] = max(adjusted, reliability.min_weight)

        # Apply CFA reliability gating: reduce weight if sub-signals disagree
        if "cfa" in results and results["cfa"] is not None:
            cfa_reliability = results["cfa"].get("reliability", 1.0)
            if "cfa" in weights:
                weights["cfa"] *= cfa_reliability

        # Apply content-aware adjustments
        content_multipliers = self._get_content_multipliers(image_chars)
        for module_name, multiplier in content_multipliers.items():
            if module_name in weights:
                weights[module_name] *= multiplier

        # Zero out weights for failed modules
        for module_name in self.base_weights:
            if module_name not in results or results[module_name] is None:
                weights[module_name] = (
                    self.module_reliability[module_name].min_weight * 0.5
                )

        # Normalize to sum to 1.0
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}
        else:
            # Fallback to equal weights
            active_modules = [
                m for m in self.base_weights if m in results and results[m] is not None
            ]
            if active_modules:
                equal_weight = 1.0 / len(active_modules)
                weights = {
                    m: equal_weight if m in active_modules else 0.0
                    for m in self.base_weights
                }

        return weights

    def _get_content_multipliers(self, image_chars: Dict[str, Any]) -> Dict[str, float]:
        """
        Get weight multipliers based on image characteristics.

        Parameters
        ----------
        image_chars : dict
            Image characteristics like resolution, format, faces detected, etc.

        Returns
        -------
        multipliers : dict
            Module name -> weight multiplier
        """
        multipliers = {}

        # Check for faces (boost face_consistency and deep_model)
        faces_found = image_chars.get("faces_found", 0)
        if faces_found > 0:
            for mod, mult in self.CONTENT_RULES["has_faces"].items():
                multipliers[mod] = multipliers.get(mod, 1.0) * mult

        # Check resolution (low res → reduce deep_model)
        image_dims = image_chars.get("image_dimensions", (0, 0))
        min_dim = min(image_dims) if image_dims else 0
        if min_dim < 256:
            for mod, mult in self.CONTENT_RULES["low_resolution"].items():
                multipliers[mod] = multipliers.get(mod, 1.0) * mult

        # Check format (lossless → different compression handling)
        img_format = image_chars.get("format", "jpeg")
        if img_format in ("png", "bmp", "tiff"):
            for mod, mult in self.CONTENT_RULES["lossless"].items():
                multipliers[mod] = multipliers.get(mod, 1.0) * mult

        # Check compression level
        jpeg_severity = image_chars.get("jpeg_severity", 0.0)
        if jpeg_severity > 0.5:
            for mod, mult in self.CONTENT_RULES["high_compression"].items():
                multipliers[mod] = multipliers.get(mod, 1.0) * mult

        # Check image type classifier results (if available)
        is_screenshot = image_chars.get("is_screenshot", False)
        is_portrait = image_chars.get("is_portrait", False)
        is_low_quality = image_chars.get("is_low_quality", False)

        if is_screenshot:
            # Screenshots: reduce compression weight, boost frequency/noise
            multipliers["compression"] = multipliers.get("compression", 1.0) * 0.5
            multipliers["frequency"] = multipliers.get("frequency", 1.0) * 1.2
            multipliers["noise"] = multipliers.get("noise", 1.0) * 1.1

        if is_portrait:
            # Portraits: boost face consistency
            multipliers["face_consistency"] = (
                multipliers.get("face_consistency", 1.0) * 1.3
            )
            multipliers["deep_model"] = multipliers.get("deep_model", 1.0) * 1.1

        if is_low_quality:
            # Low quality: boost robust features, reduce DL model weight
            multipliers["deep_model"] = multipliers.get("deep_model", 1.0) * 0.8
            multipliers["noise"] = multipliers.get("noise", 1.0) * 1.2
            multipliers["frequency"] = multipliers.get("frequency", 1.0) * 1.1

        return multipliers

    def _update_reliability(self, module_name: str, success: bool) -> None:
        """
        Update reliability tracking for a module based on analysis result.

        Parameters
        ----------
        module_name : str
            Name of the module
        success : bool
            Whether the module produced valid results
        """
        if module_name not in self.module_reliability:
            return

        rel = self.module_reliability[module_name]

        if success:
            rel.success_count += 1
            rel.failure_count = 0
            # Gradually restore reliability with success
            rel.reliability_score = min(1.0, rel.reliability_score + 0.05)
        else:
            rel.failure_count += 1
            rel.success_count = 0
            # Decay reliability with failures
            decay = self.MODULE_RELIABILITY.get(module_name, {}).get(
                "reliability_decay", self.reliability_decay
            )
            rel.reliability_score = max(0.1, rel.reliability_score * (1.0 - decay))

    # ------------------------------------------------------------------
    # Agreement and uncertainty computation
    # ------------------------------------------------------------------

    def _compute_agreement(
        self, scores: np.ndarray, weights: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Compute inter-module agreement and uncertainty metrics.

        Uses weighted variance to measure agreement, with adjustments
        for the number of modules and their relative importance.

        Parameters
        ----------
        scores : np.ndarray
            Module confidence scores
        weights : np.ndarray
            Module weights (sum to 1.0)

        Returns
        -------
        agreement : float
            Inter-module agreement [0, 1] (1 = perfect agreement)
        epistemic_uncertainty : float
            Model confidence uncertainty [0, 1]
        aleatoric_uncertainty : float
            Inherent score variance [0, 1]
        """
        if len(scores) < 2:
            # Can't compute agreement with single module
            return 0.5, 0.5, 0.5

        # Weighted mean
        weighted_mean = np.sum(scores * weights)

        # Weighted variance (aleatoric uncertainty)
        weighted_var = np.sum(weights * (scores - weighted_mean) ** 2)
        aleatoric = float(np.clip(np.sqrt(weighted_var) / 0.35, 0, 1))

        # Effective number of modules (for epistemic uncertainty)
        # Uses entropy of weights to measure how many modules truly contribute
        nonzero_weights = weights[weights > 0.01]
        if len(nonzero_weights) > 0:
            weight_entropy = -np.sum(nonzero_weights * np.log(nonzero_weights + 1e-10))
            max_entropy = np.log(len(nonzero_weights))
            effective_modules = np.exp(weight_entropy) if max_entropy > 0 else 1
        else:
            effective_modules = 1

        # Epistemic uncertainty: higher when fewer modules contribute
        epistemic = float(np.clip(1.0 - (effective_modules - 1) / 7, 0, 1))

        # Agreement: inverse of normalized weighted std
        # Adjust threshold based on number of modules (more modules = expect more variance)
        n_modules = len(scores)
        variance_threshold = 0.35 * np.sqrt(n_modules / 7)
        agreement = float(
            np.clip(1.0 - np.sqrt(weighted_var) / variance_threshold, 0, 1)
        )

        return agreement, epistemic, aleatoric

    def _compute_confidence_interval(
        self, scores: np.ndarray, weights: np.ndarray, final_score: float
    ) -> Tuple[float, float]:
        """
        Compute 95% confidence interval for the fused score.

        Uses bootstrap-style estimation based on score distribution
        and module weights.

        Parameters
        ----------
        scores : np.ndarray
            Module confidence scores
        weights : np.ndarray
            Module weights
        final_score : float
            Fused final score

        Returns
        -------
        lower, upper : float
            95% confidence interval bounds
        """
        if len(scores) < 2:
            return max(0, final_score - 0.2), min(1, final_score + 0.2)

        # Weighted standard error
        weighted_var = np.sum(weights * (scores - final_score) ** 2)
        std_error = np.sqrt(weighted_var / len(scores))

        # 95% CI ≈ mean ± 1.96 * std_error
        margin = 1.96 * std_error

        # Adjust for number of modules (fewer modules = wider CI)
        n_modules = len(scores)
        if n_modules < 4:
            margin *= 1.5  # Widen CI for few modules
        elif n_modules > 6:
            margin *= 0.8  # Narrow CI for many modules

        lower = max(0.0, final_score - margin)
        upper = min(1.0, final_score + margin)

        return lower, upper

    def _compute_purpose_aligned_support(
        self,
        active_modules: List[str],
        calibrated_scores: np.ndarray,
        adaptive_weights: Dict[str, float],
    ) -> Tuple[float, float, int]:
        """
        Compute support from non-deep modules with task-aware relevance.

        Returns
        -------
        ai_support_score : float
            Weighted support from modules that align with AI-generation detection.
        context_support_score : float
            Weak contextual support from modules that can occasionally help but
            should not meaningfully suppress a strong deep model prediction.
        strong_ai_supporters : int
            Count of AI-relevant modules with strong suspicion.
        """
        ai_weighted_sum = 0.0
        ai_weight_total = 0.0
        context_positive_sum = 0.0
        context_positive_count = 0
        strong_ai_supporters = 0

        for i, module_name in enumerate(active_modules):
            if module_name == "deep_model":
                continue

            score = float(calibrated_scores[i])
            base_weight = float(adaptive_weights.get(module_name, 0.0))
            relevance = float(self.MODULE_AI_RELEVANCE.get(module_name, 0.0))
            effective_weight = base_weight * relevance

            if effective_weight > 0.0:
                ai_weighted_sum += score * effective_weight
                ai_weight_total += effective_weight
                if relevance >= 0.5 and score >= 0.55:
                    strong_ai_supporters += 1

            if relevance < 0.5 and score >= 0.5:
                context_positive_sum += score
                context_positive_count += 1

        ai_support_score = (
            ai_weighted_sum / ai_weight_total if ai_weight_total > 0.0 else 0.0
        )
        context_support_score = (
            context_positive_sum / context_positive_count
            if context_positive_count > 0
            else 0.0
        )

        return (
            float(np.clip(ai_support_score, 0.0, 1.0)),
            float(np.clip(context_support_score, 0.0, 1.0)),
            strong_ai_supporters,
        )

    @staticmethod
    def _anchor_blend(
        anchor_score: float,
        support_score: float,
        anchor_weight: float,
        floor_ratio: float,
        max_support_drag: float,
    ) -> float:
        """
        Blend corroborative support with a strong anchor without allowing
        low-relevance modules to collapse the score.
        """
        bounded_support = max(support_score, anchor_score - max_support_drag)
        blended = anchor_score * anchor_weight + bounded_support * (1.0 - anchor_weight)
        return float(max(blended, anchor_score * floor_ratio))

    # ------------------------------------------------------------------
    # Spatially-aware heatmap fusion
    # ------------------------------------------------------------------

    def _fuse_heatmaps(
        self,
        heatmaps: Dict[str, np.ndarray],
        weights: Dict[str, float],
        target_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fuse multiple heatmaps using spatially-aware combination.

        Uses a combination of:
        1. Weighted average (base fusion)
        2. Local max-pooling (preserve sharp anomalies)
        3. Variance-weighted boosting (highlight disagreement)

        Parameters
        ----------
        heatmaps : dict
            Module name -> heatmap (H, W) float32 [0, 1]
        weights : dict
            Module name -> weight
        target_shape : tuple
            Output shape (H, W)

        Returns
        -------
        fused : np.ndarray
            Grayscale fused heatmap [0, 1]
        colored : np.ndarray
            Color heatmap for visualization (BGR)
        """
        h, w = target_shape
        resized_heatmaps = {}

        # Resize all heatmaps to target shape
        for name, hm in heatmaps.items():
            if hm is None:
                continue
            hm = finalize_heatmap(
                hm,
                target_shape=(h, w),
                blur_ratio=0.008,
                lower_pct=4.0,
                upper_pct=99.0,
                gamma=0.92,
            )
            resized_heatmaps[name] = hm

        if not resized_heatmaps:
            fused = np.zeros((h, w), dtype=np.float32)
        else:
            # Stack heatmaps for vectorized operations
            hm_stack = np.stack(list(resized_heatmaps.values()), axis=0)
            hm_weights = np.array([weights.get(name, 0.0) for name in resized_heatmaps])

            # Normalize weights
            if hm_weights.sum() > 0:
                hm_weights = hm_weights / hm_weights.sum()
            else:
                hm_weights = np.ones(len(resized_heatmaps)) / len(resized_heatmaps)

            # Weighted average preserves confidence-weighted evidence.
            weighted_avg = np.tensordot(hm_weights, hm_stack, axes=([0], [0]))

            # Local max keeps sharp localized signals that might be diluted.
            local_max = np.max(hm_stack, axis=0)

            # Consensus emphasizes regions where multiple modules agree.
            consensus_map = np.tensordot(
                hm_weights,
                (hm_stack > 0.60).astype(np.float32),
                axes=([0], [0]),
            )

            # Variance map helps surface uncertain regions but with small influence.
            variance_map = np.var(hm_stack, axis=0)
            variance_boost = np.clip(variance_map / 0.15, 0, 1)

            # Combine: average-driven, with support from local peaks and consensus.
            fused = (
                0.55 * weighted_avg
                + 0.20 * local_max
                + 0.20 * consensus_map
                + 0.05 * variance_boost
            )

            fused = np.clip(fused, 0, 1)

        fused = finalize_heatmap(
            fused,
            target_shape=(h, w),
            blur_ratio=0.01,
            lower_pct=3.0,
            upper_pct=99.2,
            gamma=0.9,
        )

        # Create colored visualization with a perceptually stronger colormap.
        colored = colorize_heatmap(fused)

        return fused, colored

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fuse(
        self,
        results: Dict[str, Any],
        image_shape: Tuple[int, int],
        image_characteristics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Fuse module results into a comprehensive assessment.

        Parameters
        ----------
        results : dict
            Module name -> result dict containing:
            - confidence: float [0, 1]
            - heatmap: np.ndarray (optional)
        image_shape : tuple
            (H, W) or (H, W, C) of the original image
        image_characteristics : dict, optional
            Additional image metadata for adaptive weighting:
            - faces_found: int
            - image_dimensions: tuple
            - format: str ('jpeg', 'png', etc.)
            - jpeg_severity: float
            - noise_level: float

        Returns
        -------
        dict with keys:
            final_score : float
                Fused confidence [0, 1]
            raw_score : float
                Pre-calibration weighted average
            agreement : float
                Inter-module agreement [0, 1]
            epistemic_uncertainty : float
                Model confidence uncertainty [0, 1]
            aleatoric_uncertainty : float
                Inherent score variance [0, 1]
            confidence_interval : tuple
                95% CI (lower, upper) for final score
            fused_heatmap : np.ndarray
                Color heatmap (BGR) for visualization
            raw_heatmap : np.ndarray
                Grayscale fused heatmap [0, 1]
            contributions : list
                Per-module contribution details
            active_modules : list
                Modules that contributed to fusion
            failed_modules : list
                Modules that failed or didn't run
            weight_adjustments : dict
                Weight adjustments applied per module
        """
        h, w = image_shape[:2]

        # Identify active and failed modules
        active_modules = []
        failed_modules = []
        scores = []
        score_weights = []
        heatmaps = {}

        for module_name in self.base_weights:
            if module_name in results and results[module_name] is not None:
                mod_result = results[module_name]
                if "confidence" in mod_result:
                    active_modules.append(module_name)
                    scores.append(float(mod_result["confidence"]))
                    if mod_result.get("heatmap") is not None:
                        heatmaps[module_name] = mod_result["heatmap"]
            else:
                failed_modules.append(module_name)

        # Update reliability tracking
        for module_name in self.base_weights:
            success = module_name in active_modules
            self._update_reliability(module_name, success)

        # Compute adaptive weights
        adaptive_weights = self._compute_adaptive_weights(
            results, image_characteristics
        )

        # Extract weights for active modules
        active_weights = np.array(
            [adaptive_weights.get(m, 0.0) for m in active_modules], dtype=np.float32
        )

        # Normalize active weights
        if active_weights.sum() > 0:
            active_weights = active_weights / active_weights.sum()

        # Apply module calibration to individual scores BEFORE fusion
        calibrated_scores = []
        for i, module_name in enumerate(active_modules):
            raw_score_i = float(scores[i])
            calibrated_i = self.calibrator.calibrate_score(module_name, raw_score_i)
            calibrated_scores.append(calibrated_i)
        calibrated_scores_array = np.array(calibrated_scores, dtype=np.float32)

        # Compute raw weighted score with calibrated scores
        if len(calibrated_scores_array) > 0 and active_weights.sum() > 0:
            raw_score = float(np.sum(calibrated_scores_array * active_weights))
        else:
            raw_score = 0.0

        # Compute agreement and uncertainty
        agreement, epistemic, aleatoric = self._compute_agreement(
            calibrated_scores_array, active_weights
        )

        # Compute cross-module correlation boost
        correlation_boost, correlation_details = compute_cross_module_correlation(
            results, threshold=0.45
        )

        # Deep model anchor strategy - REFINED for AI generation detection
        #
        # KEY INSIGHT: deep_model is trained specifically for AI-generated content detection.
        # Heuristic modules are designed for camera forensics and edit detection. When they
        # disagree, deep_model should dominate for AI detection tasks.
        #
        # Strategy:
        # - deep_model >= 0.80: Very high confidence - trust it, heuristics are secondary
        # - deep_model >= 0.55: High confidence - blend with heuristics but maintain floor
        # - deep_model 0.30-0.55: Uncertain - use raw fusion
        # - deep_model < 0.30: Low confidence - heuristics can upgrade to suspicious
        deep_model_score = None
        if "deep_model" in results and results.get("deep_model") is not None:
            deep_model_score = float(results["deep_model"].get("confidence", -1))

        # Purpose-aware corroboration from non-deep modules.
        ai_support_score, context_support_score, strong_ai_supporters = (
            self._compute_purpose_aligned_support(
                active_modules, calibrated_scores_array, adaptive_weights
            )
        )
        heuristic_scores = [
            float(s)
            for i, s in enumerate(calibrated_scores_array)
            if active_modules[i] != "deep_model"
        ]
        heuristic_avg = float(np.mean(heuristic_scores)) if heuristic_scores else 0.0
        contextual_bonus = max(0.0, context_support_score - 0.5) * 0.08

        if deep_model_score is not None:
            if deep_model_score >= 0.80:
                # VERY HIGH CONFIDENCE: the DL model is the primary detector.
                final_score = self._anchor_blend(
                    anchor_score=deep_model_score,
                    support_score=ai_support_score + contextual_bonus,
                    anchor_weight=0.86,
                    floor_ratio=0.90,
                    max_support_drag=0.12,
                )

            elif deep_model_score >= 0.60:
                # HIGH CONFIDENCE: corroboration matters, but only from relevant modules.
                final_score = self._anchor_blend(
                    anchor_score=deep_model_score,
                    support_score=ai_support_score + contextual_bonus,
                    anchor_weight=0.76,
                    floor_ratio=0.82,
                    max_support_drag=0.16,
                )

            elif deep_model_score >= 0.45:
                # MODERATE CONFIDENCE: only AI-relevant heuristics should sway the score.
                if strong_ai_supporters >= 2 or ai_support_score >= 0.55:
                    final_score = deep_model_score * 0.58 + ai_support_score * 0.42
                else:
                    final_score = max(raw_score, deep_model_score * 0.92)

            elif deep_model_score >= 0.30:
                # LOW-MODERATE: DL model uncertain
                # Let heuristics influence the score more
                if strong_ai_supporters >= 3:
                    final_score = max(raw_score, 0.55)
                elif strong_ai_supporters >= 2 and ai_support_score >= 0.50:
                    final_score = max(raw_score, 0.45)
                else:
                    final_score = raw_score
            else:
                # VERY LOW: only consistent AI-specific forensics should raise suspicion.
                if strong_ai_supporters >= 4 and ai_support_score >= 0.62:
                    final_score = 0.40
                elif strong_ai_supporters >= 3 and ai_support_score >= 0.56:
                    final_score = 0.35
                else:
                    final_score = raw_score
        else:
            # No deep_model available - use raw fusion
            final_score = raw_score

        # Apply correlation boost (only increases score, never decreases)
        if correlation_boost > 1.0:
            final_score = min(1.0, final_score * correlation_boost)

        # REMOVED: Agreement-based calibration that was regressing toward 0.5 on low agreement.
        # This was punishing correct deep_model predictions when heuristic modules (designed for
        # camera forensics) didn't agree. The heuristic modules are now calibrated above to
        # better detect AI generation, so we trust the fused score.
        #
        # Previous code (removed):
        # if deep_model_score is None or deep_model_score < 0.55:
        #     calibration_factor = 0.25 * (1.0 - agreement)
        #     final_score = final_score * (1.0 - calibration_factor) + 0.5 * calibration_factor

        final_score = float(np.clip(final_score, 0, 1))

        # Compute confidence interval
        ci_lower, ci_upper = self._compute_confidence_interval(
            calibrated_scores_array, active_weights, final_score
        )

        # Build contribution details with calibrated scores
        contributions = []
        for i, module_name in enumerate(active_modules):
            contributions.append(
                {
                    "module": module_name,
                    "weight": float(adaptive_weights.get(module_name, 0.0)),
                    "raw_score": float(scores[i]),
                    "calibrated_score": float(calibrated_scores[i]),
                    "weighted_contribution": float(
                        calibrated_scores[i] * adaptive_weights.get(module_name, 0.0)
                    ),
                }
            )

        # Sort by contribution
        contributions.sort(key=lambda x: x["weighted_contribution"], reverse=True)

        # Fuse heatmaps
        raw_heatmap, fused_heatmap = self._fuse_heatmaps(
            heatmaps, adaptive_weights, (h, w)
        )

        # Compute weight adjustments for transparency
        weight_adjustments = {}
        for module_name in self.base_weights:
            base = self.base_weights[module_name]
            adjusted = adaptive_weights.get(module_name, 0.0)
            if abs(adjusted - base) > 0.01:
                weight_adjustments[module_name] = (
                    adjusted / base if base > 0 else adjusted
                )

        return {
            "final_score": final_score,
            "raw_score": raw_score,
            "agreement": agreement,
            "epistemic_uncertainty": epistemic,
            "aleatoric_uncertainty": aleatoric,
            "confidence_interval": (ci_lower, ci_upper),
            "fused_heatmap": fused_heatmap,
            "raw_heatmap": raw_heatmap,
            "contributions": contributions,
            "active_modules": active_modules,
            "failed_modules": failed_modules,
            "weight_adjustments": weight_adjustments,
            "correlation_boost": correlation_boost,
            "correlation_details": correlation_details,
            "ai_support_score": ai_support_score,
            "context_support_score": context_support_score,
        }

    # ------------------------------------------------------------------
    # Reliability reporting
    # ------------------------------------------------------------------

    def get_reliability_report(self) -> Dict[str, Dict]:
        """
        Get current reliability status for all modules.

        Returns
        -------
        report : dict
            Module name -> reliability metrics
        """
        report = {}
        for name, rel in self.module_reliability.items():
            report[name] = {
                "base_weight": rel.base_weight,
                "current_weight": rel.base_weight * rel.reliability_score,
                "reliability_score": rel.reliability_score,
                "success_count": rel.success_count,
                "failure_count": rel.failure_count,
                "min_weight": rel.min_weight,
            }
        return report

    def reset_reliability(self) -> None:
        """Reset all module reliability tracking."""
        for name, rel in self.module_reliability.items():
            rel.reliability_score = 1.0
            rel.success_count = 0
            rel.failure_count = 0
