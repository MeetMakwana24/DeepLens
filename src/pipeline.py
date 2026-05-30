from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.forensics.deepfake import get_analyzer as get_deepfake_analyzer_singleton
from src.forensics.ela import ELAAnalyzer
from src.forensics.face_consistency import FaceConsistencyAnalyzer
from src.forensics.fft_spectral import FFTSpectralAnalyzer
from src.forensics.metadata import MetadataAnalyzer
from src.forensics.noise import NoiseAnalyzer
from src.forensics.patch_analysis import PatchAnalysisAnalyzer
from src.forensics.cfa import CFAAnalyzer
from src.fusion import ScoreFusionEngine
from src.provenance import ProvenanceClassifier


class ConfidenceCalibrator:
    def calibrate(
        self, fusion_result: Dict[str, Any], feature_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        raw_score = float(
            fusion_result.get("raw_score", fusion_result.get("final_score", 0.0))
        )
        anchored_score = float(fusion_result.get("final_score", raw_score))
        agreement = float(fusion_result.get("agreement", 0.0))
        ai_support_score = float(fusion_result.get("ai_support_score", 0.0))
        deep_model_score = float(
            feature_results.get("deep_model", {}).get("confidence", 0.0)
        )

        supporting = sum(
            1
            for name, result in feature_results.items()
            if name in {"deep_model", "frequency", "noise", "face_consistency", "patch_analysis"}
            and float(result.get("confidence", 0.0)) >= 0.55
        )

        metadata_score = float(
            feature_results.get("metadata", {}).get("confidence", 0.0)
        )
        patch_score = float(
            feature_results.get("patch_analysis", {}).get("confidence", 0.0)
        )

        support_boost = min(0.08, supporting * 0.015)
        ai_support_boost = min(0.05, max(0.0, ai_support_score - 0.5) * 0.20)
        agreement_shift = (agreement - 0.5) * 0.08
        metadata_shift = min(0.03, metadata_score * 0.05)
        patch_shift = min(0.03, patch_score * 0.04)

        calibrated_score = float(
            np.clip(
                anchored_score
                + support_boost
                + ai_support_boost
                + agreement_shift
                + metadata_shift
                + patch_shift,
                0.0,
                1.0,
            )
        )

        if deep_model_score >= 0.60:
            calibrated_score = max(calibrated_score, anchored_score, deep_model_score * 0.82)
        else:
            calibrated_score = max(calibrated_score, anchored_score)

        reliability = float(
            np.clip(0.55 * agreement + 0.45 * min(1.0, supporting / 5.0), 0.0, 1.0)
        )

        return {
            "raw_score": raw_score,
            "anchored_score": anchored_score,
            "calibrated_score": calibrated_score,
            "reliability": reliability,
            "supporting_modules": supporting,
            "details": (
                f"Calibration refined anchored fusion score {anchored_score * 100:.1f}% "
                f"(raw weighted score {raw_score * 100:.1f}%) to {calibrated_score * 100:.1f}% "
                f"using agreement ({agreement:.2f}) and {supporting} AI-relevant supporting branches."
            ),
        }


class ExplainabilityEngine:
    def build(
        self,
        feature_results: Dict[str, Dict[str, Any]],
        fusion_result: Dict[str, Any],
        calibration_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        contributions = fusion_result.get("contributions", [])
        top = contributions[:3]
        evidence_lines = [
            f"{item['module']}: contribution={item['weighted_contribution'] * 100:.1f}%, score={item['calibrated_score'] * 100:.1f}%"
            for item in top
        ]

        textual_summary = (
            f"Top contributing branches: {', '.join(item['module'] for item in top) if top else 'none'}. "
            f"Reliability is {calibration_result.get('reliability', 0.0) * 100:.1f}% based on branch agreement."
        )

        return {
            "top_contributors": top,
            "evidence_lines": evidence_lines,
            "summary": textual_summary,
        }


class ForensicsPipeline:
    def __init__(self):
        self.metadata_analyzer = MetadataAnalyzer()
        self.noise_analyzer = NoiseAnalyzer()
        self.deepfake_analyzer = get_deepfake_analyzer_singleton(calibrate=False)
        self.fft_analyzer = FFTSpectralAnalyzer()
        self.face_analyzer = FaceConsistencyAnalyzer()
        self.ela_analyzer = ELAAnalyzer()
        self.patch_analyzer = PatchAnalysisAnalyzer()
        self.cfa_analyzer = CFAAnalyzer()
        self.fusion_engine = ScoreFusionEngine()
        self.calibrator = ConfidenceCalibrator()
        self.explainer = ExplainabilityEngine()
        self.provenance_classifier = ProvenanceClassifier()

    def analyze(self, image_path: str, progress_callback=None) -> Dict[str, Any]:
        normalized = self._normalize(image_path)
        normalized_path = normalized["normalized_path"]
        jpeg_path = normalized.get("jpeg_path", normalized_path)
        self._cfa_original_path = normalized["original_path"]
        self._compression_original_path = normalized["original_path"]
        self._jpeg_path = jpeg_path  # Store for compression and CFA analysis
        try:
            # Metadata analysis MUST run on the original image (pre-normalization)
            # to examine its byte headers, format encoding, and EXIF/XMP tags.
            metadata_result = self.metadata_analyzer.analyze(image_path)

            feature_map = {
                "frequency": self.fft_analyzer.analyze,
                "noise": self.noise_analyzer.analyze,
                "compression": self._analyze_compression,
                "deep_model": self._analyze_deep_model,
                "face_consistency": self.face_analyzer.analyze,
                "patch_analysis": self.patch_analyzer.analyze,
                "cfa": self._analyze_cfa,
            }

            feature_results: Dict[str, Dict[str, Any]] = {"metadata": metadata_result}

            total_features = len(feature_map)
            if progress_callback:
                progress_callback("metadata", 0, total_features)

            with ThreadPoolExecutor(max_workers=total_features) as executor:
                futures = {
                    executor.submit(func, normalized_path): name
                    for name, func in feature_map.items()
                }
                completed_count = 0
                for future in as_completed(futures):
                    name = futures[future]
                    try:
                        feature_results[name] = future.result()
                    except Exception as exc:
                        feature_results[name] = {
                            "confidence": 0.0,
                            "heatmap": None,
                            "details": f"{name} analysis failed: {exc}",
                        }
                    completed_count += 1
                    if progress_callback:
                        progress_callback(name, completed_count, total_features)

            image_shape = normalized["image_shape"]

            # Build image characteristics for adaptive fusion
            image_chars = {
                "faces_found": feature_results.get("face_consistency", {}).get("faces_found", 0),
                "image_dimensions": (image_shape[1], image_shape[0]),
                "format": "jpeg" if normalized.get("is_jpeg") else "png",
                "jpeg_severity": feature_results.get("compression", {}).get("jpeg_severity", 0.0),
                "noise_level": feature_results.get("noise", {}).get("image_characteristics", {}).get("noise_level", 0.0),
            }

            # Run image type classification for adaptive thresholds
            img = cv2.imread(normalized["normalized_path"])
            if img is not None:
                type_context = self.fusion_engine.image_classifier.classify(img, feature_results)
                image_chars.update(type_context)

            fusion_result = self.fusion_engine.fuse(feature_results, image_shape, image_chars)
            calibration_result = self.calibrator.calibrate(
                fusion_result, feature_results
            )
            explainability = self.explainer.build(
                feature_results, fusion_result, calibration_result
            )

            fusion_result["raw_score"] = fusion_result.get(
                "raw_score", fusion_result.get("final_score", 0.0)
            )
            fusion_result["final_score"] = calibration_result["calibrated_score"]
            fusion_result["calibration"] = calibration_result
            fusion_result["explainability"] = explainability

            # Source attribution / provenance classification
            provenance = self.provenance_classifier.classify(feature_results, fusion_result)

            return {
                "normalization": normalized,
                "results": feature_results,
                "fusion_result": fusion_result,
                "provenance": provenance,
                "pipeline_stages": {
                    "normalization": normalized,
                    "metadata": metadata_result,
                    "feature_extraction": feature_results,
                    "fusion": fusion_result,
                    "calibration": calibration_result,
                    "explainability": explainability,
                    "provenance": provenance,
                },
            }
        finally:
            # Clean up both JPEG and PNG temp files
            for key in ("normalized_path", "jpeg_path"):
                temp_path = normalized.get(key)
                original_path = normalized.get("original_path")
                if temp_path and temp_path != original_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    def _analyze_compression(self, image_path: str) -> Dict[str, Any]:
        """Run ELA on the original file to preserve true compression history."""
        original_path = getattr(self, "_compression_original_path", image_path)
        return self.ela_analyzer.analyze(original_path)

    def _analyze_deep_model(self, image_path: str) -> Dict[str, Any]:
        """Run the transformer branch with attention heatmap generation enabled."""
        return self.deepfake_analyzer.analyze(image_path, compute_heatmap=True)

    def _analyze_cfa(self, normalized_path: str) -> Dict[str, Any]:
        """CFA analysis runs on JPEG version for accurate sensor pattern detection."""
        # Use JPEG path if available (for compression-sensitive analysis)
        jpeg_path = getattr(self, "_jpeg_path", normalized_path)
        original_path = getattr(self, "_cfa_original_path", None)
        if original_path:
            delattr(self, "_cfa_original_path")
        return self.cfa_analyzer.analyze(jpeg_path, original_path=original_path)

    def _normalize(self, image_path: str) -> Dict[str, Any]:
        # Detect original format to preserve for compression-sensitive modules
        original_ext = os.path.splitext(image_path)[1].lower()
        is_jpeg = original_ext in ('.jpg', '.jpeg')

        with Image.open(image_path) as image:
            normalized = ImageOps.exif_transpose(image).convert("RGB")
            width, height = normalized.size

            max_edge = 2048
            scale = min(1.0, max_edge / max(width, height))
            resized = normalized
            if scale < 1.0:
                resized = normalized.resize(
                    (max(1, int(width * scale)), max(1, int(height * scale))),
                    Image.Resampling.LANCZOS,
                )

            # Create JPEG version for compression-sensitive modules (ELA, CFA)
            jpeg_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            jpeg_tmp.close()
            resized.save(jpeg_tmp.name, format="JPEG", quality=95)

            # Create PNG version for other modules (noise, frequency, deep_model)
            png_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            png_tmp.close()
            resized.save(png_tmp.name, format="PNG")

        cv_img = cv2.imread(png_tmp.name)
        if cv_img is None:
            raise ValueError("Normalization produced an unreadable image.")

        return {
            "original_path": image_path,
            "normalized_path": png_tmp.name,  # Default for most modules
            "jpeg_path": jpeg_tmp.name,       # For ELA and CFA
            "image_shape": cv_img.shape,
            "original_size": (width, height),
            "normalized_size": (cv_img.shape[1], cv_img.shape[0]),
            "is_jpeg": is_jpeg,
            "original_format": original_ext,
            "details": (
                f"Orientation normalized, RGB conversion applied, created JPEG (q=95) and PNG versions, "
                f"final size {cv_img.shape[1]}x{cv_img.shape[0]}."
            ),
        }
