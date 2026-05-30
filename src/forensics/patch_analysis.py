from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np

try:
    from .heatmap_utils import finalize_heatmap
except ImportError:
    from heatmap_utils import finalize_heatmap


class PatchAnalysisAnalyzer:
    """
    Local patch consistency analysis.

    The goal is to catch abrupt local statistical changes that may be caused
    by inpainting, copy-paste editing, or uneven synthetic rendering quality.
    """

    DEFAULT_GRID_SIZE = 16
    DEFAULT_MIN_PATCH_SIZE = 32
    DEFAULT_MAX_PATCH_SIZE = 256

    def __init__(
        self,
        patch_size: int | None = None,
        grid_size: int | None = None,
        min_dimension_percent: float = 0.08,
    ):
        self.patch_size = patch_size
        self.grid_size = grid_size or self.DEFAULT_GRID_SIZE
        self.min_dimension_percent = min_dimension_percent

    def _calculate_patch_size(self, height: int, width: int) -> int:
        if self.patch_size is not None:
            return self.patch_size

        min_dim = min(height, width)
        patch_size = max(
            self.DEFAULT_MIN_PATCH_SIZE,
            min(int(min_dim * self.min_dimension_percent), self.DEFAULT_MAX_PATCH_SIZE)
        )
        return patch_size

    def analyze(self, image_path: str) -> Dict[str, Any]:
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError("Could not read image.")

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            h, w = gray.shape

            if self.patch_size is not None:
                ps = self.patch_size
                rows = max(1, int(np.ceil(h / ps)))
                cols = max(1, int(np.ceil(w / ps)))
                method_used = f"fixed_size={ps}"
            else:
                rows = self.grid_size
                cols = self.grid_size
                ps = min(h // rows, w // cols)
                ps = max(self.DEFAULT_MIN_PATCH_SIZE, ps)
                method_used = f"grid={rows}x{cols}"

            entropy_map = np.zeros((rows, cols), dtype=np.float32)
            texture_map = np.zeros((rows, cols), dtype=np.float32)
            edge_map = np.zeros((rows, cols), dtype=np.float32)
            uniform_mask = np.ones((rows, cols), dtype=np.float32)

            for r in range(rows):
                for c in range(cols):
                    y0, y1 = r * ps, min((r + 1) * ps, h)
                    x0, x1 = c * ps, min((c + 1) * ps, w)
                    patch = gray[y0:y1, x0:x1]
                    if patch.size == 0:
                        continue

                    hist = cv2.calcHist([patch.astype(np.uint8)], [0], None, [32], [0, 256]).ravel()
                    hist /= hist.sum() + 1e-8
                    entropy = -np.sum(hist * np.log2(hist + 1e-8))

                    lap = cv2.Laplacian(patch, cv2.CV_32F)
                    texture = float(np.var(lap))

                    sobel_x = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
                    sobel_y = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
                    edge_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
                    edge_strength = float(np.mean(edge_magnitude))

                    edge_direction = np.arctan2(sobel_y, sobel_x + 1e-8)
                    dir_variance = float(np.var(edge_direction[edge_magnitude > np.percentile(edge_magnitude, 50)]))

                    lap_abs = np.abs(lap)
                    sharpness = float(np.percentile(lap_abs, 95))

                    edge_discontinuity = 0.0
                    if edge_magnitude.size > 16:
                        binary_edges = (edge_magnitude > np.percentile(edge_magnitude, 75)).astype(np.uint8)
                        contours, _ = cv2.findContours(binary_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        if contours:
                            perimeters = [cv2.arcLength(c, True) for c in contours]
                            areas = [cv2.contourArea(c) for c in contours]
                            if areas and max(areas) > 0:
                                compactness = np.mean([p**2 / (a + 1) for p, a in zip(perimeters, areas) if a > 0])
                                edge_discontinuity = min(1.0, compactness / 100.0)

                    edge_consistency = (1.0 - min(1.0, dir_variance / 3.14)) * 0.4 + edge_discontinuity * 0.3 + (1.0 - min(1.0, sharpness / 50.0)) * 0.3
                    edge_score = edge_strength * (1.0 + edge_consistency * 0.5)

                    entropy_map[r, c] = entropy
                    texture_map[r, c] = texture
                    edge_map[r, c] = edge_score

                    patch_std = float(np.std(patch))
                    if patch_std < 2.0 or edge_score < 0.5:
                        uniform_mask[r, c] = 0.0

            def _robust_normalize(values: np.ndarray) -> np.ndarray:
                flat = values.flatten()
                q25 = float(np.percentile(flat, 25))
                q75 = float(np.percentile(flat, 75))
                iqr = q75 - q25
                median = float(np.percentile(flat, 50))
                if iqr < 1e-8:
                    return np.zeros_like(values, dtype=np.float32)
                normalized = np.abs((values - median) / iqr)
                return np.clip(normalized / 3.0, 0.0, 1.0).astype(np.float32)

            entropy_anomaly = _robust_normalize(entropy_map)
            texture_anomaly = _robust_normalize(texture_map)
            edge_anomaly = _robust_normalize(edge_map)

            combined = (
                0.35 * entropy_anomaly +
                0.40 * texture_anomaly +
                0.25 * edge_anomaly
            ) * uniform_mask

            non_uniform_count = int(np.sum(uniform_mask > 0))
            total_patches = rows * cols
            uniform_ratio = 1.0 - (non_uniform_count / max(1, total_patches))

            if non_uniform_count > 0:
                suspicious_ratio = float(np.mean(combined[uniform_mask > 0] > 0.60))
                confidence = float(np.clip(0.65 * float(combined[uniform_mask > 0].mean()) + 0.35 * suspicious_ratio, 0.0, 1.0))
            else:
                suspicious_ratio = 0.0
                confidence = 0.0

            heatmap = finalize_heatmap(
                combined,
                target_shape=(h, w),
                blur_ratio=0.014,
                lower_pct=3.0,
                upper_pct=99.2,
                gamma=0.9,
            )

            details = (
                f"Patch Analysis Score: {confidence * 100:.1f}%\n"
                f"  Grid Size         : {rows}x{cols}\n"
                f"  Patch Size        : {ps} px\n"
                f"  Method            : {method_used}\n"
                f"  Uniform Regions  : {uniform_ratio * 100:.1f}%\n"
                f"  Mean Entropy      : {float(entropy_map.mean()):.3f}\n"
                f"  Mean Texture Var  : {float(texture_map.mean()):.3f}\n"
                f"  Mean Edge Strength: {float(edge_map.mean()):.3f}\n"
                f"  Suspicious Patches: {suspicious_ratio * 100:.1f}%"
            )

            return {
                "confidence": confidence,
                "heatmap": heatmap,
                "details": details,
                "patch_rows": rows,
                "patch_cols": cols,
                "patch_size": ps,
                "method": method_used,
                "suspicious_ratio": suspicious_ratio,
                "uniform_ratio": uniform_ratio,
            }
        except Exception as exc:
            return {
                "confidence": 0.0,
                "heatmap": None,
                "details": f"Patch analysis failed: {exc}",
                "patch_rows": 0,
                "patch_cols": 0,
                "patch_size": 0,
                "method": "none",
                "suspicious_ratio": 0.0,
                "uniform_ratio": 0.0,
            }
