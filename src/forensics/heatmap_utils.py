from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def _robust_minmax(values: np.ndarray, lower_pct: float = 5.0, upper_pct: float = 99.0) -> np.ndarray:
    """Robustly normalize a map into [0, 1] using percentile clipping."""
    arr = np.nan_to_num(values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return np.zeros_like(arr, dtype=np.float32)

    sample = arr[finite_mask]
    lo = float(np.percentile(sample, lower_pct))
    hi = float(np.percentile(sample, upper_pct))

    if hi - lo < 1e-8:
        mn = float(sample.min())
        mx = float(sample.max())
        if mx - mn < 1e-8:
            return np.zeros_like(arr, dtype=np.float32)
        out = (arr - mn) / (mx - mn)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    out = (arr - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _odd_kernel_for_shape(shape: Tuple[int, int], blur_ratio: float, min_kernel: int = 3, max_kernel: int = 41) -> int:
    h, w = shape
    base = int(round(min(h, w) * max(0.0, blur_ratio)))
    base = max(min_kernel, min(max_kernel, base))
    if base % 2 == 0:
        base += 1
    return max(3, base)


def finalize_heatmap(
    raw_map: np.ndarray,
    target_shape: Optional[Tuple[int, int]] = None,
    *,
    blur_ratio: float = 0.015,
    lower_pct: float = 5.0,
    upper_pct: float = 99.0,
    gamma: float = 0.9,
) -> np.ndarray:
    """
    Build a stable, visually faithful heatmap in [0,1] float32.

    Steps:
    1) robust percentile normalization
    2) optional resize
    3) light smoothing to suppress block seams
    4) robust normalization again and optional gamma shaping
    """
    hm = _robust_minmax(raw_map, lower_pct=lower_pct, upper_pct=upper_pct)

    if target_shape is not None and hm.shape != target_shape:
        src_h, src_w = hm.shape[:2]
        dst_h, dst_w = target_shape
        interp = cv2.INTER_CUBIC if dst_h > src_h or dst_w > src_w else cv2.INTER_AREA
        hm = cv2.resize(hm, (dst_w, dst_h), interpolation=interp)

    if blur_ratio > 0 and hm.size > 0:
        k = _odd_kernel_for_shape(hm.shape[:2], blur_ratio=blur_ratio)
        hm = cv2.GaussianBlur(hm, (k, k), 0)

    hm = _robust_minmax(hm, lower_pct=lower_pct, upper_pct=upper_pct)

    if gamma > 0 and abs(gamma - 1.0) > 1e-6:
        hm = np.power(hm, gamma)

    return np.clip(hm, 0.0, 1.0).astype(np.float32)


def colorize_heatmap(heatmap: np.ndarray, colormap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
    """Convert [0,1] heatmap to BGR color map using a perceptually better LUT."""
    hm_u8 = (np.clip(heatmap, 0.0, 1.0) * 255.0).astype(np.uint8)
    try:
        return cv2.applyColorMap(hm_u8, colormap)
    except Exception:
        return cv2.applyColorMap(hm_u8, cv2.COLORMAP_MAGMA)
