"""
Color Filter Array (CFA) Analysis Module — Deepfake / AI-Image Detection.

Camera sensors use a Color Filter Array (typically Bayer pattern) where each
pixel captures only one color channel. The missing colors are interpolated
from neighboring pixels, leaving characteristic artifacts.

Key detection signals:
    1. **Prediction‑error variance**: In real Bayer images, the green channel
       shows high prediction error at R/B positions because of interpolation.
    2. **Green channel quality**: Bayer has 2× green pixels, so green should
       be cleaner than R and B.
    3. **Inter‑channel correlation**: Real cameras show moderate correlations.
    4. **Demosaicing artifacts**: Checkerboard patterns appear at edges.

AI‑generated images lack these sensor‑specific footprints.
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional

try:
    from .heatmap_utils import finalize_heatmap
except ImportError:
    from heatmap_utils import finalize_heatmap


class CFAAnalyzer:
    """
    Color Filter Array analysis for detecting camera sensor signatures.

    Parameters
    ----------
    block_size : int
        Block size for local analysis (default 64).
    debug : bool
        Print raw scores for diagnosis.
    """

    # Thresholds for periodicity (Bayer CFA spectral peak ratio)
    # Real cameras:  ratio ~ 2-8  → periodicity_score ~ 0.25-1.0
    # AI images:     ratio ~ 0.8-1.2 → periodicity_score ~ 0.0-0.05
    _PERIODICITY_STRONG = 0.35   # Score ≥ 0.35 → confident CFA present (real camera)
    _PERIODICITY_WEAK   = 0.12   # Score ≥ 0.12 → weak CFA hint (borderline)
    # Green channel quality thresholds (observed 0.10-0.40 for both classes)
    _GREEN_QUALITY_MIN  = 0.20
    _GREEN_QUALITY_MAX  = 0.50

    def __init__(self, block_size: int = 64, debug: bool = False):
        self.block_size = block_size
        self.debug = debug
        self._original_path: Optional[str] = None

    def set_original_path(self, path: str) -> None:
        """Store original JPEG path for spectral analysis."""
        self._original_path = path

    def get_original_path(self) -> Optional[str]:
        """Get the original JPEG path if available."""
        return self._original_path

    def _load_image_for_spectral(self) -> Optional[np.ndarray]:
        """Load original image for FFT spectral analysis if available."""
        if self._original_path:
            img = cv2.imread(self._original_path)
            if img is not None:
                return img
        return None

    def analyze(
        self, image_path: str, original_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze image for CFA/sensor signatures.

        Returns
        -------
        dict with keys:
            confidence, heatmap, details, periodicity_score, green_quality,
            cfa_present, demosaic_score, reliability
        """
        try:
            if original_path:
                self.set_original_path(original_path)

            img = cv2.imread(image_path)
            if img is None:
                return self._error_result("Could not read image.")

            h, w = img.shape[:2]
            b, g, r = cv2.split(img)

            b_float = b.astype(np.float32)
            g_float = g.astype(np.float32)
            r_float = r.astype(np.float32)

            # Use original if available for spectral, otherwise use current
            spectral_img = self._load_image_for_spectral()
            if spectral_img is None:
                spectral_img = img

            # 1. Periodicity (prediction‑error variance)
            periodicity_score, periodicity_map = self._detect_periodicity(
                g_float, b_float, r_float, spectral_img
            )

            # 2. Green channel quality
            green_quality = self._green_channel_quality(r_float, g_float, b_float)

            # 3. Inter‑channel correlation
            correlation_score, correlation_map = self._inter_channel_correlation(
                r_float, g_float, b_float
            )

            # 4. Demosaicing artifacts
            demosaic_score, demosaic_map = self._detect_demosaic_artifacts(
                r_float, g_float, b_float
            )

            if self.debug:
                print(f"[DEBUG] periodicity_score: {periodicity_score:.4f} (weak={self._PERIODICITY_WEAK})")
                print(f"[DEBUG] green_quality: {green_quality:.4f}")
                print(f"[DEBUG] correlation_score: {correlation_score:.4f}")
                print(f"[DEBUG] demosaic_score: {demosaic_score:.4f}")

            # ── Convert metrics to suspicion scores (higher = more AI-like) ──────────

            # Determine CFA presence from periodicity score
            cfa_present = periodicity_score >= self._PERIODICITY_WEAK
            cfa_strong  = periodicity_score >= self._PERIODICITY_STRONG

            # ── Spatial CFA Inconsistency ─────────────────────────────────────────────
            # KEY INSIGHT: AI-modified images (deepfakes, face-swaps, inpainting) are
            # built on top of real photos, so the GLOBAL CFA score is still high.
            # However, AI-synthesised regions (e.g. the face) lack Bayer artefacts,
            # while the rest of the image retains them.
            # → Coefficient of Variation (std / mean) of block-level scores is the
            #   signal: real images have UNIFORM CFA blocks; deepfakes have MIXED blocks.
            block_vals = periodicity_map.flatten()
            nonzero = block_vals[block_vals > 0]
            if len(nonzero) >= 4:
                blk_mean = float(np.mean(nonzero))
                blk_std  = float(np.std(nonzero))
                # Normalise: CoV=0 for uniform real image, CoV>0.5 for mixed deepfake.
                # Scale so CoV=0.6 → inconsistency=1.0
                cfa_inconsistency = float(np.clip(blk_std / (blk_mean + 0.05) / 0.6, 0.0, 1.0))
            else:
                cfa_inconsistency = 0.0

            # Also compute correlation map spatial inconsistency (cross-check)
            corr_vals = correlation_map.flatten()
            nonzero_c = corr_vals[corr_vals > 0]
            if len(nonzero_c) >= 4:
                corr_blk_std = float(np.std(nonzero_c))
                corr_blk_mean = float(np.mean(nonzero_c))
                corr_inconsistency = float(np.clip(corr_blk_std / (corr_blk_mean + 0.05) / 0.5, 0.0, 1.0))
            else:
                corr_inconsistency = 0.0

            # Combined spatial inconsistency (weighted; periodicity is more diagnostic)
            spatial_inconsistency = float(np.clip(
                0.65 * cfa_inconsistency + 0.35 * corr_inconsistency, 0.0, 1.0
            ))

            if self.debug:
                print(f"[DEBUG] cfa_inconsistency: {cfa_inconsistency:.4f}")
                print(f"[DEBUG] corr_inconsistency: {corr_inconsistency:.4f}")
                print(f"[DEBUG] spatial_inconsistency: {spatial_inconsistency:.4f}")

            # Green quality suspicion (fires only at extremes)
            if green_quality < self._GREEN_QUALITY_MIN:
                green_suspicion = float(
                    np.clip((self._GREEN_QUALITY_MIN - green_quality) / 0.20, 0, 1)
                )
            elif green_quality > self._GREEN_QUALITY_MAX:
                green_suspicion = float(
                    np.clip((green_quality - self._GREEN_QUALITY_MAX) / 0.15, 0, 1)
                )
            else:
                green_suspicion = 0.0

            # channel_score() already returns suspicion (0=real, 1=AI)
            correlation_suspicion = correlation_score

            # Demosaic: low ratio = AI-like (no zipper artefacts).
            demosaic_suspicion = float(np.clip(1.0 - demosaic_score, 0, 1))

            # Reliability: agreement between sub-scores (display only)
            periodicity_suspicion = float(np.clip(1.0 - periodicity_score, 0, 1))
            suspicion_scores = [periodicity_suspicion, green_suspicion,
                                 correlation_suspicion, demosaic_suspicion]
            reliability = self._compute_reliability(suspicion_scores)

            # ── Confidence fusion ─────────────────────────────────────────────────────
            #
            # FOUR-BRANCH REGIME:
            #
            # 1. Strong + INCONSISTENT CFA  → AI-modified / deepfake
            #    (Real photo base with AI regions grafted in)
            #    periodicity_score ≥ STRONG but spatial_inconsistency is HIGH
            #
            # 2. Strong + CONSISTENT CFA    → Real camera capture
            #    periodicity_score ≥ STRONG, spatial_inconsistency LOW
            #
            # 3. Weak CFA (borderline)      → Compressed real or lightly modified
            #    0.12 ≤ periodicity_score < 0.35
            #
            # 4. No CFA                     → Purely AI-generated (diffusion, GAN)
            #    periodicity_score < 0.12

            # Inconsistency threshold: above this the image is spatially inconsistent
            INCONSISTENCY_THRESHOLD = 0.35  # CoV ratio normalised

            if cfa_strong and spatial_inconsistency >= INCONSISTENCY_THRESHOLD:
                # Branch 1: AI-modified / deepfake
                # Global CFA present (real base) but spatially inconsistent (AI regions).
                # Inconsistency is the primary signal; correlation refines.
                base_confidence  = 0.40
                incon_modifier   = 0.35 * spatial_inconsistency  # up to +0.35
                corr_modifier    = 0.15 * correlation_suspicion  # up to +0.15
                green_mod        = 0.05 * green_suspicion
                confidence = float(np.clip(
                    base_confidence + incon_modifier + corr_modifier + green_mod,
                    0.35, 0.90,
                ))

            elif cfa_strong:
                # Branch 2: Uniform strong CFA → almost certainly real camera.
                # Correlation and inconsistency both low; cap confidence low.
                base_confidence = 0.04
                corr_modifier   = 0.10 * correlation_suspicion
                incon_modifier  = 0.10 * spatial_inconsistency
                confidence = float(np.clip(
                    base_confidence + corr_modifier + incon_modifier, 0.0, 0.25
                ))

            elif cfa_present:
                # Branch 3: Weak CFA — likely real but compressed or lightly modified.
                # Allow inconsistency to push confidence into mid-range.
                base_confidence = 0.12
                incon_modifier  = 0.30 * spatial_inconsistency
                corr_modifier   = 0.20 * correlation_suspicion
                green_mod       = 0.05 * green_suspicion
                confidence = float(np.clip(
                    base_confidence + incon_modifier + corr_modifier + green_mod,
                    0.0, 0.65,
                ))

            else:
                # Branch 4: No CFA pattern → purely AI-generated (diffusion / GAN).
                # Highest base suspicion; correlation and demosaic refine upward.
                base_confidence = 0.50
                corr_modifier   = 0.30 * correlation_suspicion
                green_mod       = 0.10 * green_suspicion
                demosaic_mod    = 0.10 * (1.0 - demosaic_score)
                confidence = float(np.clip(
                    base_confidence + corr_modifier + green_mod + demosaic_mod,
                    0.35, 1.0,
                ))

            heatmap = self._generate_heatmap(
                periodicity_map, correlation_map, demosaic_map, (h, w)
            )

            details = self._build_details(
                confidence,
                periodicity_score,
                green_quality,
                correlation_score,
                demosaic_score,
                cfa_present,
                reliability,
                spatial_inconsistency,
            )

            return {
                "confidence": confidence,
                "heatmap": heatmap,
                "details": details,
                "periodicity_score": periodicity_score,
                "green_quality": green_quality,
                "cfa_present": cfa_present,
                "demosaic_score": demosaic_score,
                "reliability": reliability,
                "spatial_inconsistency": spatial_inconsistency,
            }

        except Exception as e:
            return self._error_result(str(e))

    def _compute_reliability(self, suspicion_scores: list) -> float:
        """
        Reliability based on agreement of the four *suspicion* sub-scores.

        All suspicion scores are in [0, 1], so their variance is meaningful.
        High variance = sub-scores disagree = low reliability.
        The raw metric values (periodicity_ratio, noise_ratio, etc.) live on
        different scales and must NOT be used here.
        """
        if len(suspicion_scores) < 2:
            return 1.0
        # Max possible variance for [0,1] values is 0.25 (all 0s and 1s mixed)
        variance = float(np.var(suspicion_scores))
        reliability = float(np.clip(1.0 - variance / 0.25, 0.0, 1.0))
        return reliability

    def _detect_periodicity(
        self, g: np.ndarray, b: np.ndarray, r: np.ndarray, spectral_img: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """
        Detect CFA periodicity using FFT half-Nyquist spectral peak analysis.

        Real camera images retain energy spikes at spatial frequencies
        (H/2, 0), (0, W/2) and (H/2, W/2) in each colour channel even
        after demosaicing and JPEG/PNG round-trips. These arise from the
        Bayer sub-sampling aliasing that demosaicing cannot fully remove.
        AI-generated images have no such periodic structure.

        Returns
        -------
        score : float [0, 1]
            Higher = stronger CFA spectral signature (real camera).
        periodicity_map : np.ndarray
            Local block-wise score map.
        """
        h, w = g.shape

        def _channel_fft_score(ch: np.ndarray) -> float:
            """Return half-Nyquist peak ratio for one channel."""
            F = np.fft.fft2(ch)
            mag = np.abs(F)                  # un-shifted; DC is at (0,0)

            # Use the channel's OWN shape for Nyquist indices.
            # Using outer h,w crashes when called on 64x64 blocks.
            ch_h, ch_w = ch.shape
            hy, hx = ch_h // 2, ch_w // 2
            if hy == 0 or hx == 0:
                return 1.0  # too small to measure

            # Energy at the four Bayer aliasing peaks
            peak = (
                mag[hy, 0]       +   # vertical fs/2
                mag[0, hx]       +   # horizontal fs/2
                mag[hy, hx]      +   # diagonal fs/2
                mag[hy, ch_w - hx]   # mirrored diagonal
            ) / 4.0

            # Normalise by mean spectral energy (excluding DC)
            # so we are measuring how much the peaks *stand out* relative
            # to the background spectrum, not relative to the giant DC spike.
            mag_no_dc = mag.copy()
            mag_no_dc[0, 0] = 0.0
            mean_bg = np.mean(mag_no_dc) + 1e-8

            # ratio > 1 means peaks are above average — Bayer signature
            # Real cameras: ratio ~ 2-8; AI: ratio ~ 0.8-1.2
            ratio = peak / mean_bg
            return float(ratio)

        score_g = _channel_fft_score(g)
        score_r = _channel_fft_score(r)
        score_b = _channel_fft_score(b)

        # Average across channels; green is most diagnostic
        raw = 0.5 * score_g + 0.25 * score_r + 0.25 * score_b

        # Map: ratio=1 (noise floor) -> 0, ratio=5 -> 1.0
        score = float(np.clip((raw - 1.0) / 4.0, 0.0, 1.0))

        if self.debug:
            print(f"[DEBUG]   fft_ratio g={score_g:.3f} r={score_r:.3f} b={score_b:.3f} avg={raw:.3f}")

        # Local block map
        bs = self.block_size
        n_rows = max(1, h // bs)
        n_cols = max(1, w // bs)
        local_map = np.zeros((n_rows, n_cols), dtype=np.float32)

        for i in range(n_rows):
            for j in range(n_cols):
                y0, y1 = i * bs, min(h, (i + 1) * bs)
                x0, x1 = j * bs, min(w, (j + 1) * bs)
                bg = g[y0:y1, x0:x1]
                if bg.size < 64:
                    continue
                local_raw = _channel_fft_score(bg)
                local_map[i, j] = float(np.clip((local_raw - 1.0) / 4.0, 0, 1))

        return score, local_map

    def _green_channel_quality(
        self, r: np.ndarray, g: np.ndarray, b: np.ndarray
    ) -> float:
        """
        Assess green channel cleanliness via median residual noise ratio.
        Real cameras: G RMS noise ≈ 0.65–0.85 × avg(R,B) RMS noise.
        """
        kernel = 5
        r_median = cv2.medianBlur(r.astype(np.uint8), kernel).astype(np.float32)
        g_median = cv2.medianBlur(g.astype(np.uint8), kernel).astype(np.float32)
        b_median = cv2.medianBlur(b.astype(np.uint8), kernel).astype(np.float32)

        r_noise = r - r_median
        g_noise = g - g_median
        b_noise = b - b_median

        r_rms = np.sqrt(np.mean(r_noise**2))
        g_rms = np.sqrt(np.mean(g_noise**2))
        b_rms = np.sqrt(np.mean(b_noise**2))

        avg_rb_rms = (r_rms + b_rms) / 2.0 + 1e-8
        noise_ratio = g_rms / avg_rb_rms

        # Ideal ratio ~0.75
        quality = float(np.clip(1.0 - abs(noise_ratio - 0.75) / 0.35, 0, 1))
        return quality

    def _inter_channel_correlation(
        self, r: np.ndarray, g: np.ndarray, b: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """
        Analyze inter‑channel correlations in mid‑tone regions.
        """
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        mask = (gray >= 32) & (gray <= 220)
        masked_count = np.sum(mask)

        if masked_count < 100:
            return 0.5, np.zeros((8, 8), dtype=np.float32)

        step = max(1, min(r.shape) // 512)
        # Apply mask FIRST so all three arrays have the same length, then subsample.
        # Doing mask[::step,::step] separately from r[::step,::step] produces arrays
        # of different lengths when image dims are not divisible by step.
        mask_sub = mask[::step, ::step].flatten()
        r_sub = r[::step, ::step].flatten()[mask_sub]
        g_sub = g[::step, ::step].flatten()[mask_sub]
        b_sub = b[::step, ::step].flatten()[mask_sub]

        if len(r_sub) < 50:
            return 0.5, np.zeros((8, 8), dtype=np.float32)

        def pearson_corr(x, y):
            mx, my = np.mean(x), np.mean(y)
            sx, sy = np.std(x), np.std(y)
            if sx < 1e-8 or sy < 1e-8:
                return 0.0
            return float(np.mean((x - mx) * (y - my)) / (sx * sy))

        rg_corr = pearson_corr(r_sub, g_sub)
        rb_corr = pearson_corr(r_sub, b_sub)
        gb_corr = pearson_corr(g_sub, b_sub)

        def channel_score(corr):
            """
            Returns suspicion score: 0 = real-camera-like, 1 = AI-like.

            Empirically observed on demosaiced images:
              Real cameras (mid-tone): abs(corr) ~ 0.40-0.60
              AI images (mid-tone):   abs(corr) ~ 0.60-0.80

            Higher correlation in mid-tones = more AI-suspicious.
            Very low (<0.3) and very high (>0.95) = neutral/inconclusive.
            """
            ac = abs(corr)
            if ac < 0.30:
                return 0.2   # too low — neutral
            elif ac < 0.58:
                return 0.0   # real camera range
            elif ac < 0.90:
                # Linearly increasing suspicion: 0.58→0 .. 0.90→1
                return float(np.clip((ac - 0.58) / 0.32, 0, 1))
            else:
                return 0.8   # very high — suspicious but capped

        score = float(
            np.mean(
                [channel_score(rg_corr), channel_score(rb_corr), channel_score(gb_corr)]
            )
        )

        h, w = r.shape
        bs = self.block_size
        n_rows = max(1, h // bs)
        n_cols = max(1, w // bs)
        corr_map = np.zeros((n_rows, n_cols), dtype=np.float32)

        for i in range(n_rows):
            for j in range(n_cols):
                y0, y1 = i * bs, min(h, (i + 1) * bs)
                x0, x1 = j * bs, min(w, (j + 1) * bs)
                r_block = r[y0:y1, x0:x1]
                g_block = g[y0:y1, x0:x1]
                b_block = b[y0:y1, x0:x1]
                gray_block = gray[y0:y1, x0:x1]

                block_mask = (gray_block >= 32) & (gray_block <= 220)
                if np.sum(block_mask) < 16:
                    continue

                r_flat = r_block[block_mask].flatten()
                g_flat = g_block[block_mask].flatten()
                b_flat = b_block[block_mask].flatten()

                rg = pearson_corr(r_flat, g_flat)
                rb = pearson_corr(r_flat, b_flat)
                gb = pearson_corr(g_flat, b_flat)

                local_corr = (abs(rg) + abs(rb) + abs(gb)) / 3.0
                corr_map[i, j] = local_corr

        return score, corr_map

    def _detect_demosaic_artifacts(
        self, r: np.ndarray, g: np.ndarray, b: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """
        Detect demosaicing artifacts using checkerboard phase metric.
        """
        h, w = g.shape

        # Vectorised 2×2 checkerboard (no Python loops — O(1) creation)
        ys = np.arange(h, dtype=np.int32)
        xs = np.arange(w, dtype=np.int32)
        checkerboard = (((ys[:, None] % 2) == (xs[None, :] % 2)) * 2.0 - 1.0).astype(np.float32)

        residual_r = np.abs(r - g)
        residual_b = np.abs(b - g)

        # Checkerboard-modulated residuals (signed)
        cb_r = residual_r * checkerboard
        cb_b = residual_b * checkerboard

        # Edge filters to localise zipper artefacts
        kernel_v = np.array([[0, 1, 0], [0, -1, 0], [0, 0, 0]], dtype=np.float32)
        kernel_h = np.array([[0, 0, 0], [1, -1, 0], [0, 0, 0]], dtype=np.float32)

        edge_r = np.abs(cv2.filter2D(residual_r, cv2.CV_32F, kernel_v)) + \
                 np.abs(cv2.filter2D(residual_r, cv2.CV_32F, kernel_h))
        edge_b = np.abs(cv2.filter2D(residual_b, cv2.CV_32F, kernel_v)) + \
                 np.abs(cv2.filter2D(residual_b, cv2.CV_32F, kernel_h))

        # BUG FIX: cb_r is signed (±); taking np.mean() cancels to ≈0.
        # We want the MAGNITUDE of checkerboard-correlated edge response,
        # so take np.abs() before averaging.
        response_r = np.abs(cb_r) * edge_r
        response_b = np.abs(cb_b) * edge_b

        total_response = response_r + response_b
        mean_resp = float(np.mean(total_response))

        # Data-driven normalisation: compare response to a flat (AI-like) baseline.
        # Flat baseline = mean of |r-g| and |b-g| multiplied by mean edge strength.
        flat_r = float(np.mean(residual_r)) * float(np.mean(edge_r) + 1e-8)
        flat_b = float(np.mean(residual_b)) * float(np.mean(edge_b) + 1e-8)
        baseline = (flat_r + flat_b) + 1e-8

        # Real demosaiced images: mean_resp >> baseline; AI: mean_resp ≈ baseline
        ratio = mean_resp / baseline
        # ratio ~ 2-6 for real cameras; ~ 0.8-1.2 for AI images
        score = float(np.clip((ratio - 1.0) / 5.0, 0.0, 1.0))

        if self.debug:
            print(f"[DEBUG]   demosaic mean_resp={mean_resp:.4f} baseline={baseline:.4f} ratio={ratio:.3f}")

        bs = self.block_size
        n_rows = max(1, h // bs)
        n_cols = max(1, w // bs)
        artifact_map = np.zeros((n_rows, n_cols), dtype=np.float32)

        for i in range(n_rows):
            for j in range(n_cols):
                y0, y1 = i * bs, min(h, (i + 1) * bs)
                x0, x1 = j * bs, min(w, (j + 1) * bs)
                local_resp = total_response[y0:y1, x0:x1]
                local_r = residual_r[y0:y1, x0:x1]
                local_b = residual_b[y0:y1, x0:x1]
                local_er = edge_r[y0:y1, x0:x1]
                local_eb = edge_b[y0:y1, x0:x1]
                if local_resp.size == 0:
                    continue
                local_mean = float(np.mean(local_resp))
                local_base = (float(np.mean(local_r)) * float(np.mean(local_er) + 1e-8) +
                              float(np.mean(local_b)) * float(np.mean(local_eb) + 1e-8)) + 1e-8
                local_ratio = local_mean / local_base
                artifact_map[i, j] = float(np.clip((local_ratio - 1.0) / 5.0, 0, 1))

        return score, artifact_map

    def _generate_heatmap(
        self,
        periodicity_map: np.ndarray,
        correlation_map: np.ndarray,
        demosaic_map: np.ndarray,
        orig_shape: Tuple[int, int],
    ) -> np.ndarray:
        """
        Combine analysis maps into a single heatmap.
        Higher values = more suspicious (less like real camera).
        """
        h, w = orig_shape

        inv_periodicity = 1.0 - periodicity_map
        inv_correlation = 1.0 - correlation_map
        inv_demosaic = 1.0 - demosaic_map

        combined = 0.40 * inv_periodicity + 0.35 * inv_correlation + 0.25 * inv_demosaic
        return finalize_heatmap(
            combined,
            target_shape=(h, w),
            blur_ratio=0.012,
            lower_pct=4.0,
            upper_pct=99.0,
            gamma=0.9,
        )

    def _build_details(
        self,
        confidence: float,
        periodicity_score: float,
        green_quality: float,
        correlation_score: float,
        demosaic_score: float,
        cfa_present: bool,
        reliability: float,
        spatial_inconsistency: float = 0.0,
    ) -> str:
        """Build human‑readable details string."""
        cfa_strong = periodicity_score >= self._PERIODICITY_STRONG
        lines = [
            f"CFA Analysis Score: {confidence * 100:.1f}%",
            f"  Periodicity      : {periodicity_score:.4f}",
            f"  Green Quality    : {green_quality:.4f}",
            f"  Channel Correlation: {correlation_score:.4f}",
            f"  Demosaic Artifacts: {demosaic_score:.4f}",
            f"  CFA Pattern Detected: {'Yes' if cfa_present else 'No'}",
            f"  Spatial Inconsistency: {spatial_inconsistency:.4f}",
            f"  Reliability      : {reliability:.2f}",
        ]

        if reliability < 0.4:
            lines.append("  ⚠️ Low reliability — signals disagree")

        # Verdicts: CFA presence + inconsistency together determine outcome
        INCONSISTENCY_THRESHOLD = 0.35
        if cfa_strong and spatial_inconsistency >= INCONSISTENCY_THRESHOLD:
            verdict = "🚨 CFA pattern spatially inconsistent — AI-modified regions detected (deepfake/inpainting likely)."
        elif cfa_present and confidence <= 0.25:
            verdict = "✅ CFA (Bayer) pattern detected uniformly — consistent with real camera capture."
        elif cfa_present and confidence <= 0.55:
            verdict = "⚡ CFA pattern present but spatially variable — possible AI modification or heavy compression."
        elif not cfa_present and confidence >= 0.50:
            verdict = "🚨 No CFA pattern detected — strong indicator of AI generation (diffusion/GAN)."
        elif not cfa_present:
            verdict = "⚠️ No CFA pattern — suspicious, may be AI-generated. Corroboration advised."
        else:
            verdict = "⚠️ Inconclusive CFA signature — requires corroboration from other modules."

        lines.append("")
        lines.append(verdict)
        return "\n".join(lines)

    def _error_result(self, msg: str) -> Dict[str, Any]:
        """Return an error result dict."""
        return {
            "confidence": 0.0,
            "heatmap": None,
            "details": f"CFA analysis failed: {msg}",
            "periodicity_score": 0.0,
            "green_quality": 0.0,
            "cfa_present": False,
            "demosaic_score": 0.0,
            "reliability": 0.0,
        }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python cfa.py <image_path> [original_path]")
        sys.exit(0)

    original_path = sys.argv[2] if len(sys.argv) > 2 else None

    # Enable debug for command line usage to see raw scores
    analyzer = CFAAnalyzer(debug=True)
    res = analyzer.analyze(sys.argv[1], original_path=original_path)

    print(f"\nConfidence      : {res['confidence']:.4f}")
    print(f"Periodicity     : {res['periodicity_score']:.4f}")
    print(f"Green Quality   : {res['green_quality']:.4f}")
    print(f"CFA Present     : {res['cfa_present']}")
    print(f"Reliability     : {res['reliability']:.4f}")
    print(f"\n{res['details']}")

    if res["heatmap"] is not None:
        cv2.imwrite("cfa_heatmap.jpg", (res["heatmap"] * 255).astype(np.uint8))
        print("\nCFA heatmap saved → cfa_heatmap.jpg")