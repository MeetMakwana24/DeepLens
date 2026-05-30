"""
model_fingerprint.py — Specific AI Model Identification
=========================================================

Given that an image has already been classified as AI-generated (diffusion or
GAN), this module attempts to identify **which specific model family** produced
it.  The result is probabilistic — never definitive — and is always displayed
with an explicit confidence score.

Identification is driven by five complementary signal families:

    1. Metadata keywords      — highest confidence when present
    2. Image dimensions       — characteristic default output sizes per model
    3. VAE grid patterns      — stride-8 (SD/SDXL) vs stride-16 (Flux/SD3)
       already detected by the noise module's _detect_vae_grid_artifacts()
    4. Spectral characteristics — HF ratio, falloff slope, diffusion flatness
    5. Noise texture          — channel correlation, patch uniformity

Design principles
-----------------
* Only runs when provenance label is 'diffusion' or 'gan'.
* Uses soft-vote normalisation — all signals contribute partial weights.
* Low-confidence results (winner < UNCERTAINTY_THRESHOLD) are labelled
  "Uncertain" rather than suppressed.
* Model families are coarse-grained; sub-version discrimination is not
  attempted (too fragile and degrades with re-compression).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Uncertainty threshold
# ---------------------------------------------------------------------------

UNCERTAINTY_THRESHOLD = 0.40   # winner < this → label as "Uncertain"

# ---------------------------------------------------------------------------
# Model-family database
# ---------------------------------------------------------------------------

# Each entry: family_id → metadata_keywords, display_name, icon, description,
#             default_resolutions (set of (w,h) tuples, tolerance ±5%),
#             vae_stride ('8','16','none'), spectral hints, gan flag
MODEL_FAMILIES: Dict[str, Dict[str, Any]] = {
    "stable_diffusion": {
        "display": "Stable Diffusion",
        "icon": "🖼️",
        "color": "#ff7043",
        "description": (
            "Latent diffusion model using a stride-8 VAE decoder. "
            "Commonly run locally via Automatic1111 or ComfyUI."
        ),
        "metadata_keywords": [
            "stable diffusion", "automatic1111", "comfyui", "invokeai",
            "sd1", "sd2", "sd 1", "sd 2", "sd-1", "sd-2",
            "dreambooth", "lora", "textual inversion", "checkpoint",
        ],
        "default_resolutions": {
            (512, 512), (768, 768), (512, 768), (768, 512),
            (640, 640), (768, 1024), (1024, 768),
        },
        "vae_stride": "8",
        # Spectral hints (approximate signal ranges from empirical data)
        "spectral": {
            "hf_ratio_range": (0.15, 0.30),    # Over-smoothed
            "falloff_alpha_range": (-2.2, -1.2),
            "diffusion_flatness_min": 0.20,
        },
        "gan": False,
    },

    "sdxl": {
        "display": "SDXL / SD3",
        "icon": "🖼️",
        "color": "#ef5350",
        "description": (
            "Stable Diffusion XL or SD3 — higher-resolution latent diffusion. "
            "Uses stride-8 (SDXL) or stride-16 (SD3) VAE decoder."
        ),
        "metadata_keywords": [
            "sdxl", "stable diffusion xl", "sd xl", "sd3", "sd 3",
            "stable diffusion 3", "stabilityai", "stability ai",
        ],
        "default_resolutions": {
            (1024, 1024), (1024, 768), (768, 1024),
            (896, 1152), (1152, 896), (1024, 576), (576, 1024),
            (1280, 720), (720, 1280),
        },
        "vae_stride": "8_or_16",
        "spectral": {
            "hf_ratio_range": (0.12, 0.28),
            "falloff_alpha_range": (-2.4, -1.0),
            "diffusion_flatness_min": 0.22,
        },
        "gan": False,
    },

    "midjourney": {
        "display": "Midjourney",
        "icon": "🌌",
        "color": "#7c4dff",
        "description": (
            "Midjourney cloud-based image generator. Produces hyper-polished, "
            "painterly outputs. Proprietary architecture."
        ),
        "metadata_keywords": [
            "midjourney", "mj", "niji", "discord", "mid journey",
        ],
        "default_resolutions": {
            (1024, 1024), (1456, 816), (816, 1456),
            (1024, 1792), (1792, 1024), (1376, 768), (768, 1376),
            (1024, 576), (576, 1024), (1344, 768), (768, 1344),
        },
        "vae_stride": "none",
        "spectral": {
            # Midjourney outputs are extremely smooth
            "hf_ratio_range": (0.08, 0.22),
            "falloff_alpha_range": (-2.8, -1.2),
            "diffusion_flatness_min": 0.30,
        },
        "gan": False,
    },

    "dalle": {
        "display": "DALL-E / ChatGPT Image",
        "icon": "🤖",
        "color": "#00897b",
        "description": (
            "OpenAI DALL-E 2/3 or ChatGPT image generation. "
            "Often embeds C2PA Content Credentials."
        ),
        "metadata_keywords": [
            "dall-e", "dalle", "dall·e", "openai", "chatgpt",
            "gpt-image", "gpt image", "sora",
        ],
        "default_resolutions": {
            (1024, 1024), (1024, 1792), (1792, 1024),
            (256, 256), (512, 512),          # DALL-E 2
            (1024, 1024), (1024, 768), (768, 1024),   # DALL-E 3
        },
        "vae_stride": "none",
        "spectral": {
            "hf_ratio_range": (0.10, 0.25),
            "falloff_alpha_range": (-2.5, -1.3),
            "diffusion_flatness_min": 0.22,
        },
        "gan": False,
    },

    "gemini_imagen": {
        "display": "Google Gemini / Imagen",
        "icon": "✨",
        "color": "#1e88e5",
        "description": (
            "Google's Gemini image generation or Imagen model. "
            "May embed SynthID watermarks (invisible to humans)."
        ),
        "metadata_keywords": [
            "gemini", "google", "imagen", "google deepmind",
            "bard", "vertex ai",
        ],
        "default_resolutions": {
            (1024, 1024), (1024, 768), (768, 1024),
            (512, 512), (1280, 720), (720, 1280),
        },
        "vae_stride": "none",
        "spectral": {
            "hf_ratio_range": (0.12, 0.28),
            "falloff_alpha_range": (-2.3, -1.2),
            "diffusion_flatness_min": 0.20,
        },
        "gan": False,
    },

    "adobe_firefly": {
        "display": "Adobe Firefly",
        "icon": "🔥",
        "color": "#f57c00",
        "description": (
            "Adobe Firefly generative AI. Strong C2PA provenance metadata "
            "when downloaded from Adobe platforms."
        ),
        "metadata_keywords": [
            "firefly", "adobe firefly", "adobe", "adobe photoshop",
            "photoshop generative", "adobe express",
        ],
        "default_resolutions": {
            (1024, 1024), (2048, 2048), (1024, 768), (768, 1024),
            (1376, 768), (768, 1376),
        },
        "vae_stride": "none",
        "spectral": {
            "hf_ratio_range": (0.13, 0.28),
            "falloff_alpha_range": (-2.3, -1.2),
            "diffusion_flatness_min": 0.18,
        },
        "gan": False,
    },

    "flux": {
        "display": "Flux (Black Forest Labs)",
        "icon": "⚡",
        "color": "#6200ea",
        "description": (
            "Flux by Black Forest Labs — next-generation diffusion model. "
            "Uses a stride-16 VAE decoder (similar to SD3)."
        ),
        "metadata_keywords": [
            "flux", "black forest labs", "flux.1", "flux-dev", "flux-schnell",
        ],
        "default_resolutions": {
            (1024, 1024), (1024, 768), (768, 1024),
            (1360, 768), (768, 1360), (1280, 720), (720, 1280),
        },
        "vae_stride": "16",
        "spectral": {
            # Flux is very flat spectrally
            "hf_ratio_range": (0.08, 0.22),
            "falloff_alpha_range": (-2.6, -1.0),
            "diffusion_flatness_min": 0.28,
        },
        "gan": False,
    },

    "leonardo_ai": {
        "display": "Leonardo AI",
        "icon": "🎭",
        "color": "#c2185b",
        "description": (
            "Leonardo AI — cloud-based Stable Diffusion fine-tunes. "
            "Uses SD-compatible VAE (stride-8)."
        ),
        "metadata_keywords": [
            "leonardo", "leonardo.ai", "leonardoai",
        ],
        "default_resolutions": {
            (512, 512), (768, 768), (1024, 1024),
            (768, 512), (512, 768), (1024, 768), (768, 1024),
        },
        "vae_stride": "8",
        "spectral": {
            "hf_ratio_range": (0.15, 0.30),
            "falloff_alpha_range": (-2.2, -1.2),
            "diffusion_flatness_min": 0.20,
        },
        "gan": False,
    },

    "runwayml": {
        "display": "RunwayML / Gen",
        "icon": "🎬",
        "color": "#00acc1",
        "description": (
            "RunwayML Gen-2/Gen-3 image/video frame generation."
        ),
        "metadata_keywords": [
            "runway", "runwayml", "gen-2", "gen-3", "gen2", "gen3",
        ],
        "default_resolutions": {
            (1408, 768), (768, 1408), (1024, 576), (576, 1024),
            (1024, 1024),
        },
        "vae_stride": "none",
        "spectral": {
            "hf_ratio_range": (0.10, 0.25),
            "falloff_alpha_range": (-2.4, -1.2),
            "diffusion_flatness_min": 0.22,
        },
        "gan": False,
    },

    "stylegan": {
        "display": "StyleGAN / BigGAN",
        "icon": "🤖",
        "color": "#ff9f43",
        "description": (
            "GAN-based generator (StyleGAN, StyleGAN2/3, BigGAN, PGGAN). "
            "Identified by periodic spectral grid peaks from transposed convolutions."
        ),
        "metadata_keywords": [
            "stylegan", "biggan", "pggan", "generative adversarial",
            "gan", "stylegan2", "stylegan3",
        ],
        "default_resolutions": {
            (256, 256), (512, 512), (1024, 1024),
            (128, 128), (64, 64),
        },
        "vae_stride": "none",
        "spectral": {
            # GANs have periodic grid peaks — indicated by strong grid_score
            "hf_ratio_range": (0.20, 0.45),
            "falloff_alpha_range": (-2.0, -0.8),
            "diffusion_flatness_min": 0.00,  # GANs don't have flatness
        },
        "gan": True,
    },
}

# Ordered list of families (used for iteration)
FAMILY_IDS: List[str] = list(MODEL_FAMILIES.keys())

# ---------------------------------------------------------------------------
# Tolerance for resolution matching
# ---------------------------------------------------------------------------
_RESOLUTION_TOLERANCE = 0.08   # ±8% of each dimension


def _resolution_matches(w: int, h: int, candidates: set) -> bool:
    """Return True if (w, h) is within tolerance of any candidate resolution."""
    for cw, ch in candidates:
        if abs(w - cw) / max(cw, 1) <= _RESOLUTION_TOLERANCE and \
           abs(h - ch) / max(ch, 1) <= _RESOLUTION_TOLERANCE:
            return True
    return False


# ---------------------------------------------------------------------------
# ModelFingerprinter
# ---------------------------------------------------------------------------

class ModelFingerprinter:
    """
    Estimate which AI model family produced an image.

    Usage
    -----
    >>> fp = ModelFingerprinter()
    >>> result = fp.identify(feature_results, provenance_label="diffusion")
    >>> print(result["model_display"], result["model_confidence"])
    """

    def identify(
        self,
        feature_results: Dict[str, Any],
        provenance_label: str,
    ) -> Dict[str, Any]:
        """
        Identify the specific AI model family.

        Parameters
        ----------
        feature_results : dict
            Pipeline module results (metadata, frequency, noise, etc.)
        provenance_label : str
            One of 'diffusion', 'gan', 'edited', 'real_camera', 'unknown'.
            If not 'diffusion' or 'gan', returns a null result.

        Returns
        -------
        dict with keys:
            model_family      : str   — machine-readable family ID or 'unknown'
            model_display     : str   — human-readable name
            model_icon        : str   — emoji
            model_color       : str   — hex colour
            model_confidence  : float — [0, 1]
            model_description : str
            model_uncertain   : bool  — True if confidence < UNCERTAINTY_THRESHOLD
            matching_signals  : list  — evidence bullet points
            candidates        : list  — top candidates [{family, score}]
        """
        if provenance_label not in ("diffusion", "gan"):
            return self._null_result()

        votes: Dict[str, float] = {fid: 0.0 for fid in FAMILY_IDS}
        matching_signals: List[str] = []

        # ── Pull signals from feature_results ─────────────────────────────
        meta = feature_results.get("metadata") or {}
        freq = feature_results.get("frequency") or {}
        noise = feature_results.get("noise") or {}
        patch = feature_results.get("patch_analysis") or {}

        # ── Scalars ───────────────────────────────────────────────────────
        hf_ratio        = float(freq.get("hf_ratio", 0.30))
        falloff_alpha   = float(freq.get("falloff_alpha", -2.4))
        diff_flatness   = float(freq.get("diffusion_flatness", 0.0))
        diff_composite  = float(freq.get("diffusion_composite", 0.0))
        fft_mode        = str(freq.get("detection_mode", "natural"))

        # VAE grid scores from noise module
        noise_details   = noise.get("details", "") or ""
        vae_details: Dict[str, Any] = {}
        if isinstance(noise.get("vae_grid_details"), dict):
            vae_details = noise["vae_grid_details"]
        vae_8px         = float(vae_details.get("grid_peak_8px",  0.0))
        vae_16px        = float(vae_details.get("grid_peak_16px", 0.0))
        vae_grid_score  = float(vae_details.get("vae_grid_score", 0.0))

        # Metadata strings
        meta_software: str = str(meta.get("software", "")).lower()
        meta_fps: List[str] = [str(f).lower() for f in meta.get("ai_fingerprints", [])]
        xmp_data: Dict[str, Any] = meta.get("xmp_data") or {}
        xmp_raw: str = str(xmp_data.get("raw", "")).lower()
        fp_corpus: str = meta_software + " " + " ".join(meta_fps) + " " + xmp_raw

        # Image dimensions from metadata (width/height fields)
        img_w: int = int(meta.get("width", 0))
        img_h: int = int(meta.get("height", 0))

        # Patch uniformity
        patch_uniform = float(patch.get("uniform_ratio", 0.5))

        # ── SIGNAL 1: Metadata keyword matching (weight 0.60) ──────────────
        for fid, fam in MODEL_FAMILIES.items():
            for kw in fam["metadata_keywords"]:
                if kw in fp_corpus:
                    w = 0.60
                    votes[fid] += w
                    matching_signals.append(
                        f"Metadata keyword match: '{kw}' → {fam['display']}"
                    )
                    break   # one match per family is enough

        # ── SIGNAL 2: GAN mode — boost GAN families ─────────────────────
        if fft_mode == "gan" or provenance_label == "gan":
            votes["stylegan"] += 0.40
            matching_signals.append(
                "FFT periodic grid peaks detected — consistent with GAN generation"
            )

        # ── SIGNAL 3: Image dimensions (weight 0.25) ──────────────────────
        if img_w > 0 and img_h > 0:
            matched_families = []
            for fid, fam in MODEL_FAMILIES.items():
                if fam.get("gan") and fft_mode != "gan":
                    continue   # Skip GAN families unless we're in GAN mode
                if _resolution_matches(img_w, img_h, fam["default_resolutions"]):
                    votes[fid] += 0.25
                    matched_families.append(fam["display"])
            if matched_families:
                matching_signals.append(
                    f"Image size {img_w}×{img_h} matches {', '.join(matched_families[:2])}"
                    + (" default outputs" if matched_families else "")
                )

        # ── SIGNAL 4: VAE grid stride (weight 0.30) ───────────────────────
        if vae_8px > 0.35:
            # Stride-8 → SD family, SDXL, Leonardo
            for fid in ("stable_diffusion", "sdxl", "leonardo_ai"):
                votes[fid] += 0.30 * vae_8px
            matching_signals.append(
                f"VAE stride-8 grid artifact detected (score={vae_8px:.2f}) "
                "— consistent with Stable Diffusion / SDXL"
            )

        if vae_16px > 0.35:
            # Stride-16 → Flux, SD3 (within sdxl family)
            votes["flux"]  += 0.30 * vae_16px
            votes["sdxl"]  += 0.15 * vae_16px
            matching_signals.append(
                f"VAE stride-16 grid artifact detected (score={vae_16px:.2f}) "
                "— consistent with Flux / SD3"
            )

        # ── SIGNAL 5: Spectral profile (weight 0.20) ──────────────────────
        for fid, fam in MODEL_FAMILIES.items():
            spec = fam.get("spectral", {})
            if not spec:
                continue

            hf_lo, hf_hi     = spec.get("hf_ratio_range", (0.0, 1.0))
            al_lo, al_hi     = spec.get("falloff_alpha_range", (-5.0, 0.0))
            flat_min         = spec.get("diffusion_flatness_min", 0.0)

            spectral_match = 0.0
            # HF ratio in expected range
            if hf_lo <= hf_ratio <= hf_hi:
                spectral_match += 0.40
            # Falloff slope in expected range
            if al_lo <= falloff_alpha <= al_hi:
                spectral_match += 0.40
            # Diffusion flatness above floor
            if diff_flatness >= flat_min:
                spectral_match += 0.20

            if spectral_match > 0.50:
                votes[fid] += 0.20 * spectral_match

        if diff_flatness > 0.25:
            matching_signals.append(
                f"Spectral flatness high ({diff_flatness:.2f}) — "
                "consistent with smooth diffusion generation"
            )

        # ── SIGNAL 6: Patch hyper-uniformity → Midjourney / DALL-E ───────
        if patch_uniform > 0.75 and fft_mode != "gan":
            votes["midjourney"] += 0.12
            votes["dalle"]      += 0.08
            matching_signals.append(
                f"Hyper-uniform patch statistics ({patch_uniform * 100:.0f}%) "
                "— common in premium cloud diffusion models"
            )

        # ── Normalize votes ───────────────────────────────────────────────
        total = sum(votes.values())
        if total < 1e-6:
            return self._null_result()

        norm_votes = {k: v / total for k, v in votes.items()}

        # ── Select winner ─────────────────────────────────────────────────
        ranked = sorted(norm_votes.items(), key=lambda x: -x[1])
        winner_id, winner_score = ranked[0]
        uncertain = winner_score < UNCERTAINTY_THRESHOLD

        # Build candidates list (top 3)
        candidates = [
            {"family": fid, "display": MODEL_FAMILIES[fid]["display"], "score": float(sc)}
            for fid, sc in ranked[:3]
            if sc > 0.02
        ]

        fam_meta = MODEL_FAMILIES[winner_id]
        display  = fam_meta["display"]
        if uncertain:
            display = f"{display} (Uncertain)"

        if not matching_signals:
            matching_signals.append("No strong model-specific signals detected.")

        return {
            "model_family":      winner_id,
            "model_display":     display,
            "model_icon":        fam_meta["icon"],
            "model_color":       fam_meta["color"],
            "model_confidence":  float(winner_score),
            "model_description": fam_meta["description"],
            "model_uncertain":   uncertain,
            "matching_signals":  matching_signals,
            "candidates":        candidates,
        }

    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _null_result() -> Dict[str, Any]:
        """Return when model identification is not applicable."""
        return {
            "model_family":      "n/a",
            "model_display":     "N/A",
            "model_icon":        "",
            "model_color":       "#8e9aaf",
            "model_confidence":  0.0,
            "model_description": "Model identification only applies to AI-generated images.",
            "model_uncertain":   True,
            "matching_signals":  [],
            "candidates":        [],
        }
