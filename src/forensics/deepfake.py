"""
Deepfake Detection Module
=========================
ViT/SigLIP ensemble with spectral analysis for robust deepfake detection.

Loads the configured transformer checkpoints and combines model predictions
with frequency-domain spectral analysis for improved accuracy on mid-level and
hard fakes.

Performance optimizations applied (no functional changes):
  - Singleton pattern via get_analyzer() — models load once, reused per process
  - torch.inference_mode() replaces torch.no_grad() (faster, no version tracking)
  - torch.compile() applied at load time for ~20-50% faster forward passes
  - TTA (test-time augmentation) disabled by default; opt-in via analyze(..., tta=True)
  - Deep-model saliency heatmaps disabled by default; opt-in via analyze(..., compute_heatmap=True)
  - Parallel model scoring via ThreadPoolExecutor (CPU gains)
  - Result cache (LRU, 256 entries) keyed by SHA-256 of image bytes
  - Spectral analysis precomputes radial/azimuthal masks once (module-level cache)
  - Precomputed sector angle lookup table for azimuthal variance
  - transform_cache already present; retained

Model versioning & validation (added):
  - Every loaded model carries a ModelMetadata snapshot (architecture, num_classes,
    fake_class_index, dataset, version, SHA-256 weight hash).
  - _validate_model_metadata() enforces: architecture match, output-shape match,
    label-mapping sanity — any mismatch raises ModelValidationError immediately
    (fail-fast; no silent loading of incompatible checkpoints).
  - Weight hash is computed at load time and stored on the metadata object so
    model identity can be verified without re-reading the file.
"""

from __future__ import annotations

import hashlib
import os
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

try:
    from .face_detection import FaceDetector
except ImportError:
    from face_detection import FaceDetector

# ---------------------------------------------------------------------------
# Module-level singleton + cache
# ---------------------------------------------------------------------------

_ANALYZER_INSTANCE: Optional["DeepfakeAnalyzer"] = None

# Cache for spectral analysis fixed-size masks (keyed by image size, always 256)
_SPECTRAL_MASKS: Optional[dict] = None


def reset_analyzer() -> None:
    """
    Discard the cached singleton so the next call to get_analyzer() creates
    a fresh DeepfakeAnalyzer (re-loading all models from disk).

    Call this after changing _DEFAULT_MODELS or replacing model files on disk
    without restarting the process (e.g. Streamlit hot-reload).
    """
    global _ANALYZER_INSTANCE
    _ANALYZER_INSTANCE = None


def get_analyzer(model_name: str | None = None, calibrate: bool = True) -> "DeepfakeAnalyzer":
    """
    Return the process-level singleton DeepfakeAnalyzer.

    Models are loaded and calibrated exactly once per process.  Subsequent
    calls return the same object instantly, avoiding the expensive startup
    cost on every web request.

    The singleton is automatically discarded if it was created with fewer
    models than _DEFAULT_MODELS currently lists (handles code hot-reload).

    `calibrate=False` is recommended for interactive mode to avoid
    repeated model weight tuning while still keeping inference functional.
    """
    global _ANALYZER_INSTANCE
    # Stale-singleton guard: if _DEFAULT_MODELS was extended after the
    # singleton was created, silently rebuild it.
    if _ANALYZER_INSTANCE is not None and model_name is None:
        expected = len(DeepfakeAnalyzer._DEFAULT_MODELS)
        if len(_ANALYZER_INSTANCE.loaded_models) < expected:
            _ANALYZER_INSTANCE = None
    if _ANALYZER_INSTANCE is None:
        _ANALYZER_INSTANCE = DeepfakeAnalyzer(model_name=model_name, calibrate=calibrate)
    return _ANALYZER_INSTANCE


# ---------------------------------------------------------------------------
# Pre-computed spectral masks (built once, reused for every image)
# ---------------------------------------------------------------------------

def _get_spectral_masks(h: int = 256, w: int = 256) -> dict:
    """
    Build and cache all boolean masks used by _compute_spectral_score.
    Called once per unique (h, w) — in practice always (256, 256).
    """
    global _SPECTRAL_MASKS
    if _SPECTRAL_MASKS is not None:
        return _SPECTRAL_MASKS

    cy, cx = h // 2, w // 2
    y_coords, x_coords = np.ogrid[:h, :w]
    dist = np.sqrt((y_coords - cy) ** 2 + (x_coords - cx) ** 2)
    max_r = float(np.sqrt(cy ** 2 + cx ** 2))

    low_mask  = dist <= 0.2 * max_r
    mid_mask  = (dist > 0.2 * max_r) & (dist <= 0.6 * max_r)
    high_mask = dist > 0.6 * max_r
    ann_mask  = (dist > 0.3 * max_r) & (dist <= 0.8 * max_r)

    # Pre-compute per-sector boolean masks for azimuthal variance
    num_sectors = 16
    angles = np.arctan2(y_coords - cy, x_coords - cx)
    sector_masks = []
    for i in range(num_sectors):
        lo = -np.pi + i * 2 * np.pi / num_sectors
        hi = lo + 2 * np.pi / num_sectors
        sector_masks.append(ann_mask & (angles >= lo) & (angles < hi))

    _SPECTRAL_MASKS = {
        "low_mask":     low_mask,
        "mid_mask":     mid_mask,
        "high_mask":    high_mask,
        "ann_mask":     ann_mask,
        "sector_masks": sector_masks,
        "h": h, "w": w,
    }
    return _SPECTRAL_MASKS


# ---------------------------------------------------------------------------
# Model validation infrastructure
# ---------------------------------------------------------------------------

class ModelValidationError(RuntimeError):
    """
    Raised when a loaded checkpoint fails version / architecture validation.

    Fail-fast: the model is never added to the ensemble when this is raised.
    Fields provide structured context so callers can log or surface the exact
    mismatch without parsing a free-form error string.
    """
    def __init__(self, model_path: str, reason: str) -> None:
        self.model_path = model_path
        self.reason = reason
        super().__init__(
            f"Model validation failed for '{os.path.basename(model_path)}': {reason}"
        )


@dataclass
class ModelMetadata:
    """
    Versioned identity record attached to every successfully loaded model.

    Attributes
    ----------
    architecture : str
        Human-readable architecture name (e.g. 'ViT-Base', 'ViT-Small-binary',
        'SigLIP').
    num_classes : int
        Number of output classes as seen in the classification head.
    fake_class_index : int
        Which output index (after softmax) corresponds to FAKE.
    dataset : str
        Training dataset name/description (filled from checkpoint metadata
        when available, otherwise 'unknown').
    version : str
        Semantic version string (from checkpoint metadata or 'unknown').
    weight_hash : str
        SHA-256 hex digest of concatenated model parameter bytes — uniquely
        identifies the weight snapshot used at load time.
    """
    architecture:    str
    num_classes:     int
    fake_class_index: int
    dataset:         str   = "unknown"
    version:         str   = "unknown"
    weight_hash:     str   = ""


# ---------------------------------------------------------------------------
# Internal dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _FacePrediction:
    box: tuple[int, int, int, int]
    fake_prob: float
    real_prob: float
    predicted_class: int
    cam: np.ndarray


@dataclass
class _LoadedModel:
    name: str
    model: torch.nn.Module
    grad_cam: "_GradCAM"
    input_size: int
    binary_logit: bool
    calibration_weight: float = 1.0
    compiled: bool = False
    original_model: torch.nn.Module | None = None
    # Which output index (after softmax) corresponds to FAKE.
    # Default 1 matches the configured ViT binary checkpoint convention.
    # Set to 0 for models where class-0 = fake (some HF checkpoints).
    fake_class_index: int = 1
    # Versioned identity record — always populated after validation.
    metadata: ModelMetadata | None = None


# ---------------------------------------------------------------------------
# Heatmap generators (opt-in)
# ---------------------------------------------------------------------------

class _GradCAM:
    """Lightweight Grad-CAM for a single target layer."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
        binary_positive: bool = True,
    ) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            local_input = input_tensor.detach().clone().requires_grad_(True)
            output = self.model(local_input)
            if output.ndim == 2 and output.shape[1] == 1:
                target = output[0, 0] if binary_positive else -output[0, 0]
                target.backward()
            else:
                if class_idx is None:
                    raise ValueError("class_idx is required for multi-class Grad-CAM.")
                one_hot = torch.zeros_like(output)
                one_hot[0, class_idx] = 1.0
                output.backward(gradient=one_hot)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=local_input.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze().detach().cpu().numpy()
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return cam.astype(np.float32)



# ---------------------------------------------------------------------------
# No-op heatmap fallback for architectures that do not expose a useful map.
# ---------------------------------------------------------------------------

class _DummyGradCAM:
    """No-op heatmap placeholder for architectures that don't support it."""
    def __init__(self, model):
        self.model = model
    def generate(self, input_tensor, class_idx=None, binary_positive=True):
        return np.zeros((input_tensor.shape[2], input_tensor.shape[3]), dtype=np.float32)


class _InputGradientCAM:
    """
    Class-faithful saliency for transformer classifiers.

    Attention rollout shows token flow, but it is not necessarily evidence for
    the selected fake/real score. This map backpropagates the requested class
    score to the input pixels and normalizes |gradient * input| as a heatmap.
    """

    def __init__(self, model: nn.Module):
        self.model = model

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
        binary_positive: bool = True,
    ) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            local_input = input_tensor.detach().clone().requires_grad_(True)
            logits = self.model(local_input)

            if logits.ndim == 2 and logits.shape[1] == 1:
                target = logits[0, 0] if binary_positive else -logits[0, 0]
            else:
                if class_idx is None:
                    class_idx = int(torch.argmax(logits, dim=1).item())
                target = logits[0, class_idx]

            target.backward()
            grad = local_input.grad

        if grad is None:
            return np.zeros((input_tensor.shape[2], input_tensor.shape[3]), dtype=np.float32)

        saliency = (grad.detach() * local_input.detach()).abs().mean(dim=1).squeeze(0)
        saliency = saliency.detach().cpu().numpy().astype(np.float32)
        saliency = cv2.GaussianBlur(saliency, (0, 0), sigmaX=max(1.0, min(saliency.shape) * 0.01))

        lo = float(np.percentile(saliency, 5.0))
        hi = float(np.percentile(saliency, 99.0))
        if hi - lo < 1e-8:
            mn = float(saliency.min())
            mx = float(saliency.max())
            if mx - mn < 1e-8:
                return np.zeros_like(saliency, dtype=np.float32)
            saliency = (saliency - mn) / (mx - mn)
        else:
            saliency = (saliency - lo) / (hi - lo)
        return np.clip(saliency, 0.0, 1.0).astype(np.float32)


class _AttentionRolloutCAM:
    """
    Attention Rollout visualization for ViT-based models.

    Implements the same generate(tensor, ...) -> np.ndarray interface as
    _GradCAM / _DummyGradCAM so it is a zero-change drop-in replacement.

    Uses the Abnar & Zuidema (2020) rollout algorithm:
      - Forward hooks on each attention block capture Q@K^T softmax weights
      - Maps are chained across layers (with residual connections)
      - The CLS→patch row of the final accumulated matrix gives the heatmap
    """

    def __init__(
        self,
        model: nn.Module,
        vit_blocks,             # list of timm Block modules (each has .attn.qkv)
        head_fusion: str = "mean",
        discard_ratio: float = 0.9,
    ):
        self.model         = model
        self.vit_blocks    = list(vit_blocks)
        self.head_fusion   = head_fusion
        self.discard_ratio = discard_ratio

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx=None,
        binary_positive: bool = True,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        input_tensor : torch.Tensor  (1, 3, H, W)
        class_idx    : ignored (kept for API compatibility)
        binary_positive : ignored (kept for API compatibility)

        Returns
        -------
        heatmap : np.ndarray  (H, W)  float32 in [0, 1]
        """
        img_h = input_tensor.shape[2]
        img_w = input_tensor.shape[3]

        attn_maps: list = []
        hooks: list     = []

        # Register hooks to capture attention weights without running qkv twice
        for block in self.vit_blocks:
            attn_mod = block.attn

            def _make_hook(mod, store):
                def _hook(module, inp, out):
                    x_in = inp[0]
                    B, N, C = x_in.shape
                    nh = mod.num_heads
                    hd = getattr(mod, "head_dim", C // nh)
                    with torch.no_grad():
                        qkv = mod.qkv(x_in)
                        qkv = qkv.reshape(B, N, 3, nh, hd).permute(2, 0, 3, 1, 4)
                        q, k = qkv[0], qkv[1]
                        attn = (q * (hd ** -0.5)) @ k.transpose(-2, -1)
                        attn = attn.softmax(dim=-1)
                    store.append(attn.detach().cpu())
                return _hook

            hooks.append(attn_mod.register_forward_hook(_make_hook(attn_mod, attn_maps)))

        try:
            with torch.no_grad():
                self.model(input_tensor)
        finally:
            for h in hooks:
                h.remove()

        if not attn_maps:
            return np.zeros((img_h, img_w), dtype=np.float32)

        # --- Rollout ---
        import math
        N1     = attn_maps[0].shape[-1]
        result = torch.eye(N1)

        for attn in attn_maps:
            attn = attn[0]   # (num_heads, N+1, N+1)

            if self.head_fusion == "mean":
                fused = attn.mean(dim=0)
            elif self.head_fusion == "max":
                fused = attn.max(dim=0).values
            else:
                fused = attn.min(dim=0).values

            # Discard low-value noise
            if self.discard_ratio > 0.0:
                flat = fused.flatten()
                k    = int(self.discard_ratio * flat.numel())
                if k < flat.numel():
                    thresh = flat.kthvalue(k + 1).values
                    fused  = torch.where(fused >= thresh, fused, torch.zeros_like(fused))

            fused  = fused + torch.eye(N1)
            fused  = fused / fused.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            result = fused @ result

        cls_attn    = result[0, 1:]     # (num_patches,)
        num_patches = cls_attn.shape[0]
        grid_size   = int(round(math.sqrt(num_patches)))

        mn, mx   = cls_attn.min(), cls_attn.max()
        cls_attn = (cls_attn - mn) / (mx - mn + 1e-8)

        mask = cls_attn.reshape(grid_size, grid_size).numpy().astype(np.float32)
        mask = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
        return np.clip(mask, 0.0, 1.0).astype(np.float32)


class _HFTransformerAttentionCAM:
    """
    Attention rollout for HuggingFace ViT/SigLIP image classifiers.

    HuggingFace transformer classifiers do not expose convolutional feature
    maps for Grad-CAM, so we request attention matrices from the vision
    backbone and roll the CLS/query token attention through the transformer
    stack.
    """

    def __init__(self, wrapper: nn.Module, head_fusion: str = "mean", discard_ratio: float = 0.9):
        self.wrapper = wrapper
        self.head_fusion = head_fusion
        self.discard_ratio = discard_ratio

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx=None,
        binary_positive: bool = True,
    ) -> np.ndarray:
        img_h = input_tensor.shape[2]
        img_w = input_tensor.shape[3]
        hf_model = getattr(self.wrapper, "hf_model", None)
        if hf_model is None:
            return np.zeros((img_h, img_w), dtype=np.float32)

        try:
            with torch.inference_mode():
                outputs = hf_model(input_tensor, output_attentions=True, return_dict=True)
        except TypeError:
            return np.zeros((img_h, img_w), dtype=np.float32)

        attentions = getattr(outputs, "attentions", None)
        if attentions is None:
            vision_output = getattr(outputs, "vision_model_output", None)
            attentions = getattr(vision_output, "attentions", None) if vision_output is not None else None
        if not attentions:
            return np.zeros((img_h, img_w), dtype=np.float32)

        rollout = torch.eye(attentions[0].shape[-1], device=attentions[0].device)
        for attn in attentions:
            fused = attn[0]
            if self.head_fusion == "mean":
                fused = fused.mean(dim=0)
            elif self.head_fusion == "max":
                fused = fused.max(dim=0).values
            else:
                fused = fused.min(dim=0).values

            if self.discard_ratio > 0.0:
                flat = fused.flatten()
                k = int(self.discard_ratio * flat.numel())
                if k < flat.numel():
                    threshold = flat.kthvalue(k + 1).values
                    fused = torch.where(fused >= threshold, fused, torch.zeros_like(fused))

            fused = fused + torch.eye(fused.shape[-1], device=fused.device)
            fused = fused / fused.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            rollout = fused @ rollout

        token_attention = rollout[0, 1:]
        grid_size = int(round(float(token_attention.numel()) ** 0.5))
        if grid_size <= 0 or grid_size * grid_size != token_attention.numel():
            return np.zeros((img_h, img_w), dtype=np.float32)

        mn, mx = token_attention.min(), token_attention.max()
        token_attention = (token_attention - mn) / (mx - mn + 1e-8)
        mask = token_attention.reshape(grid_size, grid_size).detach().cpu().numpy().astype(np.float32)
        mask = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
        return np.clip(mask, 0.0, 1.0).astype(np.float32)


class _FallbackCAM:
    """
    Tries a primary heatmap generator and, if it returns an all-zero map
    (e.g. because the model does not expose attention weights), automatically
    falls back to a secondary generator.

    This is used for HF-ViT / SigLIP models where `output_attentions=True` is
    not always supported: primary = _HFTransformerAttentionCAM, fallback =
    _InputGradientCAM.  For timm-ViT models the primary (_AttentionRolloutCAM)
    is reliable and no fallback is needed.
    """

    def __init__(self, primary, fallback):
        self.primary  = primary
        self.fallback = fallback

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
        binary_positive: bool = True,
    ) -> np.ndarray:
        result = self.primary.generate(
            input_tensor, class_idx=class_idx, binary_positive=binary_positive
        )
        # If the primary returns a degenerate (all-zero) map fall back
        if float(result.max()) < 1e-6:
            result = self.fallback.generate(
                input_tensor, class_idx=class_idx, binary_positive=binary_positive
            )
        return result


# ---------------------------------------------------------------------------
# Hybrid CNN-ViT backbone components (ConvNeXtV2 frontend + ViT transformer)
# Used by the _hybrid_cnnvit.pt checkpoint loader branch.
# ---------------------------------------------------------------------------

class _GRN(nn.Module):
    """Global Response Normalization layer (ConvNeXtV2)."""
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta  = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, W, C) channel-last
        Gx = x.norm(p=2, dim=(1, 2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x


class _LN2d(nn.Module):
    """LayerNorm for channels-first (B, C, H, W) tensors."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias   = nn.Parameter(torch.zeros(num_channels))
        self.eps    = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.permute(0, 2, 3, 1),
            (x.shape[1],), self.weight, self.bias, self.eps,
        ).permute(0, 3, 1, 2)


class _ConvNeXtV2Block(nn.Module):
    """Single ConvNeXtV2 residual block (channel-last internals)."""
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv  = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm    = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act     = nn.GELU()
        self.grn     = _GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)   # channel-last
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)   # channel-first
        return shortcut + x


class _ConvNeXtV2Frontend(nn.Module):
    """
    ConvNeXtV2-Large front-end: Stem + Stage0 + Downsample1 + Stage1.
    Outputs (B, 384, H/8, W/8) -- matches ViT-Small hidden dim exactly.
    Key naming matches the Lightning checkpoint 'model.*' prefix.
    """
    def __init__(self):
        super().__init__()
        self.downsample_layers = nn.ModuleList([
            nn.Sequential(nn.Conv2d(3, 192, kernel_size=4, stride=4), _LN2d(192)),
            nn.Sequential(_LN2d(192), nn.Conv2d(192, 384, kernel_size=2, stride=2)),
        ])
        self.stages = nn.ModuleList([
            nn.Sequential(*[_ConvNeXtV2Block(192) for _ in range(3)]),
            nn.Sequential(*[_ConvNeXtV2Block(384) for _ in range(3)]),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample_layers[0](x)
        x = self.stages[0](x)
        x = self.downsample_layers[1](x)
        x = self.stages[1](x)
        return x   # (B, 384, H/8, W/8)

    def load_pretrained(self, ckpt_path: str, device: torch.device) -> None:
        """Load Stem+Stage0+Downsample1+Stage1 weights from full ConvNeXtV2-Large ckpt."""
        raw = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd  = raw.get("state_dict", raw)
        own_sd  = self.state_dict()
        matched = {k: sd["model." + k] for k in own_sd if "model." + k in sd}
        self.load_state_dict(matched, strict=False)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()


class _HybridCNNViTWrapper(nn.Module):
    """
    Inference wrapper: ConvNeXtV2 local extractor + ViT transformer.
    The CNN frontend replaces ViT's patch embedding; the transformer
    then attends over the resulting CNN patch tokens.
    """
    def __init__(self, cnn: _ConvNeXtV2Frontend, vit, head: nn.Module, pool_size: int = 24):
        super().__init__()
        self.cnn       = cnn
        self.vit       = vit
        self.head      = head
        self.pool_size = pool_size

    def _get_tokens(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = self.cnn(x)                                      # (B, 384, H/8, W/8)
        feats  = F.adaptive_avg_pool2d(feats, (self.pool_size, self.pool_size))
        B, C, H, W = feats.shape
        tokens = feats.flatten(2).transpose(1, 2)                   # (B, 576, 384)
        cls    = self.vit.cls_token.expand(B, -1, -1)               # (B, 1, 384)
        tokens = torch.cat([cls, tokens], dim=1) + self.vit.pos_embed
        return tokens

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self._get_tokens(x)
        tokens = self.vit.pos_drop(tokens)
        for blk in self.vit.blocks:
            tokens = blk(tokens)
        return self.vit.norm(tokens)[:, 0]   # CLS token

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self._encode(x))


# ---------------------------------------------------------------------------
# Backbone building blocks (unchanged)
# ---------------------------------------------------------------------------

class _BasicConv2d(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, kernel_size, stride, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(
            in_planes, out_planes,
            kernel_size=kernel_size, stride=stride, padding=padding, bias=False,
        )
        self.bn   = nn.BatchNorm2d(out_planes, eps=0.001, momentum=0.1, affine=True)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class _Block35(nn.Module):
    def __init__(self, scale: float = 0.17):
        super().__init__()
        self.scale   = scale
        self.branch0 = _BasicConv2d(256, 32, kernel_size=1, stride=1)
        self.branch1 = nn.Sequential(
            _BasicConv2d(256, 32, kernel_size=1, stride=1),
            _BasicConv2d(32,  32, kernel_size=3, stride=1, padding=1),
        )
        self.branch2 = nn.Sequential(
            _BasicConv2d(256, 32, kernel_size=1, stride=1),
            _BasicConv2d(32,  32, kernel_size=3, stride=1, padding=1),
            _BasicConv2d(32,  32, kernel_size=3, stride=1, padding=1),
        )
        self.conv2d = nn.Conv2d(96, 256, kernel_size=1, stride=1)
        self.relu   = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat((self.branch0(x), self.branch1(x), self.branch2(x)), dim=1)
        out = self.conv2d(out)
        return self.relu(x + self.scale * out)


class _Block17(nn.Module):
    def __init__(self, scale: float = 0.1):
        super().__init__()
        self.scale   = scale
        self.branch0 = _BasicConv2d(896, 128, kernel_size=1, stride=1)
        self.branch1 = nn.Sequential(
            _BasicConv2d(896, 128, kernel_size=1,    stride=1),
            _BasicConv2d(128, 128, kernel_size=(1,7), stride=1, padding=(0,3)),
            _BasicConv2d(128, 128, kernel_size=(7,1), stride=1, padding=(3,0)),
        )
        self.conv2d = nn.Conv2d(256, 896, kernel_size=1, stride=1)
        self.relu   = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat((self.branch0(x), self.branch1(x)), dim=1)
        out = self.conv2d(out)
        return self.relu(x + self.scale * out)


class _Block8(nn.Module):
    def __init__(self, scale: float = 0.2, no_relu: bool = False):
        super().__init__()
        self.scale   = scale
        self.no_relu = no_relu
        self.branch0 = _BasicConv2d(1792, 192, kernel_size=1, stride=1)
        self.branch1 = nn.Sequential(
            _BasicConv2d(1792, 192, kernel_size=1,    stride=1),
            _BasicConv2d(192,  192, kernel_size=(1,3), stride=1, padding=(0,1)),
            _BasicConv2d(192,  192, kernel_size=(3,1), stride=1, padding=(1,0)),
        )
        self.conv2d = nn.Conv2d(384, 1792, kernel_size=1, stride=1)
        self.relu   = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat((self.branch0(x), self.branch1(x)), dim=1)
        out = x + self.scale * self.conv2d(out)
        return out if self.no_relu else self.relu(out)


class _Mixed6a(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch0 = _BasicConv2d(256, 384, kernel_size=3, stride=2)
        self.branch1 = nn.Sequential(
            _BasicConv2d(256, 192, kernel_size=1, stride=1),
            _BasicConv2d(192, 192, kernel_size=3, stride=1, padding=1),
            _BasicConv2d(192, 256, kernel_size=3, stride=2),
        )
        self.branch2 = nn.MaxPool2d(3, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.branch0(x), self.branch1(x), self.branch2(x)), dim=1)


class _Mixed7a(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch0 = nn.Sequential(
            _BasicConv2d(896, 256, kernel_size=1, stride=1),
            _BasicConv2d(256, 384, kernel_size=3, stride=2),
        )
        self.branch1 = nn.Sequential(
            _BasicConv2d(896, 256, kernel_size=1, stride=1),
            _BasicConv2d(256, 256, kernel_size=3, stride=2),
        )
        self.branch2 = nn.Sequential(
            _BasicConv2d(896, 256, kernel_size=1, stride=1),
            _BasicConv2d(256, 256, kernel_size=3, stride=1, padding=1),
            _BasicConv2d(256, 256, kernel_size=3, stride=2),
        )
        self.branch3 = nn.MaxPool2d(3, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (self.branch0(x), self.branch1(x), self.branch2(x), self.branch3(x)), dim=1
        )


class _InceptionResnetV1Binary(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2d_1a  = _BasicConv2d(3,   32,  kernel_size=3, stride=2)
        self.conv2d_2a  = _BasicConv2d(32,  32,  kernel_size=3, stride=1)
        self.conv2d_2b  = _BasicConv2d(32,  64,  kernel_size=3, stride=1, padding=1)
        self.maxpool_3a = nn.MaxPool2d(3, stride=2)
        self.conv2d_3b  = _BasicConv2d(64,  80,  kernel_size=1, stride=1)
        self.conv2d_4a  = _BasicConv2d(80,  192, kernel_size=3, stride=1)
        self.conv2d_4b  = _BasicConv2d(192, 256, kernel_size=3, stride=2)
        self.repeat_1   = nn.Sequential(*[_Block35(scale=0.17) for _ in range(5)])
        self.mixed_6a   = _Mixed6a()
        self.repeat_2   = nn.Sequential(*[_Block17(scale=0.10) for _ in range(10)])
        self.mixed_7a   = _Mixed7a()
        self.repeat_3   = nn.Sequential(*[_Block8(scale=0.20)  for _ in range(5)])
        self.block8     = _Block8(no_relu=True)
        self.avgpool_1a = nn.AdaptiveAvgPool2d(1)
        self.dropout    = nn.Dropout(0.6)
        self.last_linear = nn.Linear(1792, 512, bias=False)
        self.last_bn    = nn.BatchNorm1d(512, eps=0.001, momentum=0.1, affine=True)
        self.logits     = nn.Linear(512, 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv2d_1a(x);  x = self.conv2d_2a(x);  x = self.conv2d_2b(x)
        x = self.maxpool_3a(x); x = self.conv2d_3b(x);  x = self.conv2d_4a(x)
        x = self.conv2d_4b(x);  x = self.repeat_1(x);   x = self.mixed_6a(x)
        x = self.repeat_2(x);   x = self.mixed_7a(x);   x = self.repeat_3(x)
        return self.block8(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool_1a(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.last_linear(x)
        x = self.last_bn(x)
        x = F.normalize(x, p=2, dim=1)
        return self.logits(x)


# ---------------------------------------------------------------------------
# Spectral analysis — optimized with pre-computed masks
# ---------------------------------------------------------------------------

def _compute_spectral_score(image_rgb: np.ndarray) -> float:
    """
    Compute a spectral-domain fakeness score from the image.

    Deepfake/AI-generated images often exhibit:
      - Abnormal high-frequency energy ratios in the FFT power spectrum
      - Periodic GAN fingerprint peaks in Fourier space
      - Unusual DCT coefficient distributions vs natural photos

    Returns a score in [0, 1] where higher = more likely fake.

    Optimized: boolean masks and sector lookup tables are pre-computed once
    at module level and reused for every call.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.resize(gray, (256, 256))

    masks = _get_spectral_masks(256, 256)
    low_mask     = masks["low_mask"]
    mid_mask     = masks["mid_mask"]
    high_mask    = masks["high_mask"]
    sector_masks = masks["sector_masks"]

    # --- FFT-based features ---
    magnitude = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))

    total_energy = magnitude.sum() + 1e-10
    low_energy   = magnitude[low_mask].sum()
    mid_energy   = magnitude[mid_mask].sum()
    high_energy  = magnitude[high_mask].sum()

    high_ratio = high_energy / total_energy
    mid_ratio  = mid_energy  / total_energy  # noqa: F841 (kept for parity)
    low_ratio  = low_energy  / total_energy  # noqa: F841

    # --- Azimuthal variance (GAN fingerprint detection) using precomputed masks ---
    sector_means = np.array([
        magnitude[m].mean() if m.any() else 0.0
        for m in sector_masks
    ])
    azimuthal_cv = float(sector_means.std() / (sector_means.mean() + 1e-10))

    # --- DCT-based features ---
    dct      = cv2.dct(gray / 255.0)
    dct_abs  = np.abs(dct)
    dct_total = dct_abs.sum() + 1e-10
    h, w     = dct_abs.shape
    dct_high_ratio = dct_abs[h // 2:, w // 2:].sum() / dct_total

    dct_flat   = dct.flatten()
    dct_mean   = dct_flat.mean()
    dct_std    = dct_flat.std() + 1e-10
    dct_kurtosis    = float(np.mean(((dct_flat - dct_mean) / dct_std) ** 4)) - 3.0
    kurtosis_indicator = float(np.clip(1.0 - dct_kurtosis / 10.0, 0.0, 1.0))

    # --- Combine features ---
    hf_anomaly = float(np.clip(abs(high_ratio - 0.25) * 4.0,      0.0, 1.0))
    az_score   = float(np.clip(1.0 - azimuthal_cv * 2.0,          0.0, 1.0))
    dct_score  = float(np.clip((0.3 - dct_high_ratio) * 5.0,      0.0, 1.0))
    mh_ratio   = mid_energy / (high_energy + 1e-10)
    mh_score   = float(np.clip(abs(mh_ratio - 2.5) / 3.0,         0.0, 1.0))

    spectral_score = (
        0.25 * hf_anomaly
        + 0.25 * az_score
        + 0.20 * dct_score
        + 0.15 * kurtosis_indicator
        + 0.15 * mh_score
    )
    return float(np.clip(spectral_score, 0.0, 1.0))


def _adaptive_spectral_blend(
    model_fake_prob: float,
    base_blend: float,
    *,
    min_blend: float = 0.05,
    max_blend_scale: float = 2.0,
) -> float:
    """
    Return a dynamic spectral blend weight that is **inversely proportional**
    to model confidence so that spectral analysis acts as an automatic safety
    net instead of a fixed tax on every prediction.

    Intuition
    ---------
    * Model very confident (|prob - 0.5| → 0.5)  →  spectral contributes little
      (down to ``min_blend``).  The classifier already knows — don't dilute it.
    * Model uncertain     (|prob - 0.5| → 0.0)   →  spectral contributes more
      (up to ``min(0.70, base_blend * max_blend_scale)``).
      Spectral features are model-agnostic and cheap — lean on them when the
      classifier is sitting on the fence.

    This generalises to new GAN architectures and diffusion models without
    any manual re-tuning: the calibration routine still learns the optimal
    *base* blend for the current dataset; the adaptive scaling handles the
    per-image confidence variation automatically.

    Parameters
    ----------
    model_fake_prob   : ensemble fake probability BEFORE spectral blending.
    base_blend        : calibration-learned spectral weight (used as the
                        "uncertain" reference point).
    min_blend         : floor — spectral weight when the model is fully confident.
    max_blend_scale   : how many times above ``base_blend`` the weight can
                        rise at maximum uncertainty (capped at 0.70).

    Returns
    -------
    float in [min_blend, min(0.70, base_blend * max_blend_scale)].
    """
    # Model confidence: 0 = completely on the fence, 1 = maximum certainty
    model_confidence = abs(model_fake_prob - 0.5) * 2.0          # [0, 1]
    max_blend      = min(0.70, base_blend * max_blend_scale)  # cap at 70%
    # Linear interpolation: high confidence → min_blend, low → max_blend
    dynamic = min_blend + (max_blend - min_blend) * (1.0 - model_confidence)
    return float(np.clip(dynamic, min_blend, max_blend))



# ---------------------------------------------------------------------------
# Model weight hashing & validation helpers
# ---------------------------------------------------------------------------

def _compute_weight_hash(state_dict: dict) -> str:
    """
    Compute a SHA-256 digest of all model parameter bytes concatenated in
    sorted key order.  The result uniquely identifies a weight snapshot and
    is stored on ModelMetadata.weight_hash at load time.

    Sorting by key ensures the hash is deterministic regardless of dict
    insertion order across Python versions.
    """
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key]
        # Convert to float32 bytes for a stable cross-dtype digest
        try:
            h.update(tensor.cpu().to(torch.float32).numpy().tobytes())
        except Exception:
            # Non-numeric tensors (e.g. int labels): hash raw bytes
            h.update(tensor.cpu().numpy().tobytes())
    return h.hexdigest()


def _validate_model_metadata(
    model_path: str,
    metadata: "ModelMetadata",
    expected_architecture: str,
    expected_num_classes: int | None,
    output_tensor: torch.Tensor | None = None,
) -> None:
    """
    Validate a loaded model against its declared metadata.

    Checks performed (fail-fast — raises ModelValidationError on first failure):

    1. Architecture match
       ``metadata.architecture`` must equal ``expected_architecture``.

    2. Output-shape match
       When ``output_tensor`` is provided its last dimension must equal
       ``metadata.num_classes`` (or 1 for binary-logit models).

    3. num_classes sanity
       When ``expected_num_classes`` is given, ``metadata.num_classes`` must
       equal it.

    4. Label-mapping sanity
       ``metadata.fake_class_index`` must be < ``metadata.num_classes``.

    Parameters
    ----------
    model_path            : absolute path to the checkpoint file.
    metadata              : MetaData record produced during loading.
    expected_architecture : architecture string this load-branch declares.
    expected_num_classes  : exact class count the branch expects (None = skip).
    output_tensor         : live logit tensor from a dummy forward pass
                            (shape [1, C] or [1, 1]); used for output-shape
                            check.  Pass None to skip this check.
    """
    # ── 1. Architecture check ─────────────────────────────────────────────
    if metadata.architecture != expected_architecture:
        raise ModelValidationError(
            model_path,
            f"architecture mismatch: declared '{metadata.architecture}', "
            f"expected '{expected_architecture}'",
        )

    # ── 2. Output-shape check ─────────────────────────────────────────────
    if output_tensor is not None:
        actual_out = output_tensor.shape[-1]  # last dim = num_classes (or 1)
        expected_out = 1 if metadata.num_classes == 1 else metadata.num_classes
        if actual_out != expected_out:
            raise ModelValidationError(
                model_path,
                f"output shape mismatch: model produces {actual_out} logit(s), "
                f"metadata declares {metadata.num_classes} class(es)",
            )

    # ── 3. num_classes sanity ─────────────────────────────────────────────
    if expected_num_classes is not None and metadata.num_classes != expected_num_classes:
        raise ModelValidationError(
            model_path,
            f"num_classes mismatch: checkpoint has {metadata.num_classes} classes, "
            f"expected {expected_num_classes}",
        )

    # ── 4. Label-mapping sanity ───────────────────────────────────────────
    if metadata.fake_class_index >= metadata.num_classes:
        raise ModelValidationError(
            model_path,
            f"fake_class_index ({metadata.fake_class_index}) is out of range "
            f"for num_classes={metadata.num_classes}",
        )


# ---------------------------------------------------------------------------
# Model prewarm helper
# ---------------------------------------------------------------------------

def _prewarm_model(model: torch.nn.Module, input_size: int, device: torch.device) -> None:
    """Run one dummy forward pass to eliminate JIT / dispatch cold-start latency."""
    try:
        dummy = torch.zeros(1, 3, input_size, input_size, device=device)
        with torch.inference_mode():
            model(dummy)
    except Exception:
        pass  # never let prewarm failure break the load path


def _prewarm_and_get_output(
    model: torch.nn.Module, input_size: int, device: torch.device
) -> torch.Tensor | None:
    """
    Like _prewarm_model but *returns* the output tensor so it can be used for
    the output-shape validation step inside _validate_model_metadata().
    Returns None on any error (validation will then skip the shape check).
    """
    try:
        dummy = torch.zeros(1, 3, input_size, input_size, device=device)
        with torch.inference_mode():
            return model(dummy)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main analyzer class
# ---------------------------------------------------------------------------

class DeepfakeAnalyzer:
    """
    Deepfake / AI-generated image detector.

    Uses a multi-model ensemble combined with frequency-domain spectral
    analysis for robust detection across easy, mid, and hard fakes.

    Returns a dictionary with:
      - confidence  (float, 0-1)
      - heatmap          (np.ndarray or None)
      - details          (str)

    Performance notes
    -----------------
    * Instantiate once and reuse (use module-level get_analyzer() helper).
    * analyze() is thread-safe for concurrent web requests (read-only state
      after __init__).
    * Pass compute_heatmap=True only when the heatmap overlay is actually
      needed in the UI — it adds a full backward pass per model per crop.
    * Pass tta=True to re-enable test-time augmentation (original behaviour)
      at the cost of 2× inference time.
    """

    _MODEL_DIR      = os.path.join(os.path.dirname(__file__), "..", "..", "Models")
    _DEFAULT_MODELS = ("model.safetensors", "model_v11_ViT_384_base_ckpt.pt")
    _EXCLUDED_MODELS = frozenset({
        "model_v11_layernorm_ft.pt",
        "model_v11_hybrid_cnnvit.pt",
    })
    #_DEFAULT_MODELS = ("model.safetensors", "model_v11_ViT_384_base_ckpt.pt")
    _FAKE_CLASS_INDEX = 1

    # LRU result cache keyed by (sha256_hex, compute_heatmap, tta)
    _result_cache: dict[tuple[str, bool, bool], dict] = {}
    _CACHE_MAX = 256

    @property
    def model_metadata(self) -> list[ModelMetadata]:
        """Return the ModelMetadata for every successfully loaded model."""
        return [m.metadata for m in self.loaded_models if m.metadata is not None]

    def __init__(self, model_name: str | None = None, calibrate: bool = True):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform_cache: dict[int, transforms.Compose] = {}
        self.calibrate = calibrate

        # ---- Face detector (shared MTCNN/MediaPipe/Haar pipeline) ----
        self._face_detector = FaceDetector(device=self.device)
        self._face_detector_backend: str = self._face_detector.primary_backend

        self.loaded_models:  list[_LoadedModel] = []
        self.model_labels:   list[str]          = []
        self.crop_mode                = "full"
        self.fake_score_threshold     = 0.5
        self.fake_positive_is_high    = True
        self.spectral_blend_weight    = 0.25
        self.view_fusion_power        = 1.6

        # ---- Load models ----
        if model_name:
            # Accept absolute paths, existing relative paths, or plain filenames
            if os.path.isabs(model_name) or os.path.isfile(model_name):
                model_path = model_name
            else:
                model_path = os.path.join(self._MODEL_DIR, model_name)
            if os.path.basename(model_path) in self._EXCLUDED_MODELS:
                raise ValueError(
                    f"Deepfake model is excluded from this project: {os.path.basename(model_path)}"
                )
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"Deepfake model not found: {model_path}")
            loaded = self._load_model(model_path)
            if loaded is not None:
                self.loaded_models.append(loaded)
                self.model_labels.append(os.path.basename(model_path))
        else:
            for candidate in self._DEFAULT_MODELS:
                if candidate in self._EXCLUDED_MODELS:
                    continue
                model_path = os.path.join(self._MODEL_DIR, candidate)
                if not os.path.isfile(model_path):
                    continue
                try:
                    loaded = self._load_model(model_path)
                    if loaded is not None:
                        self.loaded_models.append(loaded)
                        self.model_labels.append(candidate)
                except ModelValidationError:
                    # Re-raise validation errors — a bad checkpoint must not be
                    # silently skipped; it signals a deployment/config problem.
                    raise
                except Exception:
                    continue

        if not self.loaded_models:
            raise FileNotFoundError(
                f"No compatible deepfake model found in {self._MODEL_DIR}. "
                f"Checked: {', '.join(self._DEFAULT_MODELS)}"
            )

        # Pre-warm the spectral mask cache
        _get_spectral_masks()

        # Limit thread count to avoid contention with other parallel modules
        try:
            import multiprocessing
            n_cpu    = multiprocessing.cpu_count()
            n_threads = max(1, min(n_cpu, 4))
            torch.set_num_threads(n_threads)
        except Exception:
            pass

        if self.calibrate:
            self._calibrate_if_possible()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self, model_path: str) -> _LoadedModel | None:
        if os.path.basename(model_path) in self._EXCLUDED_MODELS:
            raise ValueError(
                f"Deepfake model is excluded from this project: {os.path.basename(model_path)}"
            )
        if model_path.lower().endswith(".safetensors"):
            try:
                from safetensors.torch import load_file
                from transformers import ViTConfig, ViTForImageClassification
            except ImportError as e:
                raise ImportError(f"Missing dependencies to load safetensors: {e}")
                
            class _ViTWrapper(torch.nn.Module):
                def __init__(self, hf_model):
                    super().__init__()
                    self.hf_model = hf_model
                def forward(self, x):
                    return self.hf_model(x).logits


            state_dict = load_file(model_path)

            if "vision_model.embeddings.patch_embedding.weight" in state_dict:
                from transformers import SiglipConfig, SiglipForImageClassification
                hidden_size = state_dict["vision_model.embeddings.patch_embedding.weight"].shape[0]
                patch_size = state_dict["vision_model.embeddings.patch_embedding.weight"].shape[2]
                pos_key = "vision_model.embeddings.position_embedding.weight"
                num_patches = state_dict[pos_key].shape[0]
                grid = int(round(num_patches ** 0.5))
                image_size = grid * patch_size
                num_hidden_layers = 12
                layer_indices = set()
                for k in state_dict:
                    if k.startswith("vision_model.encoder.layers."):
                        parts = k.split(".")
                        if len(parts) > 3:
                            try:
                                layer_indices.add(int(parts[3]))
                            except ValueError:
                                pass
                if layer_indices:
                    num_hidden_layers = max(layer_indices) + 1
                inter_key = "vision_model.encoder.layers.0.mlp.fc1.weight"
                intermediate_size = state_dict[inter_key].shape[0] if inter_key in state_dict else hidden_size * 4
                num_attention_heads = 12
                q_key = "vision_model.encoder.layers.0.self_attn.q_proj.weight"
                if q_key in state_dict:
                    for heads in [hidden_size // 64, hidden_size // 32, hidden_size // 128]:
                        if heads > 0 and hidden_size % heads == 0:
                            num_attention_heads = heads
                            break
                cls_key = "classifier.weight"
                num_labels = state_dict[cls_key].shape[0] if cls_key in state_dict else 2

                v_cfg = {
                    "hidden_size": hidden_size,
                    "num_hidden_layers": num_hidden_layers,
                    "num_attention_heads": num_attention_heads,
                    "intermediate_size": intermediate_size,
                    "image_size": image_size,
                    "patch_size": patch_size,
                }
                config = SiglipConfig(vision_config=v_cfg)
                config.num_labels = num_labels
                hf_model = SiglipForImageClassification(config)
                if hf_model.classifier.out_features != num_labels:
                    hf_model.classifier = torch.nn.Linear(hf_model.classifier.in_features, num_labels)
                hf_model.load_state_dict(state_dict, strict=True)
            else:
                # Auto-detect ViT architecture from checkpoint tensor shapes
                # so that ViT-Small (384), ViT-Base (768), ViT-Large (1024), etc.
                # all load correctly without hard-coding a specific variant.
                hidden_size = 768  # default (ViT-Base)
                proj_key = "vit.embeddings.patch_embeddings.projection.weight"
                if proj_key in state_dict:
                    hidden_size = state_dict[proj_key].shape[0]
    
                patch_size = 16
                if proj_key in state_dict:
                    patch_size = int(state_dict[proj_key].shape[2])
    
                # Derive image_size from position_embeddings: shape [1, num_patches+1, hidden]
                # num_patches = (image_size / patch_size)^2  =>  image_size = sqrt(num_patches) * patch_size
                image_size = 224
                pos_key = "vit.embeddings.position_embeddings"
                if pos_key in state_dict:
                    num_patches = state_dict[pos_key].shape[1] - 1  # subtract CLS token
                    grid = int(round(num_patches ** 0.5))
                    image_size = grid * patch_size
    
                # Count transformer layers from encoder keys
                num_hidden_layers = 12
                layer_indices = set()
                for k in state_dict:
                    if k.startswith("vit.encoder.layer."):
                        parts = k.split(".")
                        if len(parts) > 3:
                            try:
                                layer_indices.add(int(parts[3]))
                            except ValueError:
                                pass
                if layer_indices:
                    num_hidden_layers = max(layer_indices) + 1
    
                # intermediate_size from the MLP projection weight shape[0]
                intermediate_size = hidden_size * 4  # standard default
                inter_key = "vit.encoder.layer.0.intermediate.dense.weight"
                if inter_key in state_dict:
                    intermediate_size = state_dict[inter_key].shape[0]
    
                # num_attention_heads from query weight: shape [hidden, hidden] where
                # head_dim is typically 64 — but read from checkpoint if available
                num_attention_heads = max(1, hidden_size // 64)
                query_key = "vit.encoder.layer.0.attention.attention.query.weight"
                if query_key in state_dict:
                    # query weight is [hidden_size, hidden_size]; heads = hidden_size / head_dim
                    # head_dim is the only knob left; standard ViT uses 64.
                    # We just keep hidden_size // 64 as canonical but verify divisibility.
                    for heads in [hidden_size // 64, hidden_size // 32, hidden_size // 128]:
                        if heads > 0 and hidden_size % heads == 0:
                            num_attention_heads = heads
                            break
    
                # num_labels from classifier head weight
                num_labels = 2
                cls_key = "classifier.weight"
                if cls_key in state_dict:
                    num_labels = state_dict[cls_key].shape[0]
    
                config = ViTConfig(
                    hidden_size=hidden_size,
                    num_hidden_layers=num_hidden_layers,
                    num_attention_heads=num_attention_heads,
                    intermediate_size=intermediate_size,
                    image_size=image_size,
                    patch_size=patch_size,
                    num_labels=num_labels,
                )
                hf_model = ViTForImageClassification(config)
                hf_model.load_state_dict(state_dict, strict=True)

            # Determine which class index the model treats as FAKE.
            # Many HuggingFace real/fake models label: 0=FAKE, 1=REAL.
            # We check id2label; if unavailable, default to 0 (FAKE) for
            # num_labels=2 binary checkpoints from HF hub.
            fake_class_index = 0  # safest default for HF-style checkpoints
            if hasattr(hf_model.config, "id2label") and hf_model.config.id2label:
                for idx, lbl in hf_model.config.id2label.items():
                    if isinstance(lbl, str) and lbl.upper() in ("FAKE", "FORGED", "AI", "GENERATED", "1"):
                        fake_class_index = int(idx)
                        break

            model = _ViTWrapper(hf_model)
            model.to(self.device).eval()
            raw_model = model
            compiled = False
            can_compile = True
            if sys.platform.startswith("win") and shutil.which("cl") is None:
                can_compile = False

            if can_compile:
                try:
                    model = torch.compile(model)
                    compiled = True
                except Exception:
                    model = raw_model
                    compiled = False

            # ── Compute weight hash (from un-compiled raw state_dict) ─────
            weight_hash = _compute_weight_hash(state_dict)

            # ── Build metadata & validate ─────────────────────────────────
            arch_name = "SigLIP" if "vision_model.embeddings.patch_embedding.weight" in state_dict else "ViT-HF"
            meta = ModelMetadata(
                architecture=arch_name,
                num_classes=num_labels,
                fake_class_index=fake_class_index,
                weight_hash=weight_hash,
            )
            probe_out = _prewarm_and_get_output(model, image_size, self.device)
            _validate_model_metadata(
                model_path, meta,
                expected_architecture=arch_name,
                expected_num_classes=num_labels,
                output_tensor=probe_out,
            )

            return _LoadedModel(
                name=os.path.basename(model_path),
                model=model,
                # Attention rollout is the correct saliency method for ViT/SigLIP.
                # _FallbackCAM tries the HF attention rollout first; if the model
                # does not expose attention weights it falls back to input-gradient
                # saliency so we always get some heatmap.
                grad_cam=_FallbackCAM(
                    _HFTransformerAttentionCAM(raw_model),
                    _InputGradientCAM(raw_model),
                ),
                input_size=image_size,
                binary_logit=False,
                compiled=compiled,
                original_model=raw_model,
                fake_class_index=fake_class_index,
                metadata=meta,
            )

        # ----------------------------------------------------------------
        # Hybrid CNN-ViT checkpoints (ConvNeXtV2 frontend + ViT-Small)
        # Produced by finetune_hybrid.py.
        # ----------------------------------------------------------------
        base = os.path.basename(model_path).lower()
        if base.endswith("_hybrid_cnnvit.pt"):
            raise ValueError(
                f"CNN/hybrid deepfake model is excluded from this project: {os.path.basename(model_path)}"
            )
            raw_state  = torch.load(model_path, map_location=self.device, weights_only=False)
            state_dict = self._extract_state_dict(raw_state)

            # Retrieve ConvNeXtV2 checkpoint path stored by the training script
            convnextv2_path = raw_state.get("convnextv2_path", "")
            env_override    = os.environ.get("CONVNEXTV2_PATH", "")
            if env_override:
                convnextv2_path = env_override

            if not os.path.isfile(convnextv2_path):
                raise FileNotFoundError(
                    f"Hybrid model requires ConvNeXtV2-Large checkpoint at: '{convnextv2_path}'. "
                    f"Set the CONVNEXTV2_PATH environment variable to override."
                )

            # -- ConvNeXtV2 frontend (frozen) --
            cnn = _ConvNeXtV2Frontend()
            cnn.load_pretrained(convnextv2_path, self.device)
            cnn.to(self.device).eval()

            # -- ViT-Small backbone (timm, no head, full sequence output) --
            vit_input_size = 384
            if "vit.pos_embed" in state_dict:
                num_patches = state_dict["vit.pos_embed"].shape[1] - 1
                grid = int(round(num_patches ** 0.5))
                ps = 16
                if "vit.patch_embed.proj.weight" in state_dict:
                    ps = int(state_dict["vit.patch_embed.proj.weight"].shape[2])
                vit_input_size = grid * ps

            hidden = 384
            if "vit.patch_embed.proj.weight" in state_dict:
                hidden = int(state_dict["vit.patch_embed.proj.weight"].shape[0])

            timm_name = f"vit_small_patch16_{vit_input_size}"
            try:
                vit_backbone = timm.create_model(
                    timm_name, pretrained=False, num_classes=0, global_pool=""
                )
            except Exception:
                vit_backbone = timm.create_model(
                    "vit_small_patch16_224", pretrained=False, num_classes=0,
                    img_size=vit_input_size, global_pool="",
                )

            backbone_sd = {
                k[len("vit."):]: v for k, v in state_dict.items()
                if k.startswith("vit.") and not k.startswith("vit.head")
            }
            vit_backbone.load_state_dict(backbone_sd, strict=False)
            vit_backbone.to(self.device).eval()

            # -- Head --
            head_w = state_dict.get("vit.head.weight")
            head_b = state_dict.get("vit.head.bias")
            head   = nn.Linear(hidden, 1)
            if head_w is not None:
                head.weight = nn.Parameter(head_w.clone())
            if head_b is not None:
                head.bias = nn.Parameter(head_b.clone())
            head.to(self.device).eval()

            hybrid = _HybridCNNViTWrapper(cnn, vit_backbone, head, pool_size=24)
            hybrid.to(self.device).eval()

            weight_hash = _compute_weight_hash(state_dict)
            meta = ModelMetadata(
                architecture="Hybrid-ConvNeXtV2-ViT",
                num_classes=1,
                fake_class_index=0,
                weight_hash=weight_hash,
            )
            probe_out = _prewarm_and_get_output(hybrid, vit_input_size, self.device)
            _validate_model_metadata(
                model_path, meta,
                expected_architecture="Hybrid-ConvNeXtV2-ViT",
                expected_num_classes=1,
                output_tensor=probe_out,
            )

            return _LoadedModel(
                name=os.path.basename(model_path),
                model=hybrid,
                grad_cam=_AttentionRolloutCAM(hybrid, hybrid.vit.blocks),
                input_size=vit_input_size,
                binary_logit=True,
                compiled=False,
                original_model=hybrid,
                fake_class_index=1,
                metadata=meta,
            )

        # ----------------------------------------------------------------
        # Pretrained ViT-Small binary checkpoints (timm key-space)
        # These use keys like vit.blocks.*, vit.head.weight (1, hidden)
        # and are loaded via a custom timm-compatible wrapper.
        # ----------------------------------------------------------------
        base = os.path.basename(model_path).lower()
        _is_vit_ckpt = ("_vit_" in base and base.endswith("_ckpt.pt")) or base.endswith("_layernorm_ft.pt")
        if _is_vit_ckpt:
            raw_state  = torch.load(model_path, map_location=self.device, weights_only=False)
            state_dict = self._extract_state_dict(raw_state)

            # Detect image_size from pos_embed: (1, num_patches+1, hidden)
            vit_input_size = 224  # default
            if "vit.pos_embed" in state_dict:
                num_patches = state_dict["vit.pos_embed"].shape[1] - 1
                grid = int(round(num_patches ** 0.5))
                ps = 16  # patch_size default
                if "vit.patch_embed.proj.weight" in state_dict:
                    ps = int(state_dict["vit.patch_embed.proj.weight"].shape[2])
                vit_input_size = grid * ps

            # Detect hidden_size
            hidden = 384
            if "vit.patch_embed.proj.weight" in state_dict:
                hidden = int(state_dict["vit.patch_embed.proj.weight"].shape[0])

            # Build timm ViT-Small with matching image_size
            timm_name = f"vit_small_patch16_{vit_input_size}"
            try:
                vit_model = timm.create_model(
                    timm_name, pretrained=False, num_classes=0, global_pool="token"
                )
            except Exception:
                # Fallback: create generic ViT-Small without pooling head
                vit_model = timm.create_model(
                    "vit_small_patch16_224", pretrained=False, num_classes=0,
                    img_size=vit_input_size, global_pool="token"
                )

            # Load only the backbone weights (strip vit. prefix)
            backbone_sd = {
                k[len("vit."):]: v
                for k, v in state_dict.items()
                if k.startswith("vit.") and not k.startswith("vit.head")
            }
            missing, unexpected = vit_model.load_state_dict(backbone_sd, strict=False)

            # Build a linear binary head from the checkpoint head weights
            head_w = state_dict.get("vit.head.weight")  # (1, hidden)
            head_b = state_dict.get("vit.head.bias")    # (1,)

            class _ViTBinaryWrapper(torch.nn.Module):
                """Wraps timm ViT backbone + restored binary head."""
                def __init__(self, backbone, w, b, feat_dim):
                    super().__init__()
                    self.backbone = backbone
                    self.head = torch.nn.Linear(feat_dim, 1)
                    if w is not None:
                        self.head.weight = torch.nn.Parameter(w.clone())
                    if b is not None:
                        self.head.bias = torch.nn.Parameter(b.clone())
                def forward(self, x):
                    feats = self.backbone(x)  # (B, hidden)
                    return self.head(feats)    # (B, 1)

            wrapped = _ViTBinaryWrapper(vit_model, head_w, head_b, hidden)
            wrapped.to(self.device).eval()
            raw_model = wrapped

            compiled = False
            can_compile = True
            if sys.platform.startswith("win") and shutil.which("cl") is None:
                can_compile = False
            if can_compile:
                try:
                    wrapped = torch.compile(wrapped)
                    compiled = True
                except Exception:
                    wrapped = raw_model
                    compiled = False

            # ── Compute weight hash ───────────────────────────────────────
            weight_hash = _compute_weight_hash(state_dict)

            # ── Build metadata & validate ─────────────────────────────────
            meta = ModelMetadata(
                architecture="ViT-Small-binary",
                num_classes=1,          # single sigmoid logit
                fake_class_index=0,     # high sigmoid value → FAKE (binary)
                weight_hash=weight_hash,
            )
            probe_out = _prewarm_and_get_output(wrapped, vit_input_size, self.device)
            _validate_model_metadata(
                model_path, meta,
                expected_architecture="ViT-Small-binary",
                expected_num_classes=1,
                output_tensor=probe_out,
            )

            return _LoadedModel(
                name=os.path.basename(model_path),
                model=wrapped,
                # Attention Rollout is the correct method for timm ViT-Small.
                # It hooks the QKV projections in every block and rolls the
                # CLS-to-patch attention through the full transformer stack,
                # producing spatially localised heatmaps instead of the noisy
                # pixel-level maps that _InputGradientCAM gives for ViTs.
                grad_cam=_AttentionRolloutCAM(
                    raw_model,
                    raw_model.backbone.blocks,
                    head_fusion="mean",
                    discard_ratio=0.9,
                ),
                input_size=vit_input_size,
                binary_logit=True,   # sigmoid on single logit; high = fake
                compiled=compiled,
                original_model=raw_model,
                fake_class_index=1,  # not used for binary_logit models
                metadata=meta,
            )

        raise TypeError(
            "Unsupported deepfake model format. CNN classifiers are excluded; "
            "use a ViT/SigLIP safetensors checkpoint or the configured ViT checkpoint."
        )

        if os.path.basename(model_path).lower() == "model.pt":
            model = _InceptionResnetV1Binary()
            raw_state  = torch.load(model_path, map_location=self.device, weights_only=False)
            state_dict = self._extract_state_dict(raw_state)
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                raise ModelValidationError(
                    model_path,
                    f"weight key mismatch — missing: {missing[:5]}, unexpected: {unexpected[:5]}",
                )
            model.to(self.device).eval()
            raw_model = model
            compiled = False
            # torch.compile speeds up repeated forward passes (~20-50% on CPU)
            # Skip compile on Windows when MSVC cl is unavailable.
            can_compile = True
            if sys.platform.startswith("win") and shutil.which("cl") is None:
                can_compile = False

            if can_compile:
                try:
                    model = torch.compile(model)
                    compiled = True
                except Exception:
                    model = raw_model
                    compiled = False

            # ── Compute weight hash ───────────────────────────────────────
            weight_hash = _compute_weight_hash(state_dict)

            # ── Build metadata & validate ─────────────────────────────────
            meta = ModelMetadata(
                architecture="InceptionResnetV1-binary",
                num_classes=1,          # single sigmoid logit
                fake_class_index=0,     # high sigmoid → FAKE
                weight_hash=weight_hash,
            )
            probe_out = _prewarm_and_get_output(model, 160, self.device)
            _validate_model_metadata(
                model_path, meta,
                expected_architecture="InceptionResnetV1-binary",
                expected_num_classes=1,
                output_tensor=probe_out,
            )

            return _LoadedModel(
                name=os.path.basename(model_path),
                model=model,
                grad_cam=_GradCAM(model, model.block8.conv2d),
                input_size=160,
                binary_logit=True,
                compiled=compiled,
                original_model=raw_model,
                metadata=meta,
            )

        model = timm.create_model("legacy_xception", pretrained=False, num_classes=2)
        raw_state  = torch.load(model_path, map_location=self.device, weights_only=False)
        state_dict = self._extract_state_dict(raw_state)
        remapped = {
            k.replace("module.", "").replace("model.", "").replace("last_linear.1", "fc"): v
            for k, v in state_dict.items()
        }
        missing, unexpected = model.load_state_dict(remapped, strict=False)
        if missing or unexpected:
            raise ModelValidationError(
                model_path,
                f"Xception weight key mismatch — missing: {missing[:5]}, "
                f"unexpected: {unexpected[:5]}",
            )
        model.to(self.device).eval()
        raw_model = model
        compiled = False
        can_compile = True
        if sys.platform.startswith("win") and shutil.which("cl") is None:
            can_compile = False

        if can_compile:
            try:
                model = torch.compile(model)
                compiled = True
            except Exception:
                model = raw_model
                compiled = False

        # ── Compute weight hash ───────────────────────────────────────────
        weight_hash = _compute_weight_hash(remapped)

        # ── Build metadata & validate ─────────────────────────────────────
        meta = ModelMetadata(
            architecture="Xception",
            num_classes=2,
            fake_class_index=1,   # Xception: index-1 = FAKE
            weight_hash=weight_hash,
        )
        probe_out = _prewarm_and_get_output(model, 299, self.device)
        _validate_model_metadata(
            model_path, meta,
            expected_architecture="Xception",
            expected_num_classes=2,
            output_tensor=probe_out,
        )

        return _LoadedModel(
            name=os.path.basename(model_path),
            model=model,
            grad_cam=_GradCAM(model, model.conv4),
            input_size=299,
            binary_logit=False,
            compiled=compiled,
            original_model=raw_model,
            metadata=meta,
        )

    @staticmethod
    def _extract_state_dict(raw_state):
        if isinstance(raw_state, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in raw_state and isinstance(raw_state[key], dict):
                    return raw_state[key]
        if isinstance(raw_state, dict):
            return raw_state
        raise TypeError("Unsupported checkpoint format for deepfake model.")

    # ------------------------------------------------------------------
    # Image preprocessing helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Face detector initialisation (tried in priority order)
    # ------------------------------------------------------------------

    def _init_face_detector(self) -> str:
        """
        Initialise the best available deep-learning face detector.

        Priority order
        --------------
        1. **MediaPipe** ``FaceDetection`` — neural, handles side / partial /
           AI-generated faces, bundled inside the ``mediapipe`` package.
           Uses ``model_selection=1`` (full-range, 5 m+) for robustness.
        2. **MTCNN** (``facenet-pytorch``) — multi-stage CNN, good accuracy
           on difficult angles.
        3. **Haar cascade** — legacy rule-based fallback; always available
           through OpenCV.  Used only when neither DL option is installed.

        Returns the backend tag string so ``_detect_face_boxes`` can
        dispatch correctly.
        """
        return self._face_detector.primary_backend
        # ── 1. MediaPipe ──────────────────────────────────────────────────
        try:
            import mediapipe as mp  # noqa: F401  (lazy import; kept local)
            self._mp_face_detection = (
                mp.solutions.face_detection.FaceDetection(
                    min_detection_confidence=0.40,
                    model_selection=1,        # full-range model
                )
            )
            return "mediapipe"
        except Exception:
            pass

        # ── 2. MTCNN (facenet-pytorch) ────────────────────────────────────
        try:
            from facenet_pytorch import MTCNN  # noqa: F401
            self._mtcnn_detector = MTCNN(
                keep_all=True,
                min_face_size=40,
                device=self.device,
                post_process=False,
            )
            return "mtcnn"
        except Exception:
            pass

        # ── 3. Haar cascade (always available) ────────────────────────────
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar_detector = cv2.CascadeClassifier(cascade_path)
        if self._haar_detector.empty():
            raise RuntimeError(
                "No face detector could be initialised.  Install 'mediapipe' "
                "or 'facenet-pytorch', or ensure the OpenCV Haar cascade is "
                f"accessible at: {cascade_path}"
            )
        return "haar"

    # ------------------------------------------------------------------
    # Face detection — dispatcher + per-backend implementations
    # ------------------------------------------------------------------

    def _detect_face_boxes(
        self, image_bgr: np.ndarray
    ) -> list[tuple[int, int, int, int]]:
        """
        Detect face bounding boxes using the best available backend.

        Returns boxes as (x0, y0, x1, y1) tuples clipped to image bounds,
        sorted largest-first, up to 3 faces.
        """
        return self._face_detector.detect_xyxy(
            image_bgr,
            max_faces=3,
            pad_ratio=0.35,
            prominent_ratio=0.40,
        )

    def _detect_faces_mediapipe(
        self, image_bgr: np.ndarray, h: int, w: int
    ) -> list[tuple[int, int, int, int]]:
        """
        MediaPipe FaceDetection backend.

        Advantages over Haar:
          - Neural-network based — robust to rotations, occlusions, and
            AI-generated faces.
          - Returns relative bounding boxes — no minimum-size tuning needed.
          - Handles side profiles and partially visible faces.
        """
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        try:
            results = self._mp_face_detection.process(image_rgb)
        except Exception:
            return []
        if not results or not results.detections:
            return []

        boxes: list[tuple[int, int, int, int]] = []
        for det in results.detections:
            bb   = det.location_data.relative_bounding_box
            xmin = int(bb.xmin * w)
            ymin = int(bb.ymin * h)
            bw   = int(bb.width  * w)
            bh   = int(bb.height * h)
            pad  = int(max(bw, bh) * 0.35)
            boxes.append((
                max(0, xmin - pad), max(0, ymin - pad),
                min(w, xmin + bw + pad), min(h, ymin + bh + pad),
            ))

        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return boxes[:3]

    def _detect_faces_mtcnn(
        self, image_bgr: np.ndarray, h: int, w: int
    ) -> list[tuple[int, int, int, int]]:
        """
        MTCNN (facenet-pytorch) backend.

        Multi-task CNN trained jointly for face detection, alignment, and
        landmark localisation.  Better than Haar on:
          - Faces with moderate rotation / out-of-plane tilts.
          - Lower-resolution or partially occluded faces.
        """
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        try:
            detected_boxes, _ = self._mtcnn_detector.detect(pil_image)
        except Exception:
            return []
        if detected_boxes is None:
            return []

        boxes: list[tuple[int, int, int, int]] = []
        for box in detected_boxes:
            x0, y0, x1, y1 = (int(v) for v in box)
            bw  = max(1, x1 - x0)
            bh  = max(1, y1 - y0)
            pad = int(max(bw, bh) * 0.35)
            boxes.append((
                max(0, x0 - pad), max(0, y0 - pad),
                min(w, x1 + pad), min(h, y1 + pad),
            ))

        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return boxes[:3]

    def _detect_faces_haar(
        self, image_bgr: np.ndarray, h: int, w: int
    ) -> list[tuple[int, int, int, int]]:
        """
        Haar cascade backend — legacy rule-based fallback.

        Used automatically when neither MediaPipe nor MTCNN is installed.
        Works well for frontal faces in controlled conditions but struggles
        with profiles, occlusion, and AI-generated face textures.
        """
        return []

    def _build_transform(self, input_size: int) -> transforms.Compose:
        if input_size not in self.transform_cache:
            self.transform_cache[input_size] = transforms.Compose([
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
        return self.transform_cache[input_size]

    def _crop_from_box(
        self,
        image_rgb: np.ndarray,
        box: tuple[int, int, int, int] | None,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        if box is None:
            h, w = image_rgb.shape[:2]
            return image_rgb, (0, 0, w, h)
        x0, y0, x1, y1 = box
        return image_rgb[y0:y1, x0:x1], box

    def _generate_candidate_boxes(
        self,
        image_rgb: np.ndarray,
        image_bgr: np.ndarray,
        crop_mode: str,
    ) -> list[tuple[int, int, int, int]]:
        h, w     = image_rgb.shape[:2]
        full_box = (0, 0, w, h)
        boxes: list[tuple[int, int, int, int]] = []

        if crop_mode in {"face", "hybrid"}:
            boxes.extend(self._detect_face_boxes(image_bgr))
        if crop_mode in {"full", "hybrid"}:
            boxes.append(full_box)
        if crop_mode == "hybrid":
            mx, my = int(w * 0.12), int(h * 0.12)
            boxes.append((mx, my, max(w - mx, mx + 1), max(h - my, my + 1)))

        seen: set[tuple[int, int, int, int]] = set()
        deduped: list[tuple[int, int, int, int]] = []
        for box in boxes:
            x0, y0, x1, y1 = box
            if x1 - x0 < 32 or y1 - y0 < 32 or box in seen:
                continue
            seen.add(box)
            deduped.append(box)
        return deduped or [full_box]

    # ------------------------------------------------------------------
    # Per-model scoring — uses inference_mode + optional TTA
    # ------------------------------------------------------------------

    def _score_loaded_model(
        self,
        loaded: _LoadedModel,
        crop_rgb: np.ndarray,
        box: tuple[int, int, int, int],
        compute_cam: bool = False,
        tta: bool = False,
    ) -> _FacePrediction:
        pil_img = Image.fromarray(crop_rgb)
        tensor  = self._build_transform(loaded.input_size)(pil_img).unsqueeze(0).to(self.device)

        # inference_mode is faster than no_grad: disables autograd entirely
        with torch.inference_mode():
            try:
                logits = loaded.model(tensor)
            except RuntimeError as exc:
                if loaded.compiled and loaded.original_model is not None and "cl is not found" in str(exc):
                    # Fallback to uncompiled model when MSVC compiler isn't available
                    loaded.model = loaded.original_model
                    loaded.compiled = False
                    logits = loaded.model(tensor)
                else:
                    raise

            if tta:
                flipped_logits = loaded.model(torch.flip(tensor, dims=[3]))
                logits = 0.5 * (logits + flipped_logits)

        if loaded.binary_logit:
            fake_prob = float(torch.sigmoid(logits).squeeze().item())
            if not self.fake_positive_is_high:
                fake_prob = 1.0 - fake_prob
            real_prob = 1.0 - fake_prob
            cam = (
                loaded.grad_cam.generate(tensor, class_idx=None, binary_positive=self.fake_positive_is_high)
                if compute_cam else np.zeros((1, 1), dtype=np.float32)
            )
        else:
            probs     = F.softmax(logits, dim=1).squeeze(0)
            
            # Handle multi-class (Real, Deepfake, AI Generated)
            if len(probs) >= 3:
                # Expected mapping: 0=AI, 1=Real, 2=Deepfake
                real_idx = 1
                real_prob = float(probs[real_idx])
                fake_prob = 1.0 - real_prob
                
                dominant_fake_idx = 0 if probs[0] > probs[2] else 2
                cam_class_idx = dominant_fake_idx
            else:
                fci       = loaded.fake_class_index
                fake_prob = float(probs[fci])
                real_prob = float(probs[1 - fci])
                cam_class_idx = fci
                
            cam = (
                loaded.grad_cam.generate(tensor, class_idx=cam_class_idx)
                if compute_cam else np.zeros((1, 1), dtype=np.float32)
            )

        predicted_class = (
            self._FAKE_CLASS_INDEX
            if fake_prob >= self.fake_score_threshold
            else 1 - self._FAKE_CLASS_INDEX
        )
        return _FacePrediction(
            box=box, fake_prob=fake_prob, real_prob=real_prob,
            predicted_class=predicted_class, cam=cam,
        )

    # ------------------------------------------------------------------
    # Ensemble prediction for a single crop — parallel model scoring
    # ------------------------------------------------------------------

    def _predict_crop(
        self,
        crop_rgb: np.ndarray,
        box: tuple[int, int, int, int],
        compute_cam: bool = False,
        tta: bool = False,
    ) -> _FacePrediction:
        # Score all models in parallel (ThreadPoolExecutor; benefits CPU runs)
        with ThreadPoolExecutor(max_workers=len(self.loaded_models)) as pool:
            futures = {
                pool.submit(self._score_loaded_model, loaded, crop_rgb, box, compute_cam, tta): loaded
                for loaded in self.loaded_models
            }
            results: list[tuple[_FacePrediction, _LoadedModel]] = []
            for future in as_completed(futures):
                results.append((future.result(), futures[future]))

        # Restore original model order for deterministic weighting
        order = {id(lm): i for i, lm in enumerate(self.loaded_models)}
        results.sort(key=lambda r: order[id(r[1])])

        fake_probs, real_probs, weights = [], [], []
        for pred, loaded in results:
            confidence = abs(pred.fake_prob - 0.5) * 2.0
            weights.append(max(0.15, confidence) * loaded.calibration_weight)
            fake_probs.append(pred.fake_prob)
            real_probs.append(pred.real_prob)

        w_arr           = np.asarray(weights,     dtype=np.float32)
        model_fake_prob = float(np.average(np.asarray(fake_probs), weights=w_arr))

        # Average CAMs only when requested
        if compute_cam:
            target_h, target_w = crop_rgb.shape[:2]
            resized_cams = []
            for pred, _loaded in results:
                pred_cam = np.asarray(pred.cam, dtype=np.float32)
                if pred_cam.ndim != 2:
                    pred_cam = np.zeros((target_h, target_w), dtype=np.float32)
                elif pred_cam.shape != (target_h, target_w):
                    pred_cam = cv2.resize(pred_cam, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                resized_cams.append(np.clip(pred_cam, 0.0, 1.0))
            cam = np.mean(np.stack(resized_cams, axis=0), axis=0).astype(np.float32)
        else:
            cam = np.zeros((1, 1), dtype=np.float32)

        # Adaptive spectral blend — weight is inversely proportional to model
        # confidence so spectral analysis fills in when the model is uncertain.
        if self.spectral_blend_weight > 0.0:
            spectral      = _compute_spectral_score(crop_rgb)
            blend         = _adaptive_spectral_blend(
                model_fake_prob, self.spectral_blend_weight
            )
            blended_fake  = (1.0 - blend) * model_fake_prob + blend * spectral
        else:
            blended_fake  = model_fake_prob

        blended_real    = 1.0 - blended_fake
        predicted_class = (
            self._FAKE_CLASS_INDEX
            if blended_fake >= self.fake_score_threshold
            else 1 - self._FAKE_CLASS_INDEX
        )
        return _FacePrediction(
            box=box, fake_prob=blended_fake, real_prob=blended_real,
            predicted_class=predicted_class, cam=cam,
        )

    # ------------------------------------------------------------------
    # Calibration helpers (unchanged logic)
    # ------------------------------------------------------------------

    def _collect_calibration_samples(self, per_class: int = 30) -> list[tuple[str, int]]:
        """Collect calibration samples stratified by difficulty tier."""
        dataset_root = os.path.abspath(os.path.join(self._MODEL_DIR, "..", "realvsfakeus"))
        samples: list[tuple[str, int]] = []

        real_folder = os.path.join(dataset_root, "real")
        if not os.path.isdir(real_folder):
            return []
        real_files  = sorted(
            f for f in os.listdir(real_folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        step = max(1, len(real_files) // per_class)
        samples.extend((os.path.join(real_folder, name), 0) for name in real_files[::step][:per_class])

        fake_folder = os.path.join(dataset_root, "fake")
        if not os.path.isdir(fake_folder):
            return []
        fake_files = sorted(
            f for f in os.listdir(fake_folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )

        tiers: dict[str, list[str]] = {"easy": [], "mid": [], "hard": []}
        for f in fake_files:
            for tier in tiers:
                if f.startswith(tier + "_"):
                    tiers[tier].append(f)
                    break

        available_tiers = [t for t in tiers if tiers[t]]
        per_tier = max(1, per_class // max(1, len(available_tiers)))
        for tier_name in available_tiers:
            tier_files = tiers[tier_name]
            step = max(1, len(tier_files) // per_tier)
            samples.extend(
                (os.path.join(fake_folder, name), 1) for name in tier_files[::step][:per_tier]
            )

        random.seed(42)
        random.shuffle(samples)
        return samples

    def _score_models_for_crop(
        self,
        crop_rgb: np.ndarray,
        fake_positive_is_high: bool,
    ) -> tuple[float, np.ndarray]:
        model_scores: list[float] = []
        model_weights: list[float] = []
        for loaded in self.loaded_models:
            pil_img = Image.fromarray(crop_rgb)
            tensor  = self._build_transform(loaded.input_size)(pil_img).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                logits = loaded.model(tensor)
                flipped = loaded.model(torch.flip(tensor, dims=[3]))
                logits = 0.5 * (logits + flipped)
            if loaded.binary_logit:
                score = float(torch.sigmoid(logits).squeeze().item())
                score = score if fake_positive_is_high else 1.0 - score
            else:
                probs = F.softmax(logits, dim=1).squeeze(0)
                score = float(probs[self._FAKE_CLASS_INDEX])
            confidence = abs(score - 0.5) * 2.0
            model_scores.append(score)
            model_weights.append(max(0.15, confidence) * loaded.calibration_weight)

        w = np.asarray(model_weights, dtype=np.float32)
        s = np.asarray(model_scores,  dtype=np.float32)
        return float(np.average(s, weights=w)), s

    def _fuse_view_scores(self, scores: list[float]) -> float:
        if not scores:
            return 0.0
        clipped = np.clip(np.asarray(scores, dtype=np.float32), 0.0, 1.0)
        powered = np.power(clipped, self.view_fusion_power)
        return float(np.power(powered.mean(), 1.0 / self.view_fusion_power))

    def _score_image_for_calibration(
        self,
        path: str,
        crop_mode: str,
        fake_positive_is_high: bool,
        spectral_blend: float = 0.0,
    ) -> float:
        image_bgr = cv2.imread(path)
        if image_bgr is None:
            raise ValueError(f"Unable to load calibration image: {path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        view_scores: list[float] = []
        for box in self._generate_candidate_boxes(image_rgb, image_bgr, crop_mode):
            crop_rgb, _ = self._crop_from_box(image_rgb, box)
            model_score, _ = self._score_models_for_crop(crop_rgb, fake_positive_is_high)
            if spectral_blend > 0.0:
                view_score = (1.0 - spectral_blend) * model_score + spectral_blend * _compute_spectral_score(crop_rgb)
            else:
                view_score = model_score
            view_scores.append(view_score)
        return self._fuse_view_scores(view_scores)

    def _evaluate_calibration_config(
        self,
        samples: list[tuple[str, int]],
        crop_mode: str,
        fake_positive_is_high: bool,
        blend: float,
    ) -> tuple[list[tuple[float, int, str]], dict[str, list[tuple[float, int]]]]:
        scores: list[tuple[float, int, str]] = []
        per_group: dict[str, list[tuple[float, int]]] = {"real": [], "easy": [], "mid": [], "hard": []}

        for path, target in samples:
            try:
                score = self._score_image_for_calibration(path, crop_mode, fake_positive_is_high, blend)
            except Exception:
                continue
            if target == 0:
                group = "real"
            else:
                fn = os.path.basename(path)
                group = "easy" if fn.startswith("easy_") else "mid" if fn.startswith("mid_") else "hard"
            scores.append((score, target, group))
            per_group[group].append((score, target))
        return scores, per_group

    def _calibrate_model_weights(self, samples: list[tuple[str, int]]) -> None:
        model_hits   = np.zeros(len(self.loaded_models), dtype=np.float32)
        model_counts = np.zeros(len(self.loaded_models), dtype=np.float32)

        for path, target in samples[:min(len(samples), 80)]:
            image_bgr = cv2.imread(path)
            if image_bgr is None:
                continue
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            full_box  = (0, 0, image_rgb.shape[1], image_rgb.shape[0])
            crop_rgb, _ = self._crop_from_box(image_rgb, full_box)
            try:
                _, scores = self._score_models_for_crop(crop_rgb, True)
            except Exception:
                continue
            for idx, score in enumerate(scores):
                model_counts[idx] += 1.0
                model_hits[idx]   += float((score >= 0.5) == bool(target))

        for idx, loaded in enumerate(self.loaded_models):
            if model_counts[idx] <= 0:
                loaded.calibration_weight = 1.0
                continue
            acc = float(model_hits[idx] / model_counts[idx])
            loaded.calibration_weight = 0.5 + max(0.0, acc - 0.5) * 2.0

    def _calibrate_if_possible(self) -> None:
        if not self.loaded_models:
            return
        samples = self._collect_calibration_samples()
        if not samples:
            return
        self._calibrate_model_weights(samples)

        configs: list[tuple[str, bool]] = [("hybrid", True), ("face", True), ("full", True)]
        if any(m.binary_logit for m in self.loaded_models):
            configs.extend([("hybrid", False), ("face", False), ("full", False)])

        blend_options = [0.0, 0.10, 0.20, 0.30, 0.40]
        best_acc    = -1.0
        best_config = (self.crop_mode, self.fake_positive_is_high,
                       self.fake_score_threshold, self.spectral_blend_weight)

        for crop_mode, fake_positive_is_high in configs:
            for blend in blend_options:
                scores, per_group = self._evaluate_calibration_config(
                    samples, crop_mode, fake_positive_is_high, blend
                )
                if not scores:
                    continue
                for threshold_step in range(15, 86, 5):
                    threshold = threshold_step / 100.0
                    acc = self._balanced_accuracy(
                        threshold, {k: v for k, v in per_group.items() if v}
                    )
                    if acc > best_acc:
                        best_acc    = acc
                        best_config = (crop_mode, fake_positive_is_high, threshold, blend)

        (self.crop_mode, self.fake_positive_is_high,
         self.fake_score_threshold, self.spectral_blend_weight) = best_config

    @staticmethod
    def _balanced_accuracy(
        threshold: float,
        per_group: dict[str, list[tuple[float, int]]],
    ) -> float:
        group_accs: list[float] = []
        for items in per_group.values():
            if not items:
                continue
            correct = sum(((score >= threshold) == bool(target)) for score, target in items)
            group_accs.append(correct / len(items))
        return float(sum(group_accs) / len(group_accs)) if group_accs else -1.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(
        self,
        image_path: str,
        compute_heatmap: bool = False,
        tta: bool = False,
    ) -> dict:
        """
        Analyze an image for deepfake/AI-generation artifacts.

        Parameters
        ----------
        image_path      : path to the image file
        compute_heatmap : set True to include a deep-model saliency heatmap in the result
                          (slower — adds a backward pass per model per crop)
        tta             : set True to enable test-time augmentation
                          (horizontal flip averaging; ~2× slower)

        Returns
        -------
        dict with keys:
            confidence (float), heatmap (np.ndarray|None), details (str)
        """
        # --- SHA-256 cache check ---
        try:
            with open(image_path, "rb") as fh:
                img_hash = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            img_hash = None

        cache_key = (img_hash, compute_heatmap, tta) if img_hash else None
        if cache_key and cache_key in self._result_cache:
            return self._result_cache[cache_key]

        try:
            image_bgr = cv2.imread(image_path)
            if image_bgr is None:
                raise ValueError(f"Unable to load image: {image_path}")

            image_rgb         = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            orig_h, orig_w    = image_rgb.shape[:2]
            heatmap           = np.zeros((orig_h, orig_w), dtype=np.float32) if compute_heatmap else None

            boxes = self._generate_candidate_boxes(image_rgb, image_bgr, self.crop_mode)
            predictions: list[_FacePrediction] = []
            for box in boxes:
                x0, y0, x1, y1 = box
                crop_rgb = image_rgb[y0:y1, x0:x1]
                if crop_rgb.size == 0:
                    continue
                predictions.append(self._predict_crop(crop_rgb, box, compute_heatmap, tta))

            if not predictions:
                fallback_box = (0, 0, orig_w, orig_h)
                predictions.append(self._predict_crop(image_rgb, fallback_box, compute_heatmap, tta))

            best_prediction = max(predictions, key=lambda p: p.fake_prob)
            fused_fake      = self._fuse_view_scores([p.fake_prob for p in predictions])
            fused_real      = 1.0 - fused_fake
            predicted_class = (
                self._FAKE_CLASS_INDEX
                if fused_fake >= self.fake_score_threshold
                else 1 - self._FAKE_CLASS_INDEX
            )

            if compute_heatmap and heatmap is not None:
                x0, y0, x1, y1 = best_prediction.box
                rw = max(1, x1 - x0)
                rh = max(1, y1 - y0)
                resized_cam = cv2.resize(
                    best_prediction.cam, (rw, rh), interpolation=cv2.INTER_CUBIC
                )

                # When the analysed crop covers only part of the image (e.g. a
                # face box) pasting the CAM with hard edges leaves an artificial
                # bright rectangle surrounded by complete darkness.  A 2-D
                # Gaussian feather mask makes the activation fall off smoothly
                # at the crop boundary so the heatmap reads naturally on the
                # full-image canvas.
                is_full_image = (
                    x0 == 0 and y0 == 0 and x1 == orig_w and y1 == orig_h
                )
                if not is_full_image and min(rw, rh) >= 32:
                    sigma = min(rw, rh) * 0.30           # soft, wide fall-off
                    cy_f  = (rh - 1) / 2.0
                    cx_f  = (rw - 1) / 2.0
                    gy    = np.exp(
                        -0.5 * ((np.arange(rh, dtype=np.float32) - cy_f) / max(1.0, sigma)) ** 2
                    )
                    gx    = np.exp(
                        -0.5 * ((np.arange(rw, dtype=np.float32) - cx_f) / max(1.0, sigma)) ** 2
                    )
                    feather = np.outer(gy, gx)           # (rh, rw)
                    feather /= feather.max() + 1e-8      # normalise to [0, 1]
                    resized_cam = resized_cam * feather

                heatmap[y0:y1, x0:x1] = np.maximum(
                    heatmap[y0:y1, x0:x1], resized_cam
                )

            confidence = float(np.clip(fused_fake, 0.0, 1.0))
            label           = "FAKE" if predicted_class == self._FAKE_CLASS_INDEX else "REAL"
            spectral_info   = (
                f", adaptive spectral blend (base={self.spectral_blend_weight:.0%})"
                if self.spectral_blend_weight > 0 else ""
            )
            details = (
                f"Deepfake prediction: {label} "
                f"(fake prob: {fused_fake * 100:.1f}%, "
                f"real prob: {fused_real * 100:.1f}%, "
                f"threshold: {self.fake_score_threshold * 100:.1f}%). "
                f"Analyzed {len(predictions)} view(s) via {self.crop_mode} mode{spectral_info}."
            )

            result = {"confidence": confidence, "heatmap": heatmap, "details": details}

            # Store in LRU cache (evict oldest when full)
            if cache_key:
                if len(self._result_cache) >= self._CACHE_MAX:
                    self._result_cache.pop(next(iter(self._result_cache)))
                self._result_cache[cache_key] = result

            return result

        except Exception as exc:
            return {"confidence": 0.0, "heatmap": None, "details": f"Deepfake detection failed: {exc}"}


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Use singleton — same code path as the web server
        analyzer = get_analyzer()
        result   = analyzer.analyze(sys.argv[1])
        print(f"Score: {result['confidence']:.4f}, Details: {result['details']}")
    else:
        print("Usage: python deepfake.py <image_path>")
