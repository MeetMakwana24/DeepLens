"""
attention_rollout.py
====================
Attention Rollout visualization for ViT-based deepfake models.

Algorithm:  "Quantifying Attention Flow in Transformers"
            Abnar & Zuidema, 2020.  arXiv:2005.00928

How it works
------------
Standard Grad-CAM cannot capture long-range dependencies in transformer
architectures.  Attention Rollout instead:

  1. Extracts the per-head attention matrices A_0 … A_{L-1} from every
     transformer block using forward hooks (no model modification needed).

  2. Averages across heads and adds the residual connection:
        A_l' = (A_l + I) / row_sum

  3. Chains ("rolls out") the matrices across all layers:
        R = A_{L-1}' @ A_{L-2}' @ ... @ A_0'

  4. Reads the [CLS -> patch] row of R.  This directly answers:
        "Which input patches did the model attend to most when making its
         classification decision?"

  5. Reshapes to the spatial grid (24x24 for ViT-Small-384) and bilinearly
     upsamples to the original image size.

The result is a spatially meaningful heatmap that highlights faces, earlobes,
eye reflections, or boundary artifacts that drove the "Fake" prediction.

Interfaces
----------
Class:  AttentionRollout  -- core rollout with forward hooks
Helper: overlay_heatmap   -- blend attention map over a PIL image
Helper: make_report_panel -- 4-panel matplotlib figure for research reports

Usage
-----
  from src.forensics.attention_rollout import AttentionRollout, overlay_heatmap

  rollout  = AttentionRollout(vit.blocks, head_fusion='mean', discard_ratio=0.9)
  heatmap  = rollout.run(forward_fn, image_tensor)   # (H, W) float32 [0, 1]
  vis      = overlay_heatmap(pil_image, heatmap)     # PIL Image
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Core rollout algorithm
# ---------------------------------------------------------------------------

class AttentionRollout:
    """
    Computes Attention Rollout heatmaps for timm-based ViT models.

    Parameters
    ----------
    vit_blocks : iterable of nn.Module
        The transformer blocks to hook.  Each block must have a `.attn`
        submodule with `.num_heads`, `.head_dim` (or inferrable), and `.qkv`.
    head_fusion : str
        How to merge multi-head attention maps.
        'mean' (default) | 'max' | 'min'
    discard_ratio : float
        Fraction of the attention weight distribution treated as noise
        and zeroed out before accumulating.  0.9 keeps only the top 10 %,
        producing much sharper and more informative heatmaps than 0.0.
    """

    def __init__(
        self,
        vit_blocks,
        head_fusion: str = "mean",
        discard_ratio: float = 0.9,
    ):
        self.vit_blocks    = list(vit_blocks)
        self.head_fusion   = head_fusion
        self.discard_ratio = discard_ratio

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
    ) -> np.ndarray:
        """
        Execute the model with hooks active, then compute rollout.

        Parameters
        ----------
        forward_fn : callable
            A callable that accepts `x` and runs the model forward pass.
            The return value is ignored; only the hooked attention maps matter.
        x : torch.Tensor  (1, 3, H, W)
            Preprocessed single-image tensor.

        Returns
        -------
        heatmap : np.ndarray  (H, W)  float32 in [0, 1]
        """
        attn_maps: List[torch.Tensor] = []
        hooks = self._register_hooks(attn_maps)
        try:
            with torch.no_grad():
                forward_fn(x)
        finally:
            for h in hooks:
                h.remove()

        if not attn_maps:
            H, W = x.shape[2], x.shape[3]
            return np.zeros((H, W), dtype=np.float32)

        return self._rollout_to_image(attn_maps, x.shape[2], x.shape[3])

    # Compatible alias used by the _AttentionRolloutCAM wrapper
    def __call__(
        self,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
    ) -> np.ndarray:
        return self.run(forward_fn, x)

    # ------------------------------------------------------------------
    # Hook registration
    # ------------------------------------------------------------------

    def _register_hooks(self, storage: list) -> list:
        """
        For each block, register a forward hook on block.attn that
        recomputes Q and K from the QKV projection and stores the
        softmax attention matrix.

        This approach works regardless of whether the model uses
        fused (flash) attention or manual attention.
        """
        hooks = []
        for block in self.vit_blocks:
            attn_module = block.attn

            def make_hook(attn_mod, store):
                def _hook(module, inp, output):
                    x_in = inp[0]                       # (B, N, C)
                    B, N, C = x_in.shape
                    nh  = attn_mod.num_heads
                    hd  = getattr(attn_mod, "head_dim", C // nh)
                    scale = hd ** -0.5

                    with torch.no_grad():
                        qkv = attn_mod.qkv(x_in)       # (B, N, 3*C)
                        qkv = qkv.reshape(B, N, 3, nh, hd).permute(2, 0, 3, 1, 4)
                        q, k = qkv[0], qkv[1]          # (B, nh, N, hd)
                        attn = (q * scale) @ k.transpose(-2, -1)  # (B, nh, N, N)
                        attn = attn.softmax(dim=-1)
                    store.append(attn.detach().cpu())

                return _hook

            h = attn_module.register_forward_hook(make_hook(attn_module, storage))
            hooks.append(h)
        return hooks

    # ------------------------------------------------------------------
    # Rollout computation
    # ------------------------------------------------------------------

    def _rollout_to_image(
        self,
        attn_maps: List[torch.Tensor],   # list of (1, nh, N+1, N+1)
        img_h: int,
        img_w: int,
    ) -> np.ndarray:
        """Run the rollout algorithm and upsample the result to (img_h, img_w)."""
        N1 = attn_maps[0].shape[-1]     # num_tokens + 1  (includes CLS)
        result = torch.eye(N1)           # start as identity

        for attn in attn_maps:
            attn = attn[0]              # (num_heads, N+1, N+1)

            # Fuse heads
            if self.head_fusion == "mean":
                fused = attn.mean(dim=0)
            elif self.head_fusion == "max":
                fused = attn.max(dim=0).values
            else:  # 'min'
                fused = attn.min(dim=0).values

            # Discard low-attention noise (keeps top 1 - discard_ratio fraction)
            if self.discard_ratio > 0.0:
                flat = fused.flatten()
                k    = int(self.discard_ratio * flat.numel())
                if k < flat.numel():
                    thresh = flat.kthvalue(k + 1).values  # kthvalue is 1-indexed
                    fused  = torch.where(fused >= thresh, fused, torch.zeros_like(fused))

            # Residual connection + row normalization
            fused  = fused + torch.eye(N1)
            row_sum = fused.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            fused  = fused / row_sum

            # Accumulate
            result = fused @ result

        # CLS token row → sparse [num_patches] attention
        cls_attn   = result[0, 1:]          # (num_patches,)
        num_patches = cls_attn.shape[0]
        grid_size  = int(round(math.sqrt(num_patches)))

        # Normalize to [0, 1]
        mn, mx = cls_attn.min(), cls_attn.max()
        cls_attn = (cls_attn - mn) / (mx - mn + 1e-8)

        # Reshape to spatial grid and upsample to image size
        mask = cls_attn.reshape(grid_size, grid_size).numpy().astype(np.float32)
        mask = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
        mask = np.clip(mask, 0.0, 1.0)
        return mask


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def overlay_heatmap(
    image: "PIL.Image.Image",
    heatmap: np.ndarray,
    alpha: float = 0.55,
    colormap: int = cv2.COLORMAP_JET,
) -> "PIL.Image.Image":
    """
    Blend an attention heatmap over a PIL image.

    Parameters
    ----------
    image   : PIL.Image in RGB
    heatmap : np.ndarray (H, W) float32 [0, 1]
    alpha   : heatmap opacity (0 = invisible, 1 = fully opaque)
    colormap: OpenCV colormap constant (default: COLORMAP_JET)

    Returns
    -------
    PIL.Image RGB
    """
    from PIL import Image as PILImage

    img_np = np.array(image.convert("RGB"), dtype=np.uint8)
    if img_np.shape[:2] != heatmap.shape[:2]:
        heatmap = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]),
                             interpolation=cv2.INTER_CUBIC)

    # Map [0,1] float to uint8 and apply colormap
    hm_uint8   = (heatmap * 255).astype(np.uint8)
    hm_colored = cv2.applyColorMap(hm_uint8, colormap)          # BGR
    hm_colored = cv2.cvtColor(hm_colored, cv2.COLOR_BGR2RGB)    # RGB

    blended = cv2.addWeighted(img_np, 1.0 - alpha, hm_colored, alpha, 0)
    return PILImage.fromarray(blended)


def make_report_panel(
    image: "PIL.Image.Image",
    heatmap: np.ndarray,
    title: str = "Attention Rollout",
    confidence: Optional[float] = None,
    save_path: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """
    Create a 4-panel research-quality visualization panel:

      [Original] [Attention Map] [Overlay] [Score bar]

    Parameters
    ----------
    image       : PIL.Image (original, any size)
    heatmap     : np.ndarray (H, W) float32 [0, 1]
    title       : figure suptitle
    confidence  : optional fake confidence score 0..1
    save_path   : if given, save figure to this path (PNG / PDF)

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from matplotlib.patches import FancyBboxPatch
    from PIL import Image as PILImage

    img_rgb = np.array(image.convert("RGB"))

    # -- Panels ----------------------------------------------------------------
    fig = plt.figure(figsize=(18, 5.5), facecolor="#0d1117")
    fig.suptitle(title, color="white", fontsize=16, fontweight="bold", y=0.97)

    axes = fig.subplots(1, 4, gridspec_kw={"width_ratios": [1, 1, 1, 0.35]})
    for ax in axes:
        ax.set_facecolor("#0d1117")
        ax.axis("off")

    # Panel 1: Original
    axes[0].imshow(img_rgb)
    axes[0].set_title("Original Image", color="#c9d1d9", fontsize=11, pad=6)

    # Panel 2: Raw attention heatmap (jet colormap)
    hm_display = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]),
                             interpolation=cv2.INTER_CUBIC)
    im = axes[1].imshow(hm_display, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Attention Rollout", color="#c9d1d9", fontsize=11, pad=6)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04,
                 label="Attention weight")

    # Panel 3: Overlay
    overlay_pil = overlay_heatmap(image, heatmap, alpha=0.55)
    axes[2].imshow(np.array(overlay_pil))
    axes[2].set_title("Attention + Image Overlay", color="#c9d1d9", fontsize=11, pad=6)

    # Panel 4: Confidence gauge (if provided)
    ax_gauge = axes[3]
    if confidence is not None:
        _draw_confidence_gauge(ax_gauge, confidence)
    else:
        ax_gauge.text(0.5, 0.5, "N/A", ha="center", va="center",
                      fontsize=18, color="#8b949e", transform=ax_gauge.transAxes)

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    return fig


def _draw_confidence_gauge(ax, confidence: float) -> None:
    """Draw a vertical bar gauge showing fake confidence."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    import matplotlib.colors as mcolors

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background bar
    ax.add_patch(FancyBboxPatch((0.3, 0.1), 0.4, 0.8,
                                boxstyle="round,pad=0.02",
                                facecolor="#21262d", edgecolor="#30363d", lw=1.5))

    # Colored fill
    fill_h   = 0.8 * confidence
    fill_col = _confidence_color(confidence)
    ax.add_patch(FancyBboxPatch((0.3, 0.1), 0.4, fill_h,
                                boxstyle="round,pad=0.02",
                                facecolor=fill_col, edgecolor="none"))

    label  = "FAKE" if confidence >= 0.5 else "REAL"
    col    = "#ff6b6b" if confidence >= 0.5 else "#51cf66"
    ax.text(0.5, 0.92, f"{label}", ha="center", va="center",
            fontsize=13, fontweight="bold", color=col,
            transform=ax.transAxes)
    ax.text(0.5, 0.04, f"{confidence*100:.1f}%", ha="center", va="center",
            fontsize=11, color="#c9d1d9", transform=ax.transAxes)
    ax.set_title("Confidence", color="#c9d1d9", fontsize=11, pad=6)


def _confidence_color(c: float) -> str:
    """Return a hex color transitioning green -> yellow -> red."""
    if c < 0.5:
        r = int(255 * (2 * c))
        return f"#{r:02x}cf{0x66:02x}"   # green -> yellow
    else:
        g = int(0xcf * 2 * (1 - c))
        return f"#ff{g:02x}6b"            # yellow -> red
