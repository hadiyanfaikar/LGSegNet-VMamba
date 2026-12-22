import os
from typing import Optional, Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def resolve_target_layer(model: nn.Module, layer_name: str = "bottleneck") -> nn.Module:
    """Resolve a named target layer for Grad-CAM / Grad-CAM++."""
    named = dict(model.named_modules())
    if layer_name in named:
        return named[layer_name]

    candidates = [
        "decoder.reduce4",
        "decoder.fuse3",
        "bottleneck_attn",
        "context",
        "encoder.stage3",
    ]
    for cand in candidates:
        if cand in named:
            return named[cand]

    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if conv_layers:
        return conv_layers[-2] if len(conv_layers) > 1 else conv_layers[-1]
    raise ValueError(f"Could not resolve target layer '{layer_name}' in model.")


class SegmentationGradCAM:
    """
    Grad-CAM for 2D semantic segmentation.
    Computes gradients w.r.t. the summed logit score of the selected tumor region
    (0: WT, 1: TC, 2: ET).
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None, layer_name: str = "bottleneck") -> None:
        self.model = model
        self.target_layer = target_layer or resolve_target_layer(model, layer_name)
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            self.target_layer.register_forward_hook(self._forward_hook),
            self.target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, module: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        self.activations = out.detach()

    def _backward_hook(self, module: nn.Module, grad_in: Tuple[torch.Tensor, ...], grad_out: Tuple[torch.Tensor, ...]) -> None:
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _compute_weights(self, grads: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:
        return grads.mean(dim=(2, 3), keepdim=True)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int = 0,
    ) -> Tuple[np.ndarray, torch.Tensor]:
        """Generate normalized [0, 1] CAM heatmap of shape (H, W) and model logits."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        inp = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(inp)

        # Class-specific segmentation score
        prob = torch.sigmoid(logits[:, target_class])
        score = (logits[:, target_class] * (prob > 0.5).float().detach()).sum()
        if score.abs().item() < 1e-6:
            score = logits[:, target_class].sum()
        score.backward()

        acts = self.activations
        grads = self.gradients
        if acts is None or grads is None:
            raise RuntimeError("Target layer hooks did not capture activations/gradients.")

        weights = self._compute_weights(grads, acts)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()
        cmin, cmax = float(cam_np.min()), float(cam_np.max())
        if cmax - cmin > 1e-8:
            cam_np = (cam_np - cmin) / (cmax - cmin)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np.astype(np.float32), logits.detach()


def save_xai_panel(
    mri_slice: np.ndarray,
    gt_mask: Optional[np.ndarray],
    pred_mask: np.ndarray,
    gradcam_map: np.ndarray,
    gradcam_pp_map: np.ndarray,
    save_path: str,
    region_name: str = "WT",
) -> None:
    """
    Save the 6 required XAI outputs:
    1. Original MRI, 2. Ground Truth Mask, 3. Predicted Mask,
    4. Grad-CAM Heatmap, 5. Grad-CAM++ Heatmap, 6. MRI with Grad-CAM++ Overlay.
    """
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    bg = mri_slice[0] if mri_slice.ndim == 3 else mri_slice

    fig, axes = plt.subplots(1, 6, figsize=(20, 3.5))
    axes[0].imshow(bg, cmap="gray")
    axes[0].set_title("1. Original MRI")

    axes[1].imshow(bg, cmap="gray")
    if gt_mask is not None:
        axes[1].imshow(np.ma.masked_where(gt_mask < 0.5, gt_mask), cmap="Greens", alpha=0.6)
    axes[1].set_title(f"2. GT ({region_name})")

    axes[2].imshow(bg, cmap="gray")
    axes[2].imshow(np.ma.masked_where(pred_mask < 0.5, pred_mask), cmap="Reds", alpha=0.6)
    axes[2].set_title(f"3. Pred ({region_name})")

    axes[3].imshow(gradcam_map, cmap="jet")
    axes[3].set_title("4. Grad-CAM")

    axes[4].imshow(gradcam_pp_map, cmap="jet")
    axes[4].set_title("5. Grad-CAM++")

    axes[5].imshow(bg, cmap="gray")
    axes[5].imshow(gradcam_pp_map, cmap="jet", alpha=0.45)
    axes[5].set_title("6. MRI + Overlay")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
