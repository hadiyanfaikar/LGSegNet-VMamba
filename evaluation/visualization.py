import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_segmentation_panel(
    mri_slice: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    save_path: str,
    title: str = "MRI Segmentation Result",
) -> None:
    """Save a 3-panel comparison: MRI input, Ground Truth overlay, Prediction overlay."""
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    bg = mri_slice[0] if mri_slice.ndim == 3 else mri_slice

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(bg, cmap="gray")
    axes[0].set_title("MRI (Channel 0)")
    axes[0].axis("off")

    axes[1].imshow(bg, cmap="gray")
    gt_vis = gt_mask[0] if gt_mask.ndim == 3 else gt_mask
    axes[1].imshow(np.ma.masked_where(gt_vis < 0.5, gt_vis), cmap="Greens", alpha=0.55)
    axes[1].set_title("Ground Truth (WT)")
    axes[1].axis("off")

    axes[2].imshow(bg, cmap="gray")
    pr_vis = pred_mask[0] if pred_mask.ndim == 3 else pred_mask
    axes[2].imshow(np.ma.masked_where(pr_vis < 0.5, pr_vis), cmap="Reds", alpha=0.55)
    axes[2].set_title("Prediction (WT)")
    axes[2].axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
