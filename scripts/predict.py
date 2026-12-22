import argparse
import os
import sys
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.device import get_device
from datasets.preprocessing import load_nifti_volume, normalize_mri
from models.lgsegnet_vmamba import build_model
from training.checkpoint import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MRI segmentation prediction")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--input", type=str, required=True, help="Path to .nii/.nii.gz or .npy MRI input")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Fallback YAML config")
    parser.add_argument("--output", type=str, default="outputs/predictions/pred.png", help="Output visualization path")
    args = parser.parse_args()

    device = get_device(prefer_gpu=True)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config")
    if cfg is None:
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)

    model = build_model(cfg).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    if args.input.endswith(".npy"):
        arr = np.load(args.input).astype(np.float32)
    else:
        vol = normalize_mri(load_nifti_volume(args.input), method="zscore")
        mid = vol.shape[2] // 2 if vol.ndim == 3 else 0
        sl = vol[:, :, mid] if vol.ndim == 3 else vol
        in_ch = cfg.get("model", {}).get("in_channels", 4)
        arr = np.stack([sl] * in_ch, axis=0)

    img_size = tuple(cfg.get("data", {}).get("image_size", [224, 224]))
    tensor = torch.from_numpy(arr).unsqueeze(0).to(device)
    if tensor.shape[2:] != img_size:
        tensor = torch.nn.functional.interpolate(tensor, size=img_size, mode="bilinear", align_corners=False)

    with torch.no_grad():
        probs = torch.sigmoid(model(tensor)).squeeze(0).cpu().numpy()
    pred_mask = (probs >= 0.5).astype(np.float32)

    parent = os.path.dirname(args.output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    np.save(args.output.replace(".png", ".npy"), pred_mask)
    mri_np = tensor.squeeze(0).cpu().numpy()
    bg = mri_np[0] if mri_np.ndim == 3 else mri_np
    pr_vis = pred_mask[0] if pred_mask.ndim == 3 else pred_mask

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(bg, cmap="gray")
    axes[0].set_title("MRI Input")
    axes[0].axis("off")
    axes[1].imshow(bg, cmap="gray")
    axes[1].imshow(np.ma.masked_where(pr_vis < 0.5, pr_vis), cmap="Reds", alpha=0.55)
    axes[1].set_title("Prediction (WT)")
    axes[1].axis("off")
    plt.tight_layout()
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved prediction to {args.output}")


if __name__ == "__main__":
    main()
