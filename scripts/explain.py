import argparse
import os
import sys
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.device import get_device
from datasets.dataset import build_dataloaders
from models.lgsegnet_vmamba import build_model
from training.checkpoint import load_checkpoint
from explainability.gradcam import SegmentationGradCAM, save_xai_panel
from explainability.gradcam_plus import SegmentationGradCAMPlusPlus


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM / Grad-CAM++ explanations")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Fallback config")
    parser.add_argument("--method", type=str, default="gradcam++", choices=["gradcam", "gradcam++"], help="XAI method")
    parser.add_argument("--layer", type=str, default="decoder.reduce4", help="Target layer name")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic sample if no dataset")
    args = parser.parse_args()

    device = get_device(prefer_gpu=True)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config")
    if cfg is None:
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)

    model = build_model(cfg).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)

    loaders = build_dataloaders(cfg, force_synthetic=args.synthetic)
    batch = next(iter(loaders["val"]))
    img = batch["image"][:1].to(device)
    gt = batch["mask"][0].numpy()
    pid = batch["patient_id"][0]

    cam_engine = SegmentationGradCAM(model, layer_name=args.layer)
    campp_engine = SegmentationGradCAMPlusPlus(model, layer_name=args.layer)

    exp_name = cfg.get("experiment", {}).get("name", "exp")
    out_dir = os.path.join(cfg.get("experiment", {}).get("output_dir", "outputs"), "gradcam", exp_name, str(pid))
    os.makedirs(out_dir, exist_ok=True)

    regions = ["WT", "TC", "ET"]
    for idx, region in enumerate(regions[: cfg.get("model", {}).get("num_classes", 3)]):
        gcam_map, logits = cam_engine.generate(img, target_class=idx)
        gcampp_map, _ = campp_engine.generate(img, target_class=idx)
        pred = (torch.sigmoid(logits)[0, idx].cpu().numpy() >= 0.5).astype(np.float32)
        save_path = os.path.join(out_dir, f"{region}_{args.method.replace('+', 'p')}.png")
        save_xai_panel(
            img[0].detach().cpu().numpy(),
            gt[idx],
            pred,
            gcam_map,
            gcampp_map,
            save_path,
            region_name=region,
        )
        print(f"Saved XAI panel: {save_path}")

    cam_engine.remove_hooks()
    campp_engine.remove_hooks()


if __name__ == "__main__":
    main()
