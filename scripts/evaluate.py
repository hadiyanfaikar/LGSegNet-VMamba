import argparse
import json
import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.device import get_device
from datasets.dataset import build_dataloaders
from models.lgsegnet_vmamba import build_model
from training.checkpoint import load_checkpoint
from evaluation.evaluator import evaluate_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained segmentation model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Fallback YAML config")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Dataset split")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic dataset")
    args = parser.parse_args()

    device = get_device(prefer_gpu=True)
    import torch
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config")
    if cfg is None:
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)

    model = build_model(cfg).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    loaders = build_dataloaders(cfg, force_synthetic=args.synthetic)

    results = evaluate_model(
        model,
        loaders[args.split],
        device=device,
        multi_label=cfg.get("data", {}).get("multi_label", True),
        compute_surface=True,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
