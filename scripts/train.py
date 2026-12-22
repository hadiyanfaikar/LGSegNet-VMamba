import argparse
import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.seed import set_seed
from utils.device import get_device
from datasets.dataset import build_dataloaders
from models.lgsegnet_vmamba import build_model
from losses.segmentation_losses import build_loss
from training.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LGSegNet or LGSegNet-VMamba")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic dataset for testing")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("experiment", {}).get("seed", 42))
    device = get_device(prefer_gpu=True)
    loaders = build_dataloaders(cfg, force_synthetic=args.synthetic)
    model = build_model(cfg)
    criterion = build_loss(cfg)

    trainer = Trainer(model, criterion, cfg, device=device)
    if args.resume:
        trainer.resume(args.resume)

    res = trainer.fit(loaders["train"], loaders["val"], epochs=args.epochs)
    print(f"Training finished. Best Val Dice: {res['best_val_dice']:.4f}")
    print(f"Best Checkpoint: {res['best_checkpoint']}")


if __name__ == "__main__":
    main()
