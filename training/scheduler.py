import math
from typing import Dict, Any, Optional
import torch


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: Dict[str, Any],
    steps_per_epoch: int = 1,
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    """Create learning rate scheduler from training config."""
    tcfg = cfg.get("training", cfg)
    name = tcfg.get("scheduler", "cosine").lower()
    epochs = max(1, int(tcfg.get("epochs", 100)))

    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
        )
    if name == "onecycle":
        max_lr = float(tcfg.get("learning_rate", 1e-4)) * 10.0
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lr, epochs=epochs, steps_per_epoch=max(1, steps_per_epoch)
        )
    if name == "cosine_warmup":
        warmup_epochs = max(1, int(tcfg.get("warmup_epochs", 5)))

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            progress = float(epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
            return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    if name in ("none", ""):
        return None
    raise ValueError(f"Unsupported scheduler: {name}")
