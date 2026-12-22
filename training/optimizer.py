from typing import Dict, Any
import torch
import torch.nn as nn


def build_optimizer(model: nn.Module, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    """Create optimizer (Adam, AdamW, or SGD) from training config."""
    tcfg = cfg.get("training", cfg)
    name = tcfg.get("optimizer", "adamw").lower()
    lr = float(tcfg.get("learning_rate", 1e-4))
    wd = float(tcfg.get("weight_decay", 1e-4))

    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer: {name}")
