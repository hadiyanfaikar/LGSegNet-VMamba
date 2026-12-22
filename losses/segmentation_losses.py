from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_probs_and_targets(
    logits: torch.Tensor,
    targets: torch.Tensor,
    multi_label: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if multi_label:
        probs = torch.sigmoid(logits)
        targets_f = targets.float()
    else:
        num_classes = logits.shape[1]
        probs = torch.softmax(logits, dim=1)
        if targets.ndim == logits.ndim - 1:
            targets_f = F.one_hot(targets.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
        else:
            targets_f = targets.float()
    return probs, targets_f


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-5, multi_label: bool = True) -> None:
        super().__init__()
        self.smooth = smooth
        self.multi_label = multi_label

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs, targets_f = _to_probs_and_targets(logits, targets, self.multi_label)
        dims = (0, 2, 3) if probs.ndim == 4 else (0, 2, 3, 4)
        intersection = torch.sum(probs * targets_f, dim=dims)
        union = torch.sum(probs, dim=dims) + torch.sum(targets_f, dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class GeneralizedDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-5, multi_label: bool = True) -> None:
        super().__init__()
        self.smooth = smooth
        self.multi_label = multi_label

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs, targets_f = _to_probs_and_targets(logits, targets, self.multi_label)
        dims = (0, 2, 3) if probs.ndim == 4 else (0, 2, 3, 4)
        w = 1.0 / (torch.sum(targets_f, dim=dims) ** 2 + self.smooth)
        intersection = torch.sum(probs * targets_f, dim=dims)
        union = torch.sum(probs + targets_f, dim=dims)
        gdl = 1.0 - (2.0 * torch.sum(w * intersection) + self.smooth) / (torch.sum(w * union) + self.smooth)
        return gdl


class BCELoss(nn.Module):
    def __init__(self, multi_label: bool = True) -> None:
        super().__init__()
        self.multi_label = multi_label

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.multi_label:
            return F.binary_cross_entropy_with_logits(logits, targets.float())
        if targets.ndim == logits.ndim:
            targets = targets.argmax(dim=1)
        return F.cross_entropy(logits, targets.long())


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, multi_label: bool = True) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.multi_label = multi_label

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.multi_label:
            targets_f = targets.float()
            bce = F.binary_cross_entropy_with_logits(logits, targets_f, reduction="none")
            pt = torch.exp(-bce)
            alpha_t = self.alpha * targets_f + (1.0 - self.alpha) * (1.0 - targets_f)
            focal = alpha_t * ((1.0 - pt) ** self.gamma) * bce
            return focal.mean()
        if targets.ndim == logits.ndim:
            targets = targets.argmax(dim=1)
        ce = F.cross_entropy(logits, targets.long(), reduction="none")
        pt = torch.exp(-ce)
        return (self.alpha * ((1.0 - pt) ** self.gamma) * ce).mean()


class TverskyLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.7,
        beta: float = 0.3,
        smooth: float = 1e-5,
        multi_label: bool = True,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.multi_label = multi_label

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs, targets_f = _to_probs_and_targets(logits, targets, self.multi_label)
        dims = (0, 2, 3) if probs.ndim == 4 else (0, 2, 3, 4)
        tp = torch.sum(probs * targets_f, dim=dims)
        fp = torch.sum(probs * (1.0 - targets_f), dim=dims)
        fn = torch.sum((1.0 - probs) * targets_f, dim=dims)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return 1.0 - tversky.mean()


class FocalTverskyLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.7,
        beta: float = 0.3,
        gamma: float = 0.75,
        smooth: float = 1e-5,
        multi_label: bool = True,
    ) -> None:
        super().__init__()
        self.tversky = TverskyLoss(alpha=alpha, beta=beta, smooth=smooth, multi_label=multi_label)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.tversky(logits, targets) ** self.gamma


class CombinedLoss(nn.Module):
    def __init__(self, loss_a: nn.Module, loss_b: nn.Module, w_a: float = 0.5, w_b: float = 0.5) -> None:
        super().__init__()
        self.loss_a = loss_a
        self.loss_b = loss_b
        self.w_a = w_a
        self.w_b = w_b

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.w_a * self.loss_a(logits, targets) + self.w_b * self.loss_b(logits, targets)


def build_loss(cfg: Dict[str, Any], multi_label: Optional[bool] = None) -> nn.Module:
    """Build segmentation loss from config dictionary."""
    lcfg = cfg.get("loss", cfg)
    if multi_label is None:
        multi_label = cfg.get("data", {}).get("multi_label", True)

    name = lcfg.get("name", "dice_focal").lower()
    if name == "dice":
        return DiceLoss(multi_label=multi_label)
    if name == "bce":
        return BCELoss(multi_label=multi_label)
    if name == "focal":
        return FocalLoss(
            alpha=lcfg.get("focal_alpha", 0.25),
            gamma=lcfg.get("focal_gamma", 2.0),
            multi_label=multi_label,
        )
    if name == "dice_ce":
        return CombinedLoss(
            DiceLoss(multi_label=multi_label),
            BCELoss(multi_label=multi_label),
            w_a=lcfg.get("dice_weight", 0.5),
            w_b=lcfg.get("ce_weight", 0.5),
        )
    if name == "dice_focal":
        return CombinedLoss(
            DiceLoss(multi_label=multi_label),
            FocalLoss(
                alpha=lcfg.get("focal_alpha", 0.25),
                gamma=lcfg.get("focal_gamma", 2.0),
                multi_label=multi_label,
            ),
            w_a=lcfg.get("dice_weight", 0.7),
            w_b=lcfg.get("focal_weight", 0.3),
        )
    if name == "generalized_dice":
        return GeneralizedDiceLoss(multi_label=multi_label)
    if name == "tversky":
        return TverskyLoss(
            alpha=lcfg.get("tversky_alpha", 0.7),
            beta=lcfg.get("tversky_beta", 0.3),
            multi_label=multi_label,
        )
    if name == "focal_tversky":
        return FocalTverskyLoss(
            alpha=lcfg.get("tversky_alpha", 0.7),
            beta=lcfg.get("tversky_beta", 0.3),
            gamma=lcfg.get("focal_gamma", 0.75),
            multi_label=multi_label,
        )
    raise ValueError(f"Unsupported loss name: {name}")
