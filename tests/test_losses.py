import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from losses.segmentation_losses import build_loss


@pytest.mark.parametrize(
    "loss_name",
    ["dice", "bce", "focal", "dice_ce", "dice_focal", "generalized_dice", "tversky", "focal_tversky"],
)
def test_all_losses_backward(loss_name):
    logits = torch.randn(2, 3, 64, 64, requires_grad=True)
    targets = torch.randint(0, 2, (2, 3, 64, 64)).float()
    criterion = build_loss({"loss": {"name": loss_name}, "data": {"multi_label": True}})
    loss = criterion(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
