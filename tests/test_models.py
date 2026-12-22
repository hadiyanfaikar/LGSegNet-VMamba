import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.lgsegnet import LGSegNet
from models.vmamba_block import VMambaStage
from models.lgsegnet_vmamba import LGSegNetVMamba


def test_lgsegnet_forward_and_params():
    model = LGSegNet(in_channels=4, num_classes=3)
    x = torch.randn(2, 4, 128, 128)
    y = model(x)
    assert y.shape == (2, 3, 128, 128)
    params = model.count_params()
    assert params["trainable"] > 0


def test_vmamba_stage_forward():
    stage = VMambaStage(in_channels=128, hidden_dim=128, depth=1, expand=1.5, bidirectional=True)
    x = torch.randn(2, 128, 16, 16)
    y = stage(x)
    assert y.shape == x.shape


@pytest.mark.parametrize("strategy", ["bottleneck", "replace_fusion", "post_fusion", "encoder_stages"])
@pytest.mark.parametrize("attention", ["none", "cbam", "attention_gate", "cbam_attention_gate"])
def test_hybrid_variants(strategy, attention):
    model = LGSegNetVMamba(
        in_channels=4,
        num_classes=3,
        vmamba_enabled=True,
        integration_strategy=strategy,
        vmamba_depth=1,
        vmamba_hidden_dim=256,
        vmamba_expand=1.5,
        attention_type=attention,
    )
    x = torch.randn(1, 4, 128, 128)
    y = model(x)
    assert y.shape == (1, 3, 128, 128)
