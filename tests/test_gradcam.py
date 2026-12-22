import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.lgsegnet import LGSegNet
from models.lgsegnet_vmamba import LGSegNetVMamba
from explainability.gradcam import SegmentationGradCAM
from explainability.gradcam_plus import SegmentationGradCAMPlusPlus


def test_gradcam_and_gradcam_pp():
    for model in (LGSegNet(), LGSegNetVMamba(vmamba_depth=1, vmamba_hidden_dim=256, vmamba_expand=1.5)):
        x = torch.randn(1, 4, 128, 128)
        cam = SegmentationGradCAM(model)
        cam_pp = SegmentationGradCAMPlusPlus(model)
        for cls_idx in range(3):
            m1, logits = cam.generate(x, target_class=cls_idx)
            m2, _ = cam_pp.generate(x, target_class=cls_idx)
            assert m1.shape == (128, 128)
            assert m2.shape == (128, 128)
            assert logits.shape == (1, 3, 128, 128)
        cam.remove_hooks()
        cam_pp.remove_hooks()
