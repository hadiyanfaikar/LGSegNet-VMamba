import torch
from explainability.gradcam import SegmentationGradCAM


class SegmentationGradCAMPlusPlus(SegmentationGradCAM):
    """
    Grad-CAM++ for 2D semantic segmentation using higher-order gradient
    weighting (Chattopadhay et al., WACV 2018).
    """

    def _compute_weights(self, grads: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:
        grads_sq = grads.pow(2)
        grads_cu = grads.pow(3)
        sum_acts = acts.sum(dim=(2, 3), keepdim=True)
        alpha_denom = torch.clamp(2.0 * grads_sq + sum_acts * grads_cu, min=1e-7)
        alpha = grads_sq / alpha_denom
        positive_grads = torch.relu(grads)
        weights = (alpha * positive_grads).sum(dim=(2, 3), keepdim=True)
        return weights
