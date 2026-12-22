import numpy as np
import torch
import torch.nn as nn


class SegmentationIntegratedGradients:
    """Integrated Gradients attribution for 2D segmentation targets."""

    def __init__(self, model: nn.Module, steps: int = 16) -> None:
        self.model = model
        self.steps = steps

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int = 0,
    ) -> np.ndarray:
        self.model.eval()
        baseline = torch.zeros_like(input_tensor)
        scaled_inputs = [
            baseline + (float(i) / self.steps) * (input_tensor - baseline)
            for i in range(1, self.steps + 1)
        ]

        total_grads = torch.zeros_like(input_tensor)
        for scaled in scaled_inputs:
            scaled = scaled.detach().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(scaled)
            score = logits[:, target_class].sum()
            score.backward()
            total_grads += scaled.grad.detach()

        avg_grads = total_grads / float(self.steps)
        ig = ((input_tensor - baseline) * avg_grads).abs().mean(dim=1).squeeze().cpu().numpy()
        imax = float(ig.max())
        if imax > 1e-8:
            ig = ig / imax
        return ig.astype(np.float32)
