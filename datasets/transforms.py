from typing import Tuple
import numpy as np
import torch
import torch.nn.functional as F


class SegmentationTransform:
    """Deterministic resize + optional random flips/rotations for 2D/2.5D MRI."""

    def __init__(self, image_size: Tuple[int, int] = (224, 224), augment: bool = False) -> None:
        self.image_size = tuple(image_size)
        self.augment = augment

    def __call__(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_t = torch.from_numpy(image.astype(np.float32))
        msk_t = torch.from_numpy(mask.astype(np.float32))

        if img_t.ndim == 2:
            img_t = img_t.unsqueeze(0)
        if msk_t.ndim == 2:
            msk_t = msk_t.unsqueeze(0)

        if img_t.shape[-2:] != self.image_size:
            img_t = F.interpolate(
                img_t.unsqueeze(0), size=self.image_size, mode="bilinear", align_corners=False
            ).squeeze(0)
            msk_t = F.interpolate(
                msk_t.unsqueeze(0), size=self.image_size, mode="nearest"
            ).squeeze(0)

        if self.augment:
            if torch.rand(1).item() < 0.5:
                img_t = torch.flip(img_t, dims=[-1])
                msk_t = torch.flip(msk_t, dims=[-1])
            if torch.rand(1).item() < 0.5:
                img_t = torch.flip(img_t, dims=[-2])
                msk_t = torch.flip(msk_t, dims=[-2])
            k = int(torch.randint(0, 4, (1,)).item())
            if k > 0:
                img_t = torch.rot90(img_t, k=k, dims=[-2, -1])
                msk_t = torch.rot90(msk_t, k=k, dims=[-2, -1])

        return img_t.contiguous(), msk_t.contiguous()
