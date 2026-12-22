"""
Faithful reproduction of the official LGSegNet architecture:
https://github.com/fakhar770/LGSegNet/blob/main/Model.py

Reference:
Syed Fakhar Bilal et al., "LGSegNet: A lightweight multi-scale network for brain
tumor segmentation from multi-modal MRI", Expert Systems with Applications, 2027.
"""

from typing import List, Dict, Any, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class SSBlock(nn.Module):
    """Lightweight SSM-inspired gating block from official LGSegNet."""

    def __init__(self, dim: int, d_state: int = 8, d_conv: int = 3, expand: int = 1) -> None:
        super().__init__()
        self.dim = dim
        self.d_inner = dim * expand

        self.in_proj = nn.Conv2d(dim, self.d_inner * 2, 1, bias=False)
        self.conv = nn.Conv2d(
            self.d_inner,
            self.d_inner,
            d_conv,
            padding=d_conv // 2,
            groups=self.d_inner,
            bias=False,
        )
        self.act = nn.SiLU()
        self.ssm = nn.Conv2d(
            self.d_inner,
            self.d_inner,
            3,
            padding=1,
            groups=self.d_inner,
            bias=False,
        )
        self.out_proj = nn.Conv2d(self.d_inner, dim, 1, bias=False)
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=1)
        x = self.act(self.conv(x))
        x = self.ssm(x)
        x = x * F.silu(z)
        x = self.out_proj(x)
        return self.norm(x + residual)


class MobileViTAttention(nn.Module):
    """Contextual Feature Attention Block (CFAB) from official LGSegNet."""

    def __init__(self, dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2

        self.conv1 = nn.Conv2d(dim, dim, 1)
        nhead = max(1, min(8, dim // 16))
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=nhead,
                dim_feedforward=dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.conv2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = self.conv1(x)
        x_patches = x.view(b, c, h * w).transpose(1, 2)
        x_att = self.transformer(x_patches)
        x_att = x_att.transpose(1, 2).view(b, c, h, w)
        return self.conv2(x_att) + x


class LiteContextBlock(nn.Module):
    """Lightweight Multi-Scale Context Refinement Block (CFRB) from official LGSegNet."""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.branch1 = nn.Conv2d(c, c, 1, bias=False)
        self.branch2 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.branch3 = nn.Conv2d(c, c, 5, padding=2, groups=c, bias=False)

        reduced = max(8, c // 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, reduced, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, c, 1, bias=False),
            nn.Sigmoid(),
        )
        self.norm = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x = x1 + x2 + x3
        return self.norm(x * self.se(x))


class SkipRefine(nn.Module):
    """Skip Connection Refinement (Channel + Spatial Attention) from official LGSegNet."""

    def __init__(self, c: int) -> None:
        super().__init__()
        reduced = max(8, c // 8)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, reduced, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, c, 1, bias=False),
            nn.Sigmoid(),
        )
        self.sa = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = self.ca(x)
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        sa = self.sa(torch.cat([avg, mx], dim=1))
        return x * ca * sa


class LGSegNetEncoder(nn.Module):
    """4-stage lightweight encoder from official LGSegNet."""

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 64,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        c0 = base_channels          # 64
        c1 = base_channels * 2      # 128
        c2 = base_channels * 4      # 256
        c3 = base_channels * 8      # 512

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c0 // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c0 // 2),
            nn.ReLU6(inplace=True),
            nn.Conv2d(c0 // 2, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU6(inplace=True),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU6(inplace=True),
            SSBlock(c1),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU6(inplace=True),
            SSBlock(c2),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU6(inplace=True),
            SSBlock(c3),
        )

    def _run_stage(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint(module, x, use_reentrant=False)
        return module(x)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x0 = self._run_stage(self.stem, x)
        x1 = self._run_stage(self.stage1, x0)
        x2 = self._run_stage(self.stage2, x1)
        x3 = self._run_stage(self.stage3, x2)
        return [x0, x1, x2, x3]


class LGSegNetDecoder(nn.Module):
    """Bilinear-upsampling decoder with SkipRefine from official LGSegNet."""

    def __init__(self, num_classes: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        c0 = base_channels          # 64
        c1 = base_channels * 2      # 128
        c2 = base_channels * 4      # 256
        c3 = base_channels * 8      # 512

        self.refine = nn.ModuleList([
            SkipRefine(c2),
            SkipRefine(c1),
            SkipRefine(c0),
        ])

        self.reduce1 = nn.Sequential(
            nn.Conv2d(c3, c2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU6(inplace=True),
        )
        self.reduce2 = nn.Sequential(
            nn.Conv2d(c2, c1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU6(inplace=True),
        )
        self.reduce3 = nn.Sequential(
            nn.Conv2d(c1, c0, kernel_size=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU6(inplace=True),
        )
        self.reduce4 = nn.Sequential(
            nn.Conv2d(c0, c0 // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c0 // 2),
            nn.ReLU6(inplace=True),
        )

        self.fuse1 = nn.Sequential(
            nn.Conv2d(c2 * 2, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU6(inplace=True),
        )
        self.fuse2 = nn.Sequential(
            nn.Conv2d(c1 * 2, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU6(inplace=True),
        )
        self.fuse3 = nn.Sequential(
            nn.Conv2d(c0 * 2, c0, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU6(inplace=True),
        )

        self.final = nn.Conv2d(c0 // 2, num_classes, kernel_size=1, bias=True)

    def forward(self, skips: List[torch.Tensor], bottleneck: torch.Tensor) -> torch.Tensor:
        x0, x1, x2, _ = skips
        x = bottleneck

        x = self.reduce1(x)
        x = F.interpolate(x, size=x2.shape[2:], mode="bilinear", align_corners=False)
        x2_ref = self.refine[0](x2)
        x = self.fuse1(torch.cat([x, x2_ref], dim=1))

        x = self.reduce2(x)
        x = F.interpolate(x, size=x1.shape[2:], mode="bilinear", align_corners=False)
        x1_ref = self.refine[1](x1)
        x = self.fuse2(torch.cat([x, x1_ref], dim=1))

        x = self.reduce3(x)
        x = F.interpolate(x, size=x0.shape[2:], mode="bilinear", align_corners=False)
        x0_ref = self.refine[2](x0)
        x = self.fuse3(torch.cat([x, x0_ref], dim=1))

        x = self.reduce4(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.final(x)


class LGSegNet(nn.Module):
    """Original LGSegNet baseline architecture."""

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 3,
        base_channels: int = 64,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels

        c3 = base_channels * 8
        self.encoder = LGSegNetEncoder(
            in_channels=in_channels,
            base_channels=base_channels,
            use_checkpoint=gradient_checkpointing,
        )
        self.context = nn.Sequential(
            LiteContextBlock(c3),
            MobileViTAttention(c3),
        )
        self.decoder = LGSegNetDecoder(num_classes=num_classes, base_channels=base_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = self.encoder(x)
        bottleneck = self.context(skips[-1])
        return self.decoder(skips, bottleneck)

    def count_params(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "non_trainable": total - trainable,
        }

    def summary(self, input_size: Tuple[int, ...] = (1, 4, 224, 224)) -> Dict[str, Any]:
        from utils.profiler import count_parameters, compute_flops
        params = count_parameters(self)
        flops = compute_flops(self, input_size=input_size)
        return {**params, **flops}
