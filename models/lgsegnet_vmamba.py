"""
Hybrid LGSegNet + VMamba architecture with configurable integration strategies
and configurable attention modules.
"""

from typing import Dict, Any, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.lgsegnet import (
    LGSegNet,
    LGSegNetEncoder,
    LiteContextBlock,
    MobileViTAttention,
    SkipRefine,
)
from models.vmamba_block import VMambaStage
from models.attention import AttentionGate, build_attention


class HybridDecoder(nn.Module):
    """LGSegNet decoder extended with configurable CBAM / AttentionGate skip refinement."""

    def __init__(
        self,
        num_classes: int = 3,
        base_channels: int = 64,
        attention_type: str = "cbam",
        reduction_ratio: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        c0 = base_channels
        c1 = base_channels * 2
        c2 = base_channels * 4
        c3 = base_channels * 8

        self.attention_type = attention_type.lower()
        self.use_gate = self.attention_type in ("attention_gate", "cbam_attention_gate")

        self.refine = nn.ModuleList([SkipRefine(c2), SkipRefine(c1), SkipRefine(c0)])
        self.skip_attn = nn.ModuleList([
            build_attention(attention_type, c2, reduction_ratio),
            build_attention(attention_type, c1, reduction_ratio),
            build_attention(attention_type, c0, reduction_ratio),
        ])

        if self.use_gate:
            self.gates = nn.ModuleList([
                AttentionGate(c2, c2),
                AttentionGate(c1, c1),
                AttentionGate(c0, c0),
            ])
        else:
            self.gates = None

        self.reduce1 = nn.Sequential(nn.Conv2d(c3, c2, 1, bias=False), nn.BatchNorm2d(c2), nn.ReLU6(inplace=True))
        self.reduce2 = nn.Sequential(nn.Conv2d(c2, c1, 1, bias=False), nn.BatchNorm2d(c1), nn.ReLU6(inplace=True))
        self.reduce3 = nn.Sequential(nn.Conv2d(c1, c0, 1, bias=False), nn.BatchNorm2d(c0), nn.ReLU6(inplace=True))
        self.reduce4 = nn.Sequential(nn.Conv2d(c0, c0 // 2, 1, bias=False), nn.BatchNorm2d(c0 // 2), nn.ReLU6(inplace=True))

        self.fuse1 = nn.Sequential(nn.Conv2d(c2 * 2, c2, 3, padding=1, bias=False), nn.BatchNorm2d(c2), nn.ReLU6(inplace=True))
        self.fuse2 = nn.Sequential(nn.Conv2d(c1 * 2, c1, 3, padding=1, bias=False), nn.BatchNorm2d(c1), nn.ReLU6(inplace=True))
        self.fuse3 = nn.Sequential(nn.Conv2d(c0 * 2, c0, 3, padding=1, bias=False), nn.BatchNorm2d(c0), nn.ReLU6(inplace=True))

        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.final = nn.Conv2d(c0 // 2, num_classes, kernel_size=1, bias=True)

    def _refine_skip(self, idx: int, g: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        s = self.skip_attn[idx](self.refine[idx](skip))
        if self.gates is not None:
            s = self.gates[idx](g, s)
        return s

    def forward(self, skips: List[torch.Tensor], bottleneck: torch.Tensor) -> torch.Tensor:
        x0, x1, x2, _ = skips

        x = F.interpolate(self.reduce1(bottleneck), size=x2.shape[2:], mode="bilinear", align_corners=False)
        x = self.fuse1(torch.cat([x, self._refine_skip(0, x, x2)], dim=1))

        x = F.interpolate(self.reduce2(x), size=x1.shape[2:], mode="bilinear", align_corners=False)
        x = self.fuse2(torch.cat([x, self._refine_skip(1, x, x1)], dim=1))

        x = F.interpolate(self.reduce3(x), size=x0.shape[2:], mode="bilinear", align_corners=False)
        x = self.fuse3(torch.cat([x, self._refine_skip(2, x, x0)], dim=1))

        x = self.reduce4(self.dropout(x))
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.final(x)


class LGSegNetVMamba(nn.Module):
    """
    Hybrid LGSegNet + VMamba architecture.
    Integration strategies:
      - bottleneck: VMamba inserted before LiteContextBlock + MobileViTAttention
      - replace_fusion: VMamba replaces LiteContextBlock + MobileViTAttention
      - post_fusion: VMamba applied after LiteContextBlock + MobileViTAttention
      - encoder_stages: VMamba applied to selected encoder feature maps + bottleneck
    """

    VALID_STRATEGIES = {"bottleneck", "replace_fusion", "post_fusion", "encoder_stages"}

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 3,
        base_channels: int = 64,
        dropout: float = 0.1,
        gradient_checkpointing: bool = False,
        vmamba_enabled: bool = True,
        integration_strategy: str = "bottleneck",
        encoder_stages: List[int] = (2, 3),
        vmamba_depth: int = 2,
        vmamba_hidden_dim: int = 512,
        vmamba_d_state: int = 16,
        vmamba_d_conv: int = 3,
        vmamba_expand: float = 2.0,
        vmamba_bidirectional: bool = True,
        vmamba_drop_path: float = 0.1,
        attention_type: str = "cbam",
        reduction_ratio: int = 16,
    ) -> None:
        super().__init__()
        if integration_strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unknown integration strategy '{integration_strategy}'. Expected one of {self.VALID_STRATEGIES}.")

        self.strategy = integration_strategy
        self.vmamba_enabled = vmamba_enabled
        self.encoder_stage_indices = set(encoder_stages)

        c0, c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        stage_channels = [c0, c1, c2, c3]

        self.encoder = LGSegNetEncoder(
            in_channels=in_channels,
            base_channels=base_channels,
            use_checkpoint=gradient_checkpointing,
        )

        self.encoder_vmamba = nn.ModuleDict()
        if self.vmamba_enabled and self.strategy == "encoder_stages":
            for idx in self.encoder_stage_indices:
                ch = stage_channels[idx]
                self.encoder_vmamba[str(idx)] = VMambaStage(
                    in_channels=ch,
                    hidden_dim=ch,
                    depth=max(1, vmamba_depth),
                    d_state=vmamba_d_state,
                    d_conv=vmamba_d_conv,
                    expand=vmamba_expand,
                    bidirectional=vmamba_bidirectional,
                    drop_path=vmamba_drop_path,
                )

        self.context_fusion = (
            nn.Identity()
            if (self.vmamba_enabled and self.strategy == "replace_fusion")
            else nn.Sequential(LiteContextBlock(c3), MobileViTAttention(c3))
        )

        self.bottleneck_vmamba = (
            VMambaStage(
                in_channels=c3,
                hidden_dim=vmamba_hidden_dim,
                depth=vmamba_depth,
                d_state=vmamba_d_state,
                d_conv=vmamba_d_conv,
                expand=vmamba_expand,
                bidirectional=vmamba_bidirectional,
                drop_path=vmamba_drop_path,
            )
            if self.vmamba_enabled
            else nn.Identity()
        )

        self.bottleneck_attn = build_attention(attention_type, c3, reduction_ratio=reduction_ratio)
        self.decoder = HybridDecoder(
            num_classes=num_classes,
            base_channels=base_channels,
            attention_type=attention_type,
            reduction_ratio=reduction_ratio,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = self.encoder(x)

        if self.vmamba_enabled and self.strategy == "encoder_stages":
            for idx_str, block in self.encoder_vmamba.items():
                idx = int(idx_str)
                skips[idx] = block(skips[idx])

        feat = skips[-1]
        if self.strategy in ("bottleneck", "replace_fusion", "encoder_stages"):
            feat = self.bottleneck_vmamba(feat)
            feat = self.context_fusion(feat)
        elif self.strategy == "post_fusion":
            feat = self.context_fusion(feat)
            feat = self.bottleneck_vmamba(feat)

        bottleneck = self.bottleneck_attn(feat)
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


def build_model(cfg: Dict[str, Any]) -> nn.Module:
    """Build LGSegNet or LGSegNetVMamba from a YAML configuration dictionary."""
    mcfg = cfg.get("model", cfg)
    name = mcfg.get("name", "lgsegnet_vmamba").lower()

    if name == "lgsegnet":
        return LGSegNet(
            in_channels=mcfg.get("in_channels", 4),
            num_classes=mcfg.get("num_classes", 3),
            base_channels=mcfg.get("base_channels", 64),
            gradient_checkpointing=mcfg.get("gradient_checkpointing", False),
        )

    if name == "lgsegnet_vmamba":
        vm = mcfg.get("vmamba", {})
        integ = mcfg.get("integration", {})
        attn = mcfg.get("attention", {})
        return LGSegNetVMamba(
            in_channels=mcfg.get("in_channels", 4),
            num_classes=mcfg.get("num_classes", 3),
            base_channels=mcfg.get("base_channels", 64),
            dropout=mcfg.get("dropout", 0.1),
            gradient_checkpointing=mcfg.get("gradient_checkpointing", False),
            vmamba_enabled=vm.get("enabled", True),
            integration_strategy=integ.get("strategy", "bottleneck"),
            encoder_stages=integ.get("encoder_stages", [2, 3]),
            vmamba_depth=vm.get("depth", 2),
            vmamba_hidden_dim=vm.get("hidden_dim", 512),
            vmamba_d_state=vm.get("d_state", 16),
            vmamba_d_conv=vm.get("d_conv", 3),
            vmamba_expand=vm.get("expand", 2.0),
            vmamba_bidirectional=vm.get("bidirectional", True),
            vmamba_drop_path=vm.get("drop_path", 0.1),
            attention_type=attn.get("type", "cbam"),
            reduction_ratio=attn.get("reduction_ratio", 16),
        )

    raise ValueError(f"Unknown model name: {name}")
