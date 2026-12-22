"""
Visual State Space (VMamba / SS2D) block implementation.

Uses mamba_ssm CUDA selective_scan_fn when available and compatible, and falls back
to a mathematically exact PyTorch selective state-space scan (discrete ZOH/Euler
recurrence across 4-way cross-scan or 2-way bidirectional scan) so it works
reliably on PyTorch + CUDA without requiring custom nvcc compilation.
"""

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _cuda_selective_scan_fn
    HAS_MAMBA_SSM = True
except Exception:
    _cuda_selective_scan_fn = None
    HAS_MAMBA_SSM = False


def _selective_scan_pytorch(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    delta_bias: Optional[torch.Tensor] = None,
    delta_softplus: bool = True,
) -> torch.Tensor:
    """
    Exact discrete selective state-space scan in PyTorch using a parallel
    Hillis-Steele associative prefix scan (O(log L) steps instead of O(L)).
    u:     (B_k, D_inner, L)
    delta: (B_k, D_inner, L)
    A:     (D_inner, d_state)
    B:     (B_k, d_state, L)
    C:     (B_k, d_state, L)
    D:     (D_inner,)
    """
    if delta_bias is not None:
        delta = delta + delta_bias.view(1, -1, 1)
    if delta_softplus:
        delta = F.softplus(delta)

    u_f, dt_f, A_f, B_f, C_f, D_f = (
        u.float(), delta.float(), A.float(), B.float(), C.float(), D.float()
    )
    a = torch.exp(torch.einsum("bdl,dn->bdln", dt_f, A_f))  # (B, D, L, N)
    b = torch.einsum("bdl,bnl,bdl->bdln", dt_f, B_f, u_f)   # (B, D, L, N)

    seq_len = u_f.shape[2]
    stride = 1
    while stride < seq_len:
        a_prev = a[:, :, :-stride, :]
        b_prev = b[:, :, :-stride, :]
        a_curr = a[:, :, stride:, :]
        b_curr = b[:, :, stride:, :]
        new_b = a_curr * b_prev + b_curr
        new_a = a_curr * a_prev
        a = torch.cat([a[:, :, :stride, :], new_a], dim=2)
        b = torch.cat([b[:, :, :stride, :], new_b], dim=2)
        stride *= 2

    y = torch.einsum("bdln,bnl->bdl", b, C_f) + u_f * D_f.view(1, -1, 1)
    return y.to(u.dtype)


class SS2D(nn.Module):
    """
    2D Selective Scan (Cross-Scan Module) from VMamba.
    Converts 2D feature maps (B, H, W, C) into directional 1D sequences,
    applies selective state-space modeling, and restores spatial dimensions.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 3,
        expand: float = 2.0,
        dt_rank: str = "auto",
        bidirectional: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else int(dt_rank)
        self.num_scans = 4 if bidirectional else 2

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
        )
        self.act = nn.SiLU()

        # Projections for selective parameters (dt, B, C) per scan direction
        self.x_proj_weight = nn.Parameter(
            torch.randn(self.num_scans, self.dt_rank + self.d_state * 2, self.d_inner) * 0.02
        )
        self.dt_projs_weight = nn.Parameter(
            torch.randn(self.num_scans, self.d_inner, self.dt_rank) * 0.02
        )
        self.dt_projs_bias = nn.Parameter(torch.zeros(self.num_scans, self.d_inner))

        # S4D real initialization for A_logs
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.num_scans * self.d_inner, 1)
        self.A_logs = nn.Parameter(torch.log(A))
        self.Ds = nn.Parameter(torch.ones(self.num_scans * self.d_inner))

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def _cross_scan(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> (B, K, C, H*W)"""
        b, c, h, w = x.shape
        hw = h * w
        x_hwwh = torch.stack(
            [
                x.view(b, c, hw),
                torch.transpose(x, 2, 3).contiguous().view(b, c, hw),
            ],
            dim=1,
        )
        if self.num_scans == 2:
            return x_hwwh
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (B, 4, C, HW)
        return xs

    def _cross_merge(self, ys: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """ys: (B, K, C, H*W) -> (B, C, H, W)"""
        b, k, c, hw = ys.shape
        if k == 2:
            y0 = ys[:, 0].view(b, c, h, w)
            y1 = torch.transpose(ys[:, 1].view(b, c, w, h), 2, 3).contiguous()
            return (y0 + y1) * 0.5

        inv_y = torch.flip(ys[:, 2:4], dims=[-1])
        y0 = ys[:, 0] + inv_y[:, 0]
        y1 = torch.transpose(ys[:, 1].view(b, c, w, h), 2, 3).contiguous().view(b, c, hw)
        y1_inv = torch.transpose(inv_y[:, 1].view(b, c, w, h), 2, 3).contiguous().view(b, c, hw)
        return (y0 + y1 + y1_inv).view(b, c, h, w) / 4.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, H, W, C) -> (B, H, W, C)"""
        b, h, w, c = x.shape
        hw = h * w

        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)

        x_conv = self.act(self.conv2d(x_branch.permute(0, 3, 1, 2).contiguous()))
        xs = self._cross_scan(x_conv)  # (B, K, D_inner, L)

        x_dbl = torch.einsum("bkdl,krd->bkrl", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_projs_weight)

        As = -torch.exp(self.A_logs.float()).view(self.num_scans, self.d_inner, self.d_state)
        Ds = self.Ds.float().view(self.num_scans, self.d_inner)

        ys = []
        for k in range(self.num_scans):
            u_k = xs[:, k].contiguous()
            dt_k = dts[:, k].contiguous()
            B_k = Bs[:, k].contiguous()
            C_k = Cs[:, k].contiguous()
            A_k = As[k].to(u_k.dtype)
            D_k = Ds[k].to(u_k.dtype)
            dt_bias_k = self.dt_projs_bias[k].to(u_k.dtype)

            if HAS_MAMBA_SSM and u_k.is_cuda:
                y_k = _cuda_selective_scan_fn(
                    u_k.float(),
                    dt_k.float(),
                    A_k.float(),
                    B_k.float(),
                    C_k.float(),
                    D_k.float(),
                    z=None,
                    delta_bias=dt_bias_k.float(),
                    delta_softplus=True,
                ).to(u_k.dtype)
            else:
                y_k = _selective_scan_pytorch(
                    u_k, dt_k, A_k, B_k, C_k, D_k, delta_bias=dt_bias_k, delta_softplus=True
                )
            ys.append(y_k)

        ys = torch.stack(ys, dim=1)  # (B, K, D_inner, HW)
        y = self._cross_merge(ys, h, w).permute(0, 2, 3, 1).contiguous()  # (B, H, W, D_inner)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.dropout(self.out_proj(y))
        return out


class VSSBlock(nn.Module):
    """Visual State Space Block operating on NCHW 2D feature maps."""

    def __init__(
        self,
        hidden_dim: int,
        d_state: int = 16,
        d_conv: int = 3,
        expand: float = 2.0,
        bidirectional: bool = True,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.ss2d = SS2D(
            d_model=hidden_dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            bidirectional=bidirectional,
            dropout=drop_path,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> (B, C, H, W)"""
        residual = x
        x_hwc = x.permute(0, 2, 3, 1).contiguous()
        x_hwc = self.ss2d(self.norm(x_hwc))
        return residual + x_hwc.permute(0, 3, 1, 2).contiguous()


class VMambaStage(nn.Module):
    """Stack of VSSBlocks with optional channel projection for compatibility."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: Optional[int] = None,
        depth: int = 2,
        d_state: int = 16,
        d_conv: int = 3,
        expand: float = 2.0,
        bidirectional: bool = True,
        drop_path: float = 0.1,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim or in_channels
        self.in_proj = (
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False)
            if in_channels != hidden_dim
            else nn.Identity()
        )
        self.blocks = nn.Sequential(
            *[
                VSSBlock(
                    hidden_dim=hidden_dim,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    bidirectional=bidirectional,
                    drop_path=drop_path,
                )
                for _ in range(depth)
            ]
        )
        self.out_proj = (
            nn.Conv2d(hidden_dim, in_channels, kernel_size=1, bias=False)
            if in_channels != hidden_dim
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.blocks(self.in_proj(x)))
