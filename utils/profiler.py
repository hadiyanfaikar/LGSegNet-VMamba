import time
from typing import Dict, Tuple, Any
import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count total, trainable, and non-trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "non_trainable_params": total - trainable,
    }


def compute_flops(model: nn.Module, input_size: Tuple[int, ...] = (1, 4, 224, 224)) -> Dict[str, Any]:
    """Compute FLOPs and MACs using thop when available."""
    try:
        from thop import profile
        device = next(model.parameters()).device
        dummy = torch.randn(*input_size, device=device)
        was_training = model.training
        model.eval()
        with torch.no_grad():
            macs, params = profile(model, inputs=(dummy,), verbose=False)
        if was_training:
            model.train()
        return {
            "macs": float(macs),
            "flops": float(macs * 2.0),
            "gflops": round((macs * 2.0) / 1e9, 4),
            "thop_params": int(params),
        }
    except Exception as exc:
        return {"macs": None, "flops": None, "gflops": None, "error": str(exc)}


def benchmark_model(
    model: nn.Module,
    input_size: Tuple[int, ...] = (1, 4, 224, 224),
    warmup: int = 3,
    runs: int = 10,
) -> Dict[str, Any]:
    """Measure inference latency (ms) and peak GPU memory (MB)."""
    device = next(model.parameters()).device
    dummy = torch.randn(*input_size, device=device)
    was_training = model.training
    model.eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = ((time.perf_counter() - t0) / runs) * 1000.0

    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda"
        else 0.0
    )

    if was_training:
        model.train()

    return {
        "inference_time_ms": round(elapsed_ms, 3),
        "peak_gpu_memory_mb": peak_mem_mb,
    }
