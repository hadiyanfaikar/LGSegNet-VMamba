import gc
from typing import Dict, Any
import psutil
import torch


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Select CUDA device when available and requested, otherwise CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_amp_dtype(requested: str = "float16") -> torch.dtype:
    """Resolve AMP dtype with hardware support checks."""
    if requested == "bfloat16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def get_memory_stats() -> Dict[str, Any]:
    """Return current system RAM and GPU VRAM usage statistics in MB."""
    ram = psutil.virtual_memory()
    stats: Dict[str, Any] = {
        "ram_used_mb": round(ram.used / (1024 ** 2), 2),
        "ram_total_mb": round(ram.total / (1024 ** 2), 2),
        "ram_percent": ram.percent,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        stats["gpu_name"] = torch.cuda.get_device_name(0)
        stats["gpu_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)
        stats["gpu_reserved_mb"] = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 2)
        stats["gpu_max_allocated_mb"] = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2)
        props = torch.cuda.get_device_properties(0)
        stats["gpu_total_mb"] = round(props.total_memory / (1024 ** 2), 2)
    return stats


def clear_cuda_cache() -> None:
    """Release cached GPU memory and run Python garbage collection."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_cuda_oom(exc: BaseException) -> bool:
    """Check whether an exception represents a CUDA out-of-memory error."""
    msg = str(exc).lower()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        "cuda" in msg and "out of memory" in msg
    )
