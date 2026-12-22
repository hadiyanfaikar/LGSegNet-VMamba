from typing import Dict, List, Tuple, Optional
import os
import numpy as np


def normalize_mri(volume: np.ndarray, method: str = "zscore", eps: float = 1e-8) -> np.ndarray:
    """Normalize MRI intensities over non-zero brain foreground voxels."""
    vol = volume.astype(np.float32)
    mask = vol > 0
    if not np.any(mask):
        return np.zeros_like(vol, dtype=np.float32)

    if method == "zscore":
        mean = vol[mask].mean()
        std = vol[mask].std()
        out = np.zeros_like(vol, dtype=np.float32)
        out[mask] = (vol[mask] - mean) / (std + eps)
        return out
    if method == "minmax":
        vmin, vmax = vol[mask].min(), vol[mask].max()
        out = np.zeros_like(vol, dtype=np.float32)
        out[mask] = (vol[mask] - vmin) / (vmax - vmin + eps)
        return out
    if method == "percentile":
        p1, p99 = np.percentile(vol[mask], [1.0, 99.0])
        clipped = np.clip(vol, p1, p99)
        out = np.zeros_like(vol, dtype=np.float32)
        out[mask] = (clipped[mask] - p1) / (p99 - p1 + eps)
        return out
    raise ValueError(f"Unknown normalization method: {method}")


def convert_brats_mask(seg: np.ndarray, brats_version: str = "brats2021") -> np.ndarray:
    """
    Convert raw BraTS segmentation labels into 3 binary channels: [WT, TC, ET].
    BraTS 2018/2020/2021: 1=NCR/NET, 2=ED, 4=ET.
    BraTS 2023:           1=NCR,     2=ED, 3=ET.
    """
    version = brats_version.lower()
    et_label = 3 if "2023" in version else 4

    wt = (seg > 0).astype(np.float32)
    tc = np.logical_or(seg == 1, seg == et_label).astype(np.float32)
    et = (seg == et_label).astype(np.float32)
    return np.stack([wt, tc, et], axis=0)


def load_nifti_volume(path: str) -> np.ndarray:
    """Load a .nii or .nii.gz file and validate it is non-empty and finite."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"NIfTI file not found: {path}")
    import nibabel as nib
    img = nib.load(path)
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.size == 0 or not np.isfinite(data).all():
        raise ValueError(f"Corrupted or non-finite NIfTI volume: {path}")
    return data


def validate_image_mask_pair(image: np.ndarray, mask: np.ndarray) -> None:
    """Ensure image and mask spatial dimensions match."""
    if image.shape[-2:] != mask.shape[-2:]:
        raise ValueError(f"Spatial dimension mismatch: image {image.shape} vs mask {mask.shape}")


def compute_dataset_stats(volumes: List[np.ndarray]) -> Dict[str, float]:
    """Compute intensity statistics across a list of MRI slices/volumes."""
    if not volumes:
        return {"count": 0}
    means = [float(np.mean(v)) for v in volumes]
    stds = [float(np.std(v)) for v in volumes]
    return {
        "count": len(volumes),
        "mean_intensity": float(np.mean(means)),
        "std_intensity": float(np.mean(stds)),
        "min_intensity": float(min(np.min(v) for v in volumes)),
        "max_intensity": float(max(np.max(v) for v in volumes)),
    }
