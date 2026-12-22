import logging
import os
import glob
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from datasets.preprocessing import (
    normalize_mri,
    convert_brats_mask,
    load_nifti_volume,
    validate_image_mask_pair,
)
from datasets.transforms import SegmentationTransform
from datasets.split import patient_level_split

logger = logging.getLogger(__name__)


class BrainTumorDataset(Dataset):
    """
    Flexible Brain Tumor MRI Segmentation Dataset supporting:
      - BraTS NIfTI patient folders (.nii / .nii.gz)
      - Figshare / preprocessed .npy/.npz slice folders
      - Synthetic dataset mode for pipeline/unit testing
    """

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        transform: Optional[SegmentationTransform] = None,
        modalities: Tuple[str, ...] = ("t1", "t1ce", "t2", "flair"),
        brats_version: str = "brats2021",
        normalize: str = "zscore",
        input_mode: str = "2d",
        num_slices_25d: int = 3,
    ) -> None:
        self.samples = samples
        self.transform = transform
        self.modalities = modalities
        self.brats_version = brats_version
        self.normalize = normalize
        self.input_mode = input_mode
        self.num_slices_25d = num_slices_25d
        self.in_channels = int(samples[0].get("in_channels", 4)) if samples else 4
        self.num_classes = int(samples[0].get("num_classes", 3)) if samples else 3
        self._vol_cache: Dict[str, Tuple[List[Optional[np.ndarray]], np.ndarray, Tuple[int, int]]] = {}
        self._vol_cache_order: List[str] = []
        self._vol_cache_max = 2

    def __len__(self) -> int:
        return len(self.samples)

    def _load_figshare_mat(self, sample: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        import h5py
        with h5py.File(sample["mat_path"], "r") as f:
            cj = f["cjdata"]
            img = np.asarray(cj["image"], dtype=np.float32)
            msk = (np.asarray(cj["tumorMask"], dtype=np.float32) > 0).astype(np.float32)

        img = normalize_mri(img, method=self.normalize)
        if self.in_channels == 1:
            image = img[np.newaxis, :, :]
        else:
            image = np.stack([img] * self.in_channels, axis=0)

        if self.num_classes == 1:
            mask = msk[np.newaxis, :, :]
        else:
            mask = np.stack([msk] * self.num_classes, axis=0)
        validate_image_mask_pair(image, mask)
        return image, mask

    def _load_brats_slice(self, sample: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        patient_dir = sample["patient_dir"]
        slice_idx = sample["slice_idx"]

        if patient_dir not in self._vol_cache:
            volumes: List[Optional[np.ndarray]] = []
            ref_shape = None
            for mod in self.modalities:
                matches = glob.glob(os.path.join(patient_dir, f"*{mod}*.nii*"))
                if matches:
                    vol = normalize_mri(load_nifti_volume(matches[0]), method=self.normalize)
                    ref_shape = vol.shape[:2]
                    volumes.append(vol)
                else:
                    volumes.append(None)

            if ref_shape is None:
                raise FileNotFoundError(f"No modality NIfTI files found in {patient_dir}")

            seg_matches = glob.glob(os.path.join(patient_dir, "*seg*.nii*"))
            if not seg_matches:
                raise FileNotFoundError(f"No segmentation mask found in {patient_dir}")
            seg_vol = load_nifti_volume(seg_matches[0])

            if len(self._vol_cache_order) >= self._vol_cache_max:
                evict = self._vol_cache_order.pop(0)
                self._vol_cache.pop(evict, None)
            self._vol_cache[patient_dir] = (volumes, seg_vol, ref_shape)
            self._vol_cache_order.append(patient_dir)

        volumes, seg_vol, ref_shape = self._vol_cache[patient_dir]
        filled = [
            v[:, :, slice_idx] if v is not None else np.zeros(ref_shape, dtype=np.float32)
            for v in volumes
        ]
        image = np.stack(filled, axis=0)
        mask = convert_brats_mask(seg_vol[:, :, slice_idx], self.brats_version)
        validate_image_mask_pair(image, mask)
        return image, mask

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        kind = sample.get("kind", "synthetic")

        if kind == "brats_slice":
            image, mask = self._load_brats_slice(sample)
        elif kind == "figshare_mat":
            image, mask = self._load_figshare_mat(sample)
        elif kind == "npy":
            image = np.load(sample["image_path"]).astype(np.float32)
            mask = np.load(sample["mask_path"]).astype(np.float32)
            validate_image_mask_pair(image, mask)
        else:
            # Synthetic sample for unit/integration tests
            h, w = sample.get("image_size", (224, 224))
            c = sample.get("in_channels", 4)
            nc = sample.get("num_classes", 3)
            rng = np.random.default_rng(sample.get("seed", idx))
            image = rng.normal(0.0, 1.0, size=(c, h, w)).astype(np.float32)
            yy, xx = np.ogrid[:h, :w]
            cy, cx = h // 2, w // 2
            wt = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (min(h, w) // 4) ** 2
            tc = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (min(h, w) // 6) ** 2
            et = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (min(h, w) // 10) ** 2
            mask = np.stack([wt, tc, et], axis=0)[:nc].astype(np.float32)

        if self.transform is not None:
            img_t, msk_t = self.transform(image, mask)
        else:
            img_t = torch.from_numpy(image)
            msk_t = torch.from_numpy(mask)

        return {
            "image": img_t,
            "mask": msk_t,
            "patient_id": sample.get("patient_id", f"patient_{idx:04d}"),
            "slice_idx": sample.get("slice_idx", 0),
        }


def discover_brats_samples(root_dir: str, modalities: Tuple[str, ...] = ("t1", "t1ce", "t2", "flair")) -> Dict[str, List[Dict[str, Any]]]:
    """Discover BraTS patient directories and index slices per patient."""
    by_patient: Dict[str, List[Dict[str, Any]]] = {}
    if not os.path.isdir(root_dir):
        return by_patient

    for entry in sorted(os.listdir(root_dir)):
        pdir = os.path.join(root_dir, entry)
        if not os.path.isdir(pdir):
            continue
        seg_files = glob.glob(os.path.join(pdir, "*seg*.nii*"))
        if not seg_files:
            continue
        seg_vol = load_nifti_volume(seg_files[0])
        num_slices = seg_vol.shape[2]
        slices = []
        for s in range(num_slices):
            if np.any(seg_vol[:, :, s] > 0):
                slices.append({
                    "kind": "brats_slice",
                    "patient_id": entry,
                    "patient_dir": pdir,
                    "slice_idx": s,
                })
        if slices:
            by_patient[entry] = slices
    return by_patient


def discover_figshare_samples(
    root_dir: str,
    in_channels: int = 1,
    num_classes: int = 1,
) -> Dict[str, List[Dict[str, Any]]]:
    """Discover Figshare .mat files and group slices by patient PID (no leakage)."""
    by_patient: Dict[str, List[Dict[str, Any]]] = {}
    if not os.path.isdir(root_dir):
        return by_patient

    mat_files = sorted(glob.glob(os.path.join(root_dir, "*.mat")))
    if not mat_files:
        return by_patient

    import h5py
    for idx, mp in enumerate(mat_files):
        if os.path.basename(mp) == "cvind.mat":
            continue
        try:
            with h5py.File(mp, "r") as f:
                if "cjdata" not in f:
                    continue
                pid_arr = np.asarray(f["cjdata"]["PID"]).flatten()
                pid = "".join(chr(int(c)) for c in pid_arr if int(c) > 0) or f"fig_{idx:04d}"
        except Exception as exc:
            logger.warning(f"Skipping corrupted or unreadable Figshare file '{mp}': {exc}")
            continue
        by_patient.setdefault(pid, []).append({
            "kind": "figshare_mat",
            "patient_id": pid,
            "mat_path": mp,
            "slice_idx": idx,
            "in_channels": in_channels,
            "num_classes": num_classes,
        })
    return by_patient


def build_dataloaders(
    cfg: Dict[str, Any],
    force_synthetic: bool = False,
    cached_by_patient: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, DataLoader]:
    """Build patient-split train/val/test DataLoaders from config."""
    dcfg = cfg.get("data", {})
    tcfg = cfg.get("training", {})
    mcfg = cfg.get("model", {})

    image_size = tuple(dcfg.get("image_size", [224, 224]))
    batch_size = int(tcfg.get("batch_size", 2))
    num_workers = int(dcfg.get("num_workers", 2))
    pin_memory = bool(dcfg.get("pin_memory", True)) and torch.cuda.is_available()
    persistent_workers = bool(dcfg.get("persistent_workers", True)) and num_workers > 0

    root_dir = dcfg.get("root_dir", "")
    dataset_type = dcfg.get("dataset_type", "brats").lower()
    modalities = tuple(dcfg.get("modalities", ["t1", "t1ce", "t2", "flair"]))
    in_ch = int(mcfg.get("in_channels", 4))
    nc = int(mcfg.get("num_classes", 3))

    if force_synthetic:
        by_patient: Dict[str, List[Dict[str, Any]]] = {}
    elif cached_by_patient is not None:
        by_patient = cached_by_patient
    elif dataset_type == "figshare":
        by_patient = discover_figshare_samples(root_dir, in_channels=in_ch, num_classes=nc)
    else:
        by_patient = discover_brats_samples(root_dir, modalities)

    if by_patient:
        splits = patient_level_split(
            list(by_patient.keys()),
            train_ratio=dcfg.get("train_ratio", 0.70),
            val_ratio=dcfg.get("val_ratio", 0.15),
            test_ratio=dcfg.get("test_ratio", 0.15),
            seed=cfg.get("experiment", {}).get("seed", 42),
        )
        train_samples = [s for pid in splits["train"] for s in by_patient[pid]]
        val_samples = [s for pid in splits["val"] for s in by_patient[pid]]
        test_samples = [s for pid in splits["test"] for s in by_patient[pid]]
    elif not force_synthetic:
        raise FileNotFoundError(
            f"No valid '{dataset_type}' segmentation samples found in '{root_dir}'. "
            "Check data.root_dir and data.dataset_type in your YAML config, or pass --synthetic for testing."
        )
    else:
        in_ch = mcfg.get("in_channels", 4)
        nc = mcfg.get("num_classes", 3)
        train_samples = [
            {"kind": "synthetic", "patient_id": f"syn_train_{i//2}", "slice_idx": i % 2, "image_size": image_size, "in_channels": in_ch, "num_classes": nc, "seed": i}
            for i in range(8)
        ]
        val_samples = [
            {"kind": "synthetic", "patient_id": f"syn_val_{i//2}", "slice_idx": i % 2, "image_size": image_size, "in_channels": in_ch, "num_classes": nc, "seed": 100 + i}
            for i in range(4)
        ]
        test_samples = [
            {"kind": "synthetic", "patient_id": f"syn_test_{i//2}", "slice_idx": i % 2, "image_size": image_size, "in_channels": in_ch, "num_classes": nc, "seed": 200 + i}
            for i in range(4)
        ]

    train_ds = BrainTumorDataset(
        train_samples,
        transform=SegmentationTransform(image_size=image_size, augment=True),
        modalities=modalities,
        brats_version=dcfg.get("brats_version", "brats2021"),
        normalize=dcfg.get("normalize", "zscore"),
    )
    val_ds = BrainTumorDataset(
        val_samples,
        transform=SegmentationTransform(image_size=image_size, augment=False),
        modalities=modalities,
        brats_version=dcfg.get("brats_version", "brats2021"),
        normalize=dcfg.get("normalize", "zscore"),
    )
    test_ds = BrainTumorDataset(
        test_samples,
        transform=SegmentationTransform(image_size=image_size, augment=False),
        modalities=modalities,
        brats_version=dcfg.get("brats_version", "brats2021"),
        normalize=dcfg.get("normalize", "zscore"),
    )

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
    }
    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kwargs),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kwargs),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, **loader_kwargs),
    }
