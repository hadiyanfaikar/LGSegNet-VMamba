import os
import sys
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.preprocessing import normalize_mri, convert_brats_mask, validate_image_mask_pair
from datasets.split import patient_level_split
from datasets.dataset import build_dataloaders


def test_normalization_and_brats_conversion():
    vol = np.random.rand(32, 32, 8).astype(np.float32) + 0.1
    z = normalize_mri(vol, method="zscore")
    assert np.isfinite(z).all()
    assert abs(z[vol > 0].mean()) < 1e-4

    seg = np.zeros((32, 32), dtype=np.int32)
    seg[5:15, 5:15] = 2
    seg[8:12, 8:12] = 1
    seg[9:11, 9:11] = 4
    m21 = convert_brats_mask(seg, "brats2021")
    assert m21.shape == (3, 32, 32)
    assert m21[2].sum() == 4  # ET=4

    seg23 = seg.copy()
    seg23[seg23 == 4] = 3
    m23 = convert_brats_mask(seg23, "brats2023")
    assert m23[2].sum() == 4  # ET=3 in BraTS 2023
    validate_image_mask_pair(np.zeros((4, 32, 32)), m21)


def test_patient_level_split_no_leakage():
    pids = [f"P{i:03d}" for i in range(20)]
    splits = patient_level_split(pids, 0.7, 0.15, 0.15, seed=42)
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["val"]).isdisjoint(splits["test"])
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 20


def test_synthetic_dataloaders():
    with open("configs/default.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["image_size"] = [128, 128]
    cfg["data"]["num_workers"] = 0
    in_ch = cfg["model"]["in_channels"]
    nc = cfg["model"]["num_classes"]
    loaders = build_dataloaders(cfg, force_synthetic=True)
    batch = next(iter(loaders["train"]))
    assert batch["image"].shape[1:] == (in_ch, 128, 128)
    assert batch["mask"].shape[1:] == (nc, 128, 128)
