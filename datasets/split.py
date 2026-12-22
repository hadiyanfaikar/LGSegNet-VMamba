from typing import List, Tuple, Dict
import random


def patient_level_split(
    patient_ids: List[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Split patient IDs into train/val/test without slice-level data leakage.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-5:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    unique_ids = sorted(set(patient_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_ids)

    n = len(unique_ids)
    n_train = max(1, int(n * train_ratio)) if n >= 3 else n
    n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_train = max(1, n - 2)
        n_val = 1

    train_ids = unique_ids[:n_train]
    val_ids = unique_ids[n_train : n_train + n_val]
    test_ids = unique_ids[n_train + n_val :]

    return {"train": train_ids, "val": val_ids, "test": test_ids}
