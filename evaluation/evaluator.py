from collections import defaultdict
from typing import Dict, Any, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from evaluation.metrics import REGION_NAMES, compute_binary_metrics


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    multi_label: bool = True,
    compute_surface: bool = True,
) -> Dict[str, Any]:
    """Run full evaluation returning per-class, mean, and per-patient results."""
    model.eval()
    per_class_records: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    per_patient_records: Dict[str, List[float]] = defaultdict(list)

    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        patient_ids = batch.get("patient_id", ["unknown"] * images.shape[0])

        logits = model(images)
        if multi_label:
            preds = (torch.sigmoid(logits).cpu().numpy() >= threshold).astype(np.uint8)
        else:
            cls_idx = torch.argmax(torch.softmax(logits, dim=1), dim=1).cpu().numpy()
            preds = np.stack([(cls_idx == c).astype(np.uint8) for c in range(logits.shape[1])], axis=1)
        targs = (masks.cpu().numpy() >= 0.5).astype(np.uint8)

        num_classes = preds.shape[1]
        names = REGION_NAMES[:num_classes] if num_classes <= len(REGION_NAMES) else tuple(f"C{i}" for i in range(num_classes))

        for b in range(preds.shape[0]):
            sample_dices = []
            for c, cname in enumerate(names):
                m = compute_binary_metrics(preds[b, c], targs[b, c], compute_surface=compute_surface)
                per_class_records[cname].append(m)
                sample_dices.append(m["dice"])
            pid = str(patient_ids[b])
            per_patient_records[pid].append(float(np.mean(sample_dices)))

    metric_keys = ["dice", "iou", "precision", "recall", "sensitivity", "specificity", "hd95", "asd"]
    per_class_summary: Dict[str, Dict[str, float]] = {}
    for cname, recs in per_class_records.items():
        per_class_summary[cname] = {k: float(np.mean([r[k] for r in recs])) for k in metric_keys}

    mean_summary = {
        k: float(np.mean([per_class_summary[c][k] for c in per_class_summary]))
        for k in metric_keys
    } if per_class_summary else {k: 0.0 for k in metric_keys}

    per_patient_summary = {
        pid: float(np.mean(scores)) for pid, scores in per_patient_records.items()
    }

    return {
        "per_class": per_class_summary,
        "mean": mean_summary,
        "per_patient": per_patient_summary,
    }
