from typing import Dict, List, Tuple
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt

REGION_NAMES = ("WT", "TC", "ET")


def _surface_distances(pred: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    """Compute HD95 and Average Surface Distance (ASD) between binary 2D masks."""
    pred_b = pred.astype(bool)
    targ_b = target.astype(bool)
    if not np.any(pred_b) and not np.any(targ_b):
        return 0.0, 0.0
    if not np.any(pred_b) or not np.any(targ_b):
        h, w = pred.shape
        max_dist = float(np.hypot(h, w))
        return max_dist, max_dist

    pred_border = np.logical_xor(pred_b, binary_erosion(pred_b))
    targ_border = np.logical_xor(targ_b, binary_erosion(targ_b))
    if not np.any(pred_border):
        pred_border = pred_b
    if not np.any(targ_border):
        targ_border = targ_b

    dt_targ = distance_transform_edt(~targ_border)
    dt_pred = distance_transform_edt(~pred_border)
    d_p2t = dt_targ[pred_border]
    d_t2p = dt_pred[targ_border]
    all_dists = np.concatenate([d_p2t, d_t2p])
    hd95 = float(np.percentile(all_dists, 95))
    asd = float(np.mean(all_dists))
    return hd95, asd


def compute_binary_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    compute_surface: bool = True,
    eps: float = 1e-7,
) -> Dict[str, float]:
    """Compute segmentation metrics for a single binary mask pair (excluding background inflation)."""
    p = pred.astype(bool)
    t = target.astype(bool)

    tp = float(np.logical_and(p, t).sum())
    fp = float(np.logical_and(p, ~t).sum())
    fn = float(np.logical_and(~p, t).sum())
    tn = float(np.logical_and(~p, ~t).sum())

    if tp + fp + fn == 0:
        dice = 1.0
        iou = 1.0
        precision = 1.0
        recall = 1.0
    else:
        dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
        iou = (tp + eps) / (tp + fp + fn + eps)
        precision = (tp + eps) / (tp + fp + eps)
        recall = (tp + eps) / (tp + fn + eps)

    specificity = (tn + eps) / (tn + fp + eps)
    hd95, asd = _surface_distances(p, t) if compute_surface else (0.0, 0.0)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "sensitivity": float(recall),
        "specificity": float(specificity),
        "hd95": float(hd95),
        "asd": float(asd),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def evaluate_batch_predictions(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    multi_label: bool = True,
    compute_surface: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Evaluate a batch of logits/targets per region (WT, TC, ET) and mean."""
    if multi_label:
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        preds = (probs >= threshold).astype(np.uint8)
        targs = (targets.detach().cpu().numpy() >= 0.5).astype(np.uint8)
    else:
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        pred_cls = np.argmax(probs, axis=1)
        num_classes = logits.shape[1]
        preds = np.stack([(pred_cls == c).astype(np.uint8) for c in range(num_classes)], axis=1)
        if targets.ndim == logits.ndim:
            targs = (targets.detach().cpu().numpy() >= 0.5).astype(np.uint8)
        else:
            t_np = targets.detach().cpu().numpy()
            targs = np.stack([(t_np == c).astype(np.uint8) for c in range(num_classes)], axis=1)

    num_classes = preds.shape[1]
    names = REGION_NAMES[:num_classes] if num_classes <= len(REGION_NAMES) else tuple(f"C{i}" for i in range(num_classes))

    per_class: Dict[str, List[Dict[str, float]]] = {n: [] for n in names}
    for b in range(preds.shape[0]):
        for c, cname in enumerate(names):
            per_class[cname].append(
                compute_binary_metrics(preds[b, c], targs[b, c], compute_surface=compute_surface)
            )

    summary: Dict[str, Dict[str, float]] = {}
    metric_keys = ["dice", "iou", "precision", "recall", "sensitivity", "specificity", "hd95", "asd"]
    for cname in names:
        summary[cname] = {
            k: float(np.mean([m[k] for m in per_class[cname]])) for k in metric_keys
        }

    summary["mean"] = {
        k: float(np.mean([summary[cname][k] for cname in names])) for k in metric_keys
    }
    return summary
