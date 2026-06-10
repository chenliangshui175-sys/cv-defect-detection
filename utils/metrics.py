"""
Evaluation metrics and visualization utilities for defect detection.
"""

import numpy as np
from pathlib import Path


def compute_iou(box1, box2):
    """Compute IoU between two boxes in [x1, y1, x2, y2] format."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area > 0 else 0


def compute_ap(precisions, recalls):
    """Compute Average Precision using 11-point interpolation."""
    ap = 0
    for t in np.linspace(0, 1, 11):
        prec_at_t = np.max(precisions[recalls >= t]) if np.any(recalls >= t) else 0
        ap += prec_at_t / 11
    return ap


def pixel_accuracy(pred_mask, gt_mask):
    """Compute pixel accuracy for segmentation."""
    correct = (pred_mask == gt_mask).sum()
    total = gt_mask.size
    return correct / total if total > 0 else 0


def dice_coefficient(pred_mask, gt_mask, smooth=1e-6):
    """Compute Dice coefficient for segmentation."""
    intersection = (pred_mask & gt_mask).sum()
    return (2 * intersection + smooth) / (pred_mask.sum() + gt_mask.sum() + smooth)


def print_metric_table(metrics_dict, title="Metrics"):
    """Pretty-print a metrics table."""
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}")
    max_key_len = max(len(k) for k in metrics_dict)
    for k, v in metrics_dict.items():
        if isinstance(v, float):
            print(f"  {k:<{max_key_len}} : {v:.4f}")
        else:
            print(f"  {k:<{max_key_len}} : {v}")
    print(f"{'='*50}\n")
