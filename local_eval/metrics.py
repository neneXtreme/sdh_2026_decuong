"""Cac chi so danh gia phan doan polyp tren mot anh."""
from __future__ import annotations

from typing import Dict

import torch

from .config import SMOOTH, THRESHOLD


def compute_metrics(
    probs: torch.Tensor,
    target: torch.Tensor,
    threshold: float = THRESHOLD,
    smooth: float = SMOOTH,
) -> Dict[str, float]:
    """Tinh Dice, IoU, Precision, Recall, Specificity, MAE va TP/FP/FN/TN.

    probs: xac suat sau sigmoid, cung kich thuoc voi target (da o do phan giai goc).
    target: mask nhi phan {0, 1}.
    """
    if probs.shape != target.shape:
        raise ValueError(f"probs shape {tuple(probs.shape)} != target shape {tuple(target.shape)}")

    pred = (probs > threshold).to(torch.float64)
    tgt = target.to(torch.float64)

    tp = float((pred * tgt).sum().item())
    fp = float((pred * (1.0 - tgt)).sum().item())
    fn = float(((1.0 - pred) * tgt).sum().item())
    tn = float(((1.0 - pred) * (1.0 - tgt)).sum().item())

    return {
        "dice": (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth),
        "iou": (tp + smooth) / (tp + fp + fn + smooth),
        "precision": (tp + smooth) / (tp + fp + smooth),
        "recall": (tp + smooth) / (tp + fn + smooth),
        "specificity": (tn + smooth) / (tn + fp + smooth),
        "mae": torch.abs(probs.to(torch.float32) - target.to(torch.float32)).mean().item(),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }
