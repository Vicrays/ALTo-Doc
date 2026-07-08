"""Small binary-mask metric helper for public demos."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MaskMetrics:
    iou: float
    precision: float
    recall: float
    f1: float


def compute_binary_mask_metrics(pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> MaskMetrics:
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred={pred.shape}, target={target.shape}")

    pred_bin = pred >= threshold
    target_bin = target >= threshold

    tp = np.logical_and(pred_bin, target_bin).sum()
    fp = np.logical_and(pred_bin, ~target_bin).sum()
    fn = np.logical_and(~pred_bin, target_bin).sum()

    iou = tp / max(tp + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return MaskMetrics(float(iou), float(precision), float(recall), float(f1))


def demo() -> None:
    target = np.array(
        [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=float,
    )
    pred = np.array(
        [
            [0, 0, 1, 1],
            [0, 1, 1, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=float,
    )
    print(compute_binary_mask_metrics(pred, target))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        demo()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
