from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

N_CLASSES = 3


@dataclass(frozen=True)
class ClassificationMetrics:
    """Container for the metric values of a single evaluation."""

    auc_macro: float
    auprc_macro: float
    balanced_accuracy: float
    f1_macro: float
    brier_multi: float
    ece: float

    def to_dict(self) -> dict[str, float]:
        return {
            "auc_macro": self.auc_macro,
            "auprc_macro": self.auprc_macro,
            "balanced_accuracy": self.balanced_accuracy,
            "f1_macro": self.f1_macro,
            "brier_multi": self.brier_multi,
            "ece": self.ece,
        }


def _multiclass_brier(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    scores = []
    for k in range(N_CLASSES):
        scores.append(brier_score_loss((y_true == k).astype(int), y_proba[:, k]))
    return float(np.mean(scores))


def _expected_calibration_error(
    y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10
) -> float:
    confidences = y_proba.max(axis=1)
    predictions = y_proba.argmax(axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        # Include right edge in the last bin
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        avg_conf = confidences[mask].mean()
        avg_acc = accuracies[mask].mean()
        ece += (mask.sum() / n) * abs(avg_conf - avg_acc)
    return float(ece)


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> ClassificationMetrics:
    if y_proba.ndim != 2 or y_proba.shape[1] != N_CLASSES:
        raise ValueError(f"y_proba must have shape (n, {N_CLASSES}), got {y_proba.shape}")
    if y_true.ndim != 1 or len(y_true) != len(y_proba):
        raise ValueError("y_true and y_proba must have the same length")

    y_pred = y_proba.argmax(axis=1)

    # AUC macro one-vs-rest. roc_auc_score handles the multi-class case directly.
    try:
        auc_macro = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
    except ValueError:
        # Happens if a class is missing from y_true in the bootstrap resample
        auc_macro = float("nan")

    # AUPRC macro: compute per-class then average
    auprcs = []
    for k in range(N_CLASSES):
        y_bin = (y_true == k).astype(int)
        if y_bin.sum() == 0:
            continue
        auprcs.append(average_precision_score(y_bin, y_proba[:, k]))
    auprc_macro = float(np.mean(auprcs)) if auprcs else float("nan")

    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    f1m = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    brier = _multiclass_brier(y_true, y_proba)
    ece = _expected_calibration_error(y_true, y_proba)

    return ClassificationMetrics(
        auc_macro=auc_macro,
        auprc_macro=auprc_macro,
        balanced_accuracy=bal_acc,
        f1_macro=f1m,
        brier_multi=brier,
        ece=ece,
    )


def confusion_matrix_3class(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return the 3x3 confusion matrix with rows=true, cols=pred."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
