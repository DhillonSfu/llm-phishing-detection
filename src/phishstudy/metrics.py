"""Classification metrics and threshold selection."""

import numpy as np
from sklearn.metrics import roc_auc_score


def rates(labels: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    """F1, recall, precision and false-positive rate for the positive class."""
    labels, flagged = np.asarray(labels).astype(bool), np.asarray(flagged).astype(bool)
    if labels.shape != flagged.shape:
        raise ValueError(f"Got {labels.size} labels but {flagged.size} predictions")
    if labels.all() or not labels.any():
        raise ValueError("Metrics need both positive and negative examples")
    hits = int((labels & flagged).sum())
    alarms = int((~labels & flagged).sum())
    return {
        "f1": 2 * hits / (labels.sum() + flagged.sum()),
        "recall": hits / labels.sum(),
        "precision": hits / flagged.sum() if flagged.any() else 0.0,
        "fpr": alarms / (~labels).sum(),
    }


def evaluate(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Threshold metrics plus AUROC, which does not depend on the threshold."""
    return {**rates(labels, scores >= threshold), "auroc": float(roc_auc_score(labels, scores))}


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Return the observed score that maximises F1. Ties go to the lowest score."""
    labels, scores = np.asarray(labels).astype(bool), np.asarray(scores)
    candidates = np.unique(scores)
    f1 = [rates(labels, scores >= candidate)["f1"] for candidate in candidates]
    return float(candidates[int(np.argmax(f1))])
