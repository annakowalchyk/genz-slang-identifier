"""Consistent metrics for both baseline and statistical classifiers."""

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def load_labeled_csv(path: str) -> tuple[list[str], list[int]]:
    """Read a CSV with ``text`` and binary ``label`` columns and validate labels."""
    frame = pd.read_csv(path)
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError("Labeled CSV must contain 'text' and 'label' columns")
    if frame[["text", "label"]].isna().any().any():
        raise ValueError("Labeled CSV cannot contain missing text or labels")
    labels = pd.to_numeric(frame["label"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("Labels must be exactly zero or one")
    return frame["text"].astype(str).tolist(), labels.astype(int).tolist()


def binary_metrics(true_labels: list[int], predictions: list[int]) -> dict[str, float]:
    """Calculate binary precision, recall, F1, and accuracy (positive class = 1)."""
    if not true_labels or len(true_labels) != len(predictions):
        raise ValueError("Nonempty true labels and predictions must have matching lengths")
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predictions, average="binary", zero_division=0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy_score(true_labels, predictions)),
    }
