"""Consistent metrics for both baseline and statistical classifiers."""

import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

LOGGER = logging.getLogger(__name__)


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
    LOGGER.info("Loaded %d labeled rows from %s (%d slang)", len(frame), path, int(labels.sum()))
    return frame["text"].astype(str).tolist(), labels.astype(int).tolist()


def save_predictions(
    texts: list[str], labels: list[int], predictions: list[int], path: str | Path
) -> None:
    """Write each sentence with its true label and prediction, for error analysis."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"text": texts, "label": labels, "prediction": predictions})
    frame["correct"] = frame["label"] == frame["prediction"]
    frame.to_csv(path, index=False)
    LOGGER.info("Saved %d predictions to %s", len(frame), path)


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


def comprehensive_metrics(true_labels: list[int], predictions: list[int]) -> dict:
    """Calculate comprehensive evaluation metrics for binary classification."""

    metrics = binary_metrics(true_labels, predictions)

    metrics["macro_f1"] = float(
        f1_score(true_labels, predictions, average="macro", labels=[0, 1], zero_division=0)
    )

    metrics["weighted_f1"] = float(
        f1_score(true_labels, predictions, average="weighted", labels=[0, 1], zero_division=0)
    )

    metrics["confusion_matrix"] = confusion_matrix(true_labels, predictions, labels=[0, 1]).tolist()

    metrics["classification_report"] = classification_report(
        true_labels,
        predictions,
        labels=[0, 1],
        target_names=["Non-slang", "Gen Z slang"],
        output_dict=True,
        zero_division=0,
    )

    return metrics


def majority_class_baseline(train_labels: list[int], test_labels: list[int]) -> dict:
    """Evaluate a classifier that always predicts the majority training class."""

    if not train_labels or not test_labels:
        raise ValueError("Training and testing labels cannot be empty")

    if any(label not in (0, 1) for label in train_labels + test_labels):
        raise ValueError("Labels must be exactly zero or one")

    majority_class = max([0, 1], key=train_labels.count)

    predictions = [majority_class] * len(test_labels)

    return comprehensive_metrics(test_labels, predictions)
