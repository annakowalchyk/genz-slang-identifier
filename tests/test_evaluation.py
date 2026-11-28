"""Tests for data validation and performance reporting."""

import pandas as pd
import pytest

from genz_slang.evaluation import (
    binary_metrics,
    comprehensive_metrics,
    load_labeled_csv,
    majority_class_baseline,
    save_predictions,
)


def test_binary_metrics_perfect() -> None:
    """Return perfect scores for perfect predictions."""
    scores = binary_metrics([1, 0, 1, 0], [1, 0, 1, 0])
    assert all(value == 1.0 for value in scores.values())


def test_invalid_data_labels(tmp_path) -> None:
    """Reject other labels rather than silently converting them."""
    path = tmp_path / "sample.csv"
    pd.DataFrame({"text": ["Example"], "label": [2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="zero or one"):
        load_labeled_csv(str(path))


def test_comprehensive_metrics() -> None:
    """Verify comprehensive metrics for mixed predictions."""
    scores = comprehensive_metrics([0, 0, 0, 1, 1], [0, 0, 1, 1, 0])

    assert scores["precision"] == pytest.approx(0.5)
    assert scores["recall"] == pytest.approx(0.5)
    assert scores["f1"] == pytest.approx(0.5)
    assert scores["accuracy"] == pytest.approx(0.6)
    assert scores["macro_f1"] == pytest.approx(0.5833333333)
    assert scores["weighted_f1"] == pytest.approx(0.6)
    assert scores["confusion_matrix"] == [[2, 1], [1, 1]]


def test_comprehensive_metrics_perfect() -> None:
    """Verify comprehensive metrics for perfect predictions."""
    scores = comprehensive_metrics([0, 1, 0, 1], [0, 1, 0, 1])

    assert scores["macro_f1"] == 1.0
    assert scores["weighted_f1"] == 1.0
    assert scores["confusion_matrix"] == [[2, 0], [0, 2]]


def test_classification_report() -> None:
    """Verify that the report contains metrics for both classes."""
    scores = comprehensive_metrics([0, 0, 0, 1, 1], [0, 0, 1, 1, 0])

    report = scores["classification_report"]

    assert report["Non-slang"]["support"] == 3
    assert report["Gen Z slang"]["support"] == 2
    assert report["Gen Z slang"]["f1-score"] == pytest.approx(0.5)


def test_majority_class_baseline() -> None:
    """Verify evaluation when the majority class is non-slang."""
    scores = majority_class_baseline([0, 0, 0, 0, 1], [0, 0, 0, 1, 1])

    assert scores["accuracy"] == pytest.approx(0.6)
    assert scores["precision"] == 0.0
    assert scores["recall"] == 0.0
    assert scores["f1"] == 0.0
    assert scores["macro_f1"] == pytest.approx(0.375)
    assert scores["weighted_f1"] == pytest.approx(0.45)
    assert scores["confusion_matrix"] == [[3, 0], [2, 0]]


def test_majority_class_uses_training_labels() -> None:
    """Determine the majority class from training labels only."""
    scores = majority_class_baseline([1, 1, 1, 0], [0, 0, 0, 1])

    assert scores["confusion_matrix"] == [[0, 3], [0, 1]]
    assert scores["accuracy"] == pytest.approx(0.25)


def test_comprehensive_metrics_empty() -> None:
    """Reject empty evaluation inputs."""
    with pytest.raises(ValueError):
        comprehensive_metrics([], [])


def test_comprehensive_metrics_mismatched_lengths() -> None:
    """Reject inputs with different lengths."""
    with pytest.raises(ValueError):
        comprehensive_metrics([0, 1], [0])


def test_majority_class_empty() -> None:
    """Reject empty training or testing labels."""
    with pytest.raises(ValueError):
        majority_class_baseline([], [0, 1])

    with pytest.raises(ValueError):
        majority_class_baseline([0, 1], [])


def test_majority_class_invalid_labels() -> None:
    """Reject labels outside the binary classes."""
    with pytest.raises(ValueError):
        majority_class_baseline([0, 1, 2], [0, 1])

    with pytest.raises(ValueError):
        majority_class_baseline([0, 1], [0, 2])


def test_save_predictions(tmp_path) -> None:
    """Write one row per sentence with its label, prediction and correctness."""
    path = tmp_path / "out" / "predictions.csv"
    save_predictions(["no cap", "hello"], [1, 0], [1, 1], path)
    frame = pd.read_csv(path)
    assert frame["text"].tolist() == ["no cap", "hello"]
    assert frame["correct"].tolist() == [True, False]
