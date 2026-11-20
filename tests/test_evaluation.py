"""Tests for data validation and performance reporting."""

import pandas as pd
import pytest

from genz_slang.evaluation import binary_metrics, load_labeled_csv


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
