"""Tests for fitting and persisting the starter Naive Bayes model."""

import pytest

from genz_slang.naive_bayes import load_model, save_model, train_naive_bayes


def test_naive_bayes_fit_and_reload(tmp_path) -> None:
    """Train, serialize, reload, and predict on a tiny synthetic set."""
    texts = ["lowkey fire", "no cap", "sunny weather", "beautiful garden"]
    labels = [1, 1, 0, 0]
    model = train_naive_bayes(texts, labels, alpha=0.5)
    location = tmp_path / "model.joblib"
    save_model(model, location)
    loaded = load_model(location)
    assert len(loaded.predict(["lowkey", "garden"])) == 2


def test_naive_bayes_rejects_one_class() -> None:
    """Require both classes to make training meaningful."""
    with pytest.raises(ValueError):
        train_naive_bayes(["example"], [1])
