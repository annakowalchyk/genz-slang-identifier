"""Tests for fitting, configuring, and persisting the Naive Bayes model."""

import logging

import numpy as np
import pytest

from genz_slang.naive_bayes import (
    load_model,
    preprocess_for_nb,
    save_model,
    tokenize_for_nb,
    top_slang_features,
    train_naive_bayes,
    tune_naive_bayes,
)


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


def test_naive_bayes_rejects_invalid_alpha() -> None:
    """Reject nonpositive and nonfinite smoothing values."""
    for alpha in [0, -0.5, float("inf"), float("nan")]:
        with pytest.raises(ValueError):
            train_naive_bayes(["no cap", "thank you"], [1, 0], alpha=alpha)


def test_naive_bayes_rejects_empty_data() -> None:
    """Reject an empty training dataset."""
    with pytest.raises(ValueError):
        train_naive_bayes([], [])


def test_naive_bayes_rejects_mismatched_lengths() -> None:
    """Require one label for every training text."""
    with pytest.raises(ValueError):
        train_naive_bayes(["no cap", "thank you"], [1])


def test_naive_bayes_rejects_empty_text() -> None:
    """Reject empty and whitespace-only training texts."""
    for text in ["", "   "]:
        with pytest.raises(ValueError):
            train_naive_bayes([text, "thank you"], [1, 0])


def test_naive_bayes_rejects_invalid_labels() -> None:
    """Reject labels outside the two binary classes."""
    with pytest.raises(ValueError):
        train_naive_bayes(
            ["no cap", "thank you", "great video"],
            [1, 0, 2],
        )


def test_preprocess_for_nb() -> None:
    """Normalize whitespace, apostrophes, and capitalization."""
    assert preprocess_for_nb("  IT’S   GIVING  ") == "it's giving"


def test_tokenize_for_nb() -> None:
    """Preserve slang, single-character words, punctuation, and emojis."""
    tokens = tokenize_for_nb("29:55 she ate u tf up😭😭")
    assert tokens == [
        "29",
        ":",
        "55",
        "she",
        "ate",
        "u",
        "tf",
        "up",
        "😭",
        "😭",
    ]


def test_naive_bayes_unigrams() -> None:
    """Verify that unigram features contain individual tokens."""
    model = train_naive_bayes(
        ["no cap", "thank you"],
        [1, 0],
        ngram_range=(1, 1),
    )
    features = model.named_steps["counts"].get_feature_names_out()

    assert "no" in features
    assert "cap" in features
    assert "no cap" not in features


def test_naive_bayes_bigrams() -> None:
    """Verify that bigram features contain two-token sequences."""
    model = train_naive_bayes(
        ["no cap", "thank you"],
        [1, 0],
        ngram_range=(2, 2),
    )
    features = model.named_steps["counts"].get_feature_names_out()

    assert "no cap" in features
    assert "thank you" in features
    assert "cap" not in features


def test_naive_bayes_combined_ngrams() -> None:
    """Verify that combined features include unigrams and bigrams."""
    model = train_naive_bayes(
        ["no cap", "thank you"],
        [1, 0],
        ngram_range=(1, 2),
    )
    features = model.named_steps["counts"].get_feature_names_out()

    assert "no" in features
    assert "cap" in features
    assert "no cap" in features


def test_naive_bayes_invalid_ngram_range() -> None:
    """Reject invalid n-gram configurations."""
    with pytest.raises(ValueError):
        train_naive_bayes(
            ["no cap", "thank you"],
            [1, 0],
            ngram_range=(2, 1),
        )


def test_naive_bayes_learned_priors() -> None:
    """Verify that learned priors reflect training class frequencies."""
    texts = ["thank you", "great video", "very helpful", "no cap"]
    labels = [0, 0, 0, 1]

    model = train_naive_bayes(texts, labels, fit_prior=True)
    priors = np.exp(model.named_steps["classifier"].class_log_prior_)

    assert np.allclose(priors, [0.75, 0.25])


def test_naive_bayes_uniform_priors() -> None:
    """Verify that uniform priors assign equal class probabilities."""
    texts = ["thank you", "great video", "very helpful", "no cap"]
    labels = [0, 0, 0, 1]

    model = train_naive_bayes(texts, labels, fit_prior=False)
    priors = np.exp(model.named_steps["classifier"].class_log_prior_)

    assert np.allclose(priors, [0.5, 0.5])


def test_tune_naive_bayes_ranks_settings() -> None:
    """Score every setting and sort from best to worst mean F1."""
    texts = ["no cap bro", "lowkey fire fr", "bro ate", "fr fr no cap"] * 3 + [
        "thank you",
        "great recipe",
        "nice video",
        "very helpful",
    ] * 3
    labels = [1] * 12 + [0] * 12
    results = tune_naive_bayes(texts, labels, alphas=(0.1, 1.0), n_splits=3)

    assert len(results) == 2 * 3 * 2  # alphas x n-gram ranges x priors
    scores = [r["mean_f1"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert set(results[0]) >= {"alpha", "ngram_range", "uniform_prior", "mean_f1"}


def test_tune_naive_bayes_rejects_too_few_groups() -> None:
    """Grouped cross-validation needs at least as many groups as folds."""
    with pytest.raises(ValueError):
        train_texts = ["no cap", "thank you"] * 5
        tune_naive_bayes(train_texts, [1, 0] * 5, groups=["a", "b"] * 5, n_splits=5)


def test_top_slang_features() -> None:
    """Rank words seen mostly in slang sentences first."""
    texts = ["no cap bro", "bro fr", "bro ate", "nice video", "nice recipe", "thank you"]
    model = train_naive_bayes(texts, [1, 1, 1, 0, 0, 0], alpha=0.1)
    assert top_slang_features(model, n=1) == ["bro"]
    assert "nice" not in top_slang_features(model, n=5, min_count=1)


def test_save_model_logs_path(tmp_path, caplog) -> None:
    """Log where the trained model is saved."""
    model = train_naive_bayes(["no cap", "thank you"], [1, 0])
    location = tmp_path / "model.joblib"
    with caplog.at_level(logging.INFO, logger="genz_slang.naive_bayes"):
        save_model(model, location)
    assert str(location) in caplog.text
