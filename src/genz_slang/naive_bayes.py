"""Bag-of-words Multinomial Naive Bayes implementation."""

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def train_naive_bayes(texts: list[str], labels: list[int], alpha: float = 0.5) -> Pipeline:
    """Fit bag-of-words Naive Bayes; 0 < alpha < 1 corresponds to Lidstone smoothing."""
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if not texts or len(texts) != len(labels) or len(set(labels)) < 2:
        raise ValueError("Training requires matching, nonempty texts and both binary classes")
    model = Pipeline(
        [("counts", CountVectorizer()), ("classifier", MultinomialNB(alpha=alpha))]
    )
    model.fit(texts, labels)
    return model


def save_model(model: Pipeline, path: str | Path) -> None:
    """Save a fitted model for later CLI evaluation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str | Path) -> Pipeline:
    """Load a trusted model created by this project; never load untrusted joblib files."""
    return joblib.load(path)
