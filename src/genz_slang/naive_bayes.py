"""Bag-of-words Multinomial Naive Bayes implementation."""

import math
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from genz_slang.preprocessing import normalize_text


def preprocess_for_nb(text: str) -> str:
    """Normalize text and lowercase it for Naive Bayes feature extraction."""
    return normalize_text(text).lower()


def tokenize_for_nb(text: str) -> list[str]:
    """Tokenize text while preserving contractions, emojis, and punctuation."""
    return re.findall(r"\w+(?:'\w+)*|[^\w\s]", text)


def train_naive_bayes(
    texts: list[str],
    labels: list[int],
    alpha: float = 0.5,
    ngram_range: tuple[int, int] = (1, 1),
    fit_prior: bool = True,
) -> Pipeline:
    """Fit Naive Bayes with configurable n-grams and class priors."""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")

    if not texts or len(texts) != len(labels):
        raise ValueError("Training requires matching, nonempty texts and labels")

    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Training texts must be nonempty strings")

    if set(labels) != {0, 1}:
        raise ValueError("Training requires both binary classes")

    if ngram_range not in ((1, 1), (1, 2), (2, 2)):
        raise ValueError("ngram_range must be (1, 1), (1, 2), or (2, 2)")

    if not isinstance(fit_prior, bool):
        raise ValueError("fit_prior must be a boolean")

    model = Pipeline(
        [
            (
                "counts",
                CountVectorizer(
                    preprocessor=preprocess_for_nb,
                    tokenizer=tokenize_for_nb,
                    token_pattern=None,
                    ngram_range=ngram_range,
                ),
            ),
            (
                "classifier",
                MultinomialNB(alpha=alpha, fit_prior=fit_prior),
            ),
        ]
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
