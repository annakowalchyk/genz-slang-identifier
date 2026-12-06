"""Bag-of-words Multinomial Naive Bayes implementation."""

import itertools
import logging
import math
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from genz_slang.evaluation import binary_metrics
from genz_slang.preprocessing import normalize_text

# Settings compared by tune_naive_bayes; the names match the train-nb CLI options
DEFAULT_ALPHAS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)
NGRAM_OPTIONS = {"unigram": (1, 1), "bigram": (2, 2), "both": (1, 2)}
LOGGER = logging.getLogger(__name__)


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
    LOGGER.debug(
        "Trained Naive Bayes on %d texts (alpha=%s, ngram_range=%s, fit_prior=%s), "
        "vocabulary size %d",
        len(texts),
        alpha,
        ngram_range,
        fit_prior,
        len(model.named_steps["counts"].vocabulary_),
    )
    return model


def tune_naive_bayes(
    texts: list[str],
    labels: list[int],
    groups: list[str] | None = None,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    ngram_names: tuple[str, ...] = tuple(NGRAM_OPTIONS),
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict]:
    """Compare Naive Bayes settings with cross-validation on TRAINING data only.

    For every combination of alpha, n-gram range and prior, the training data is
    split into ``n_splits`` parts; the model is trained on all but one part and
    scored on the held-out part, once per part. Passing ``groups`` (e.g. video
    IDs) keeps each group inside a single part. Returns one dict per setting,
    sorted from best to worst mean F1 on the slang class.
    """
    if groups is not None and len(set(groups)) < n_splits:
        raise ValueError("Grouped cross-validation needs at least n_splits groups")
    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(texts, labels, groups=groups))
    LOGGER.info(
        "Comparing %d Naive Bayes settings with %d-fold cross-validation (%s)",
        len(alphas) * len(ngram_names) * 2,
        n_splits,
        "grouped" if groups is not None else "ungrouped",
    )

    results = []
    for alpha, ngram_name, fit_prior in itertools.product(alphas, ngram_names, (True, False)):
        fold_scores = []
        for fit_rows, check_rows in folds:
            model = train_naive_bayes(
                [texts[i] for i in fit_rows],
                [labels[i] for i in fit_rows],
                alpha=alpha,
                ngram_range=NGRAM_OPTIONS[ngram_name],
                fit_prior=fit_prior,
            )
            predictions = model.predict([texts[i] for i in check_rows]).tolist()
            fold_scores.append(binary_metrics([labels[i] for i in check_rows], predictions))
        results.append(
            {
                "alpha": alpha,
                "ngram_range": ngram_name,
                "uniform_prior": not fit_prior,
                "mean_f1": float(np.mean([s["f1"] for s in fold_scores])),
                "std_f1": float(np.std([s["f1"] for s in fold_scores])),
                "mean_precision": float(np.mean([s["precision"] for s in fold_scores])),
                "mean_recall": float(np.mean([s["recall"] for s in fold_scores])),
            }
        )
    return sorted(results, key=lambda r: r["mean_f1"], reverse=True)


def top_slang_features(model: Pipeline, n: int = 15, min_count: int = 3) -> list[str]:
    """Return the features that most strongly push a prediction toward slang.

    Features are ranked by log P(feature | slang) - log P(feature | non-slang).
    Features seen fewer than ``min_count`` times in training are skipped, since
    a word seen once or twice says little.
    """
    classifier = model.named_steps["classifier"]
    features = model.named_steps["counts"].get_feature_names_out()
    slang = list(classifier.classes_).index(1)
    non_slang = list(classifier.classes_).index(0)
    log_ratio = classifier.feature_log_prob_[slang] - classifier.feature_log_prob_[non_slang]
    times_seen = classifier.feature_count_.sum(axis=0)
    ranked = [i for i in np.argsort(-log_ratio) if times_seen[i] >= min_count]
    return [str(features[i]) for i in ranked[:n]]


def save_model(model: Pipeline, path: str | Path) -> None:
    """Save a fitted model for later CLI evaluation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    LOGGER.info("Saved Naive Bayes model to %s", path)


def load_model(path: str | Path) -> Pipeline:
    """Load a trusted model created by this project; never load untrusted joblib files."""
    LOGGER.info("Loading Naive Bayes model from %s", path)
    return joblib.load(path)
