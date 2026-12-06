"""Dictionary keyword-matching baseline for sentence-level classification."""

import logging
import re
from pathlib import Path

import pandas as pd

from genz_slang.preprocessing import normalize_text

LOGGER = logging.getLogger(__name__)


def load_lexicon(path: str | Path) -> list[str]:
    """Load nonempty slang terms from a CSV with a ``term`` or ``keyword`` column.

    ``keyword`` is the column name used by the Gen-Z slang dataset's genz_slang.csv.
    """
    frame = pd.read_csv(path)
    column = "term" if "term" in frame.columns else "keyword"
    if column not in frame.columns:
        raise ValueError("Lexicon CSV must contain a 'term' or 'keyword' column")
    terms = sorted({str(t).strip() for t in frame[column].dropna() if str(t).strip()})
    LOGGER.info("Loaded %d dictionary terms from %s", len(terms), path)
    return terms


class KeywordBaseline:
    """Predict slang when any term or phrase occurs in sentence context."""

    def __init__(self, terms: list[str]) -> None:
        """Compile case-insensitive patterns for dictionary terms and phrases."""
        cleaned = [normalize_text(term) for term in terms if term.strip()]
        if not cleaned:
            raise ValueError("At least one nonempty dictionary term is required")
        self.patterns = [
            re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE) for term in cleaned
        ]

    def predict_one(self, text: str) -> int:
        """Predict one label: one for slang, zero for no dictionary match."""
        value = normalize_text(text)
        return int(any(pattern.search(value) for pattern in self.patterns))

    def predict(self, texts: list[str]) -> list[int]:
        """Predict binary labels for a list of sentences."""
        return [self.predict_one(text) for text in texts]
