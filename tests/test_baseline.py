"""Tests for keyword matching and preprocessing."""

import logging

import pandas as pd
import pytest

from genz_slang.baseline import KeywordBaseline, load_lexicon
from genz_slang.preprocessing import normalize_text


def test_keyword_matching_is_case_insensitive() -> None:
    """Match phrases while ignoring case."""
    model = KeywordBaseline(["lowkey", "no cap"])
    assert model.predict_one("That was LOWKEY impressive") == 1
    assert model.predict_one("No cap, that was amazing") == 1
    assert model.predict_one("The weather is nice") == 0


def test_keyword_matching_avoids_substrings() -> None:
    """Do not detect slang inside longer words."""
    model = KeywordBaseline(["cap"])
    assert model.predict_one("capital city") == 0
    assert model.predict_one("No cap") == 1


def test_empty_lexicon_fails() -> None:
    """Reject dictionaries containing no usable entries."""
    with pytest.raises(ValueError):
        KeywordBaseline([])


def test_preprocessing_preserves_meaningful_punctuation() -> None:
    """Strip whitespace without dropping emoji or punctuation."""
    assert normalize_text("  no cap! 🔥  ") == "no cap! 🔥"


def test_keyword_matching_normalizes_apostrophes() -> None:
    """Match slang phrases regardless of apostrophe style."""
    model = KeywordBaseline(["it’s giving"])
    assert model.predict_one("it's giving") == 1
    assert model.predict_one("it’s giving") == 1


def test_keyword_matching_normalizes_whitespace() -> None:
    """Match slang phrases regardless of excessive whitespace."""
    model = KeywordBaseline(["no    cap"])
    assert model.predict_one("no cap") == 1
    assert model.predict_one("no    cap") == 1


def test_load_lexicon_accepts_keyword_column(tmp_path) -> None:
    """Read genz_slang.csv, which names its column 'keyword' instead of 'term'."""
    path = tmp_path / "genz_slang.csv"
    pd.DataFrame({"keyword": ["Bet", "cap", None], "description": ["yes", "lie", "x"]}).to_csv(
        path, index=False
    )
    assert load_lexicon(path) == ["Bet", "cap"]


def test_load_lexicon_requires_term_column(tmp_path) -> None:
    """Reject a CSV with neither a 'term' nor a 'keyword' column."""
    path = tmp_path / "words.csv"
    pd.DataFrame({"word": ["cap"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_lexicon(path)


def test_load_lexicon_logs_term_count(tmp_path, caplog) -> None:
    """Log how many dictionary terms were loaded."""
    path = tmp_path / "lexicon.csv"
    pd.DataFrame({"term": ["no cap", "slay", "fr"]}).to_csv(path, index=False)
    with caplog.at_level(logging.INFO, logger="genz_slang.baseline"):
        load_lexicon(path)
    assert "Loaded 3 dictionary terms" in caplog.text
