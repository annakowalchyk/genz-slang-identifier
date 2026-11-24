"""Tests for keyword matching and preprocessing."""

import pytest

from genz_slang.baseline import KeywordBaseline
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
