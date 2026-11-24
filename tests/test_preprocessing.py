"""Tests for text preprocessing."""

import pytest

from genz_slang.preprocessing import normalize_text


def test_strip_whitespace():
    assert normalize_text("  29:55 she ate u tf up😭😭  ") == "29:55 she ate u tf up😭😭"


def test_standardize_apostrophes():
    assert normalize_text("it’s giving") == "it's giving"


def test_excessive_whitespace():
    assert normalize_text("29:55 she   ate u tf up😭😭") == "29:55 she ate u tf up😭😭"


def test_unicode_normalization():
    assert normalize_text("cafe\u0301") == "café"


def test_preserve_slang_features():
    assert normalize_text("29:55 she ate u tf up😭😭") == "29:55 she ate u tf up😭😭"


def test_empty_string():
    assert normalize_text("") == ""


def test_invalid_input():
    with pytest.raises(TypeError):
        normalize_text(123)
