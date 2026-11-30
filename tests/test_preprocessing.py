"""Tests for text preprocessing."""

import pytest

from genz_slang.preprocessing import normalize_text
from genz_slang.preprocessing import needs_review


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


def test_preserve_emojis():
    assert normalize_text("She ate 😭🔥") == "She ate 😭🔥"


def test_remove_zero_width_space():
    assert normalize_text("no\u200b cap") == "no cap"


def test_preserve_emoji_joiner():
    assert normalize_text("👩‍💻") == "👩‍💻"


def test_review_empty_comment():
    assert needs_review("") is True


def test_review_emoji_only_comment():
    assert needs_review("💀💀💀") is True


def test_review_corrupted_comment():
    assert needs_review("Hello �") is True


def test_keep_valid_slang():
    assert needs_review("Bro is cooked 💀") is False


def test_keep_non_slang():
    assert needs_review("Thanks for the video!") is False

