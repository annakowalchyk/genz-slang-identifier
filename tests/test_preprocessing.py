"""Tests for text preprocessing."""

import pytest

from genz_slang.preprocessing import needs_review, normalize_text


def test_strip_whitespace():
    """Remove leading and trailing whitespace."""
    assert normalize_text("  29:55 she ate u tf up😭😭  ") == "29:55 she ate u tf up😭😭"


def test_standardize_apostrophes():
    """Convert curly apostrophes to straight ones."""
    assert normalize_text("it’s giving") == "it's giving"


def test_excessive_whitespace():
    """Collapse repeated spaces into one."""
    assert normalize_text("29:55 she   ate u tf up😭😭") == "29:55 she ate u tf up😭😭"


def test_unicode_normalization():
    """Combine a letter and accent mark into a single character."""
    assert normalize_text("café") == "café"


def test_preserve_slang_features():
    """Leave slang, timestamps, and emojis unchanged."""
    assert normalize_text("29:55 she ate u tf up😭😭") == "29:55 she ate u tf up😭😭"


def test_empty_string():
    """Return an empty string unchanged."""
    assert normalize_text("") == ""


def test_invalid_input():
    """Reject input that is not a string."""
    with pytest.raises(TypeError):
        normalize_text(123)


def test_preserve_emojis():
    """Keep emojis, since they can signal slang."""
    assert normalize_text("She ate 😭🔥") == "She ate 😭🔥"


def test_remove_zero_width_space():
    """Remove invisible zero-width spaces."""
    assert normalize_text("no​ cap") == "no cap"


def test_preserve_emoji_joiner():
    """Keep the joiner that builds multi-part emojis."""
    assert normalize_text("👩‍💻") == "👩‍💻"


def test_review_empty_comment():
    """Flag empty comments for review."""
    assert needs_review("") is True


def test_review_emoji_only_comment():
    """Flag comments with no letters or numbers for review."""
    assert needs_review("💀💀💀") is True


def test_review_corrupted_comment():
    """Flag comments containing the Unicode replacement character."""
    assert needs_review("Hello �") is True


def test_keep_valid_slang():
    """Do not flag ordinary slang comments."""
    assert needs_review("Bro is cooked 💀") is False


def test_keep_non_slang():
    """Do not flag ordinary non-slang comments."""
    assert needs_review("Thanks for the video!") is False
