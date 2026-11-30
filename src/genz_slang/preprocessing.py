
"""Text preprocessing for Gen-Z slang classification."""

import re
import unicodedata


def normalize_text(text: str) -> str:
    """Normalize text while preserving slang-relevant features."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # Standardize apostrophes
    text = text.replace("’", "'").replace("‘", "'")

    # Remove BOM and zero-width space, but preserve emoji joiners
    text = text.replace("\ufeff", "")
    text = text.replace("\u200b", "")

    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def needs_review(text: str) -> bool:
    """Flag empty, corrupted, or emoji-only comments for review."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    text = normalize_text(text)

    if not text:
        return True

    # Unicode replacement character suggests corrupted text
    if "\ufffd" in text:
        return True

    # Flag comments without letters or numbers for manual review
    if not any(char.isalnum() for char in text):
        return True

    return False
