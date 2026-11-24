"""Text normalization for Gen-Z slang classification."""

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

    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()
