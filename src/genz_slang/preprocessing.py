"""Lightweight text normalization; refine based on experimental requirements."""


def normalize_text(text: str) -> str:
    """Strip leading/trailing whitespace while preserving slang-relevant casing and punctuation."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return text.strip()
