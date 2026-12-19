import unicodedata

TEXT_NORMALIZATION_POLICY = {"unicode_normalization": "NFKC"}


def normalize_transcript_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text)
