from functools import cache
from importlib.metadata import version

from lingua import IsoCode639_1, Language, LanguageDetector, LanguageDetectorBuilder

LANGUAGES = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)


def detection_policy() -> dict[str, object]:
    return {
        "engine": "lingua",
        "version": version("lingua-language-detector"),
        "languages": list(LANGUAGES),
        "accuracy": "high",
    }


@cache
def _detector() -> LanguageDetector:
    languages = [
        Language.from_iso_code_639_1(IsoCode639_1.from_str(code)) for code in LANGUAGES
    ]
    return LanguageDetectorBuilder.from_languages(*languages).build()


def detect_language(text: str) -> str:
    language = _detector().detect_language_of(text)
    return language.iso_code_639_1.name.lower() if language is not None else "und"
