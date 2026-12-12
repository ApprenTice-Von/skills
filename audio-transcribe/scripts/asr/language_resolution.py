from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.asr.chunking.types import SAMPLE_RATE
from scripts.import_compat import clear_optional_aliases, describe_import_error
from scripts.model_identity import validate_model
from scripts.process_logging import get_logger

LANGUAGE_CONFIDENCE_THRESHOLD = 0.8

logger = get_logger(__name__)


def _is_language_code(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value == value.lower()
        and not any(char.isspace() or char == ":" for char in value)
    )


def _is_probability(value: Any) -> bool:
    return type(value) in (int, float) and 0.0 <= value <= 1.0


@dataclass(frozen=True)
class LanguageDetection:
    top_language: str
    top_probability: float
    probabilities: dict[str, float]

    def __post_init__(self) -> None:
        if (
            not _is_language_code(self.top_language)
            or not _is_probability(self.top_probability)
            or not isinstance(self.probabilities, dict)
            or not self.probabilities
            or any(
                not _is_language_code(code) or not _is_probability(probability)
                for code, probability in self.probabilities.items()
            )
            or self.probabilities.get(self.top_language) != self.top_probability
            or max(self.probabilities.values()) != self.top_probability
        ):
            raise ValueError("Invalid language identification distribution.")


def _label_code(label: str) -> str:
    return label.split(":", 1)[0].strip().lower()


def detect_language_distribution(samples: Any, model_dir: Path) -> LanguageDetection:
    validate_model("language-id", model_dir)
    clear_optional_aliases()
    try:
        import torch
        from speechbrain.inference.classifiers import EncoderClassifier
    except ImportError as exc:
        raise RuntimeError(
            describe_import_error("speechbrain.inference.classifiers", exc)
        ) from exc
    clear_optional_aliases()
    classifier = EncoderClassifier.from_hparams(
        source=str(model_dir),
        overrides={"pretrained_path": str(model_dir)},
        run_opts={"device": "cpu"},
    )
    if classifier is None:
        raise RuntimeError("Language identification model could not be loaded.")
    signal = torch.from_numpy(samples[: 60 * SAMPLE_RATE]).unsqueeze(0)
    encoder = getattr(getattr(classifier, "hparams", None), "label_encoder", None)
    index_labels = getattr(encoder, "ind2lab", None)
    try:
        posterior, score, _, labels = classifier.classify_batch(signal)
        if index_labels is None:
            # 仅提供 top 结果的测试替身也可走同一解析流程。
            if not isinstance(labels, (list, tuple)) or not labels:
                raise ValueError("Language identification did not return a label.")
            language = _label_code(labels[0])
            probability = float(score.reshape(-1)[0].exp().item())
            return LanguageDetection(language, probability, {language: probability})

        values = posterior.reshape(-1).exp().tolist()
        if not isinstance(index_labels, Mapping) or len(index_labels) != len(values):
            raise ValueError("Language labels do not match the posterior.")
        probabilities = {
            _label_code(index_labels[index]): float(value)
            for index, value in enumerate(values)
        }
        if len(probabilities) != len(values):
            raise ValueError("Duplicate language codes in the posterior.")
        top_language = min(
            probabilities.items(), key=lambda entry: (-entry[1], entry[0])
        )[0]
        return LanguageDetection(
            top_language, probabilities[top_language], probabilities
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "Language identification returned an invalid result."
        ) from exc


def normalize_language_detection(raw: str | LanguageDetection) -> LanguageDetection:
    if isinstance(raw, LanguageDetection):
        return raw
    language = raw.strip().lower()
    return LanguageDetection(language, 1.0, {language: 1.0})


def best_language_in(
    detection: LanguageDetection, languages: Collection[str]
) -> tuple[str, float] | None:
    return min(
        (
            (language, probability)
            for language, probability in detection.probabilities.items()
            if language in languages
        ),
        key=lambda entry: (-entry[1], entry[0]),
        default=None,
    )


def _unsupported_qwen_language(
    language: str, qwen_languages: Collection[str]
) -> ValueError:
    supported = ", ".join(sorted(qwen_languages))
    return ValueError(
        f"Qwen3-ASR does not support language '{language}'. Supported: {supported}."
    )


def resolve_provider_and_language(
    *,
    requested_provider: str | None,
    explicit_language: str | None,
    detection: LanguageDetection | None,
    qwen_ready: Callable[[], bool],
    whisper_ready: Callable[[], bool],
    supported_providers: Collection[str],
    qwen_languages: Collection[str],
) -> tuple[str, str]:
    if requested_provider is not None and requested_provider not in supported_providers:
        raise ValueError(f"Unsupported transcription provider: {requested_provider}")
    unavailable = (
        "No transcription Provider is ready. Install Qwen3-ASR or faster-whisper first."
    )
    if explicit_language is not None:
        language = explicit_language.strip().lower()
        if not language:
            raise ValueError("Resolved language must not be empty.")
        if requested_provider is not None:
            if requested_provider == "qwen3-asr" and language not in qwen_languages:
                raise _unsupported_qwen_language(language, qwen_languages)
            return requested_provider, language
        if language in qwen_languages and qwen_ready():
            return "qwen3-asr", language
        if whisper_ready():
            return "faster-whisper", language
        raise RuntimeError(unavailable)

    if detection is None:
        raise ValueError("Automatic language resolution requires a language detection.")
    language, probability = detection.top_language, detection.top_probability
    low_confidence = probability < LANGUAGE_CONFIDENCE_THRESHOLD
    is_qwen_ready = (
        qwen_ready()
        if requested_provider is None
        else requested_provider == "qwen3-asr"
    )
    is_whisper_ready = (
        whisper_ready()
        if requested_provider is None
        else requested_provider == "faster-whisper"
    )
    if not (is_qwen_ready or is_whisper_ready):
        raise RuntimeError(unavailable)

    if is_qwen_ready and language in qwen_languages:
        provider = "qwen3-asr"
    else:
        provider = "faster-whisper"
        if is_qwen_ready and (low_confidence or not is_whisper_ready):
            best = best_language_in(detection, qwen_languages)
            if best is not None:
                reason = "provider_supported_languages"
                if requested_provider is None:
                    reason = (
                        "low_confidence_unsupported_language"
                        if is_whisper_ready
                        else "only_qwen_ready"
                    )
                logger.warning(
                    "Language resolved: provider=qwen3-asr raw_language=%s "
                    "raw_probability=%.3f selected_language=%s "
                    "selected_probability=%.3f reason=%s",
                    language,
                    probability,
                    *best,
                    reason,
                )
                return "qwen3-asr", best[0]
            if not is_whisper_ready:
                raise _unsupported_qwen_language(language, qwen_languages)

    logger.log(
        logging.WARNING if low_confidence else logging.INFO,
        "Language resolved: provider=%s language=%s probability=%.3f",
        provider,
        language,
        probability,
    )
    return provider, language
