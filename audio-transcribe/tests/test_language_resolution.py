import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from scripts.asr import language_resolution as language_id
from scripts.asr.language_resolution import (
    LanguageDetection,
    detect_language_distribution,
    normalize_language_detection,
    resolve_provider_and_language,
)


def resolve(detection=None, *, provider=None, explicit=None, qwen=True, whisper=True):
    return resolve_provider_and_language(
        requested_provider=provider,
        explicit_language=explicit,
        detection=detection,
        qwen_ready=lambda: qwen,
        whisper_ready=lambda: whisper,
        supported_providers=("qwen3-asr", "faster-whisper"),
        qwen_languages={"zh", "en"},
    )


@pytest.mark.parametrize(("raw", "probability"), [("cy", 0.355), ("tk", 0.161)])
@pytest.mark.parametrize(
    ("provider", "reason"),
    [
        ("qwen3-asr", "provider_supported_languages"),
        (None, "low_confidence_unsupported_language"),
    ],
)
def test_noisy_chinese_uses_best_supported_language(
    raw, probability, provider, reason, caplog
):
    detection = LanguageDetection(
        raw, probability, {raw: probability, "zh": 0.12, "en": 0.1}
    )
    assert resolve(detection, provider=provider) == ("qwen3-asr", "zh")
    assert f"raw_language={raw} raw_probability={probability:.3f}" in caplog.text
    assert (
        f"selected_language=zh selected_probability=0.120 reason={reason}"
        in caplog.text
    )
    assert caplog.records[-1].levelname == "WARNING"


@pytest.mark.parametrize("score", [0.8, 0.95])
def test_confident_unsupported_language_uses_whisper_if_ready(score, caplog):
    detection = LanguageDetection("uk", score, {"uk": score, "zh": 0.03})
    with caplog.at_level("INFO"):
        assert resolve(detection) == ("faster-whisper", "uk")
    assert caplog.records[-1].levelname == "INFO"
    assert resolve(detection, whisper=False) == ("qwen3-asr", "zh")
    assert "reason=only_qwen_ready" in caplog.text
    assert resolve(detection, provider="qwen3-asr") == ("qwen3-asr", "zh")


def test_explicit_language_and_legacy_detectors():
    with pytest.raises(ValueError, match="does not support language 'cy'"):
        resolve(provider="qwen3-asr", explicit="cy")
    assert resolve(explicit=" CY ") == ("faster-whisper", "cy")
    assert normalize_language_detection(" ZH ") == LanguageDetection(
        "zh", 1.0, {"zh": 1.0}
    )
    detection = normalize_language_detection("cy")
    with pytest.raises(ValueError, match="does not support language 'cy'"):
        resolve(detection, provider="qwen3-asr")
    with pytest.raises(ValueError, match="does not support language 'cy'"):
        resolve(detection, whisper=False)
    with pytest.raises(ValueError, match="Invalid language"):
        normalize_language_detection(" ")
    assert resolve(detection) == ("faster-whisper", "cy")


def test_resolution_covers_readiness_and_ties(caplog):
    detection = LanguageDetection("tk", 0.5, {"tk": 0.5, "zh": 0.25, "en": 0.25})
    assert resolve(detection) == ("qwen3-asr", "en")
    assert resolve(detection, qwen=False) == ("faster-whisper", "tk")
    assert resolve(detection, provider="faster-whisper") == ("faster-whisper", "tk")
    assert caplog.records[-1].levelname == "WARNING"
    with pytest.raises(ValueError, match="Unsupported transcription provider"):
        resolve(detection, provider="invalid")
    with pytest.raises(RuntimeError, match="No transcription Provider is ready"):
        resolve(detection, qwen=False, whisper=False)
    assert resolve(LanguageDetection("tk", 0.5, {"tk": 0.5})) == (
        "faster-whisper",
        "tk",
    )


@pytest.mark.parametrize(
    ("provider", "score", "level"), [(None, 0.8, "INFO"), ("qwen3-asr", 0.4, "WARNING")]
)
def test_supported_top_language_is_selected_at_any_confidence(
    provider, score, level, caplog
):
    with caplog.at_level("INFO"):
        assert resolve(
            LanguageDetection("zh", score, {"zh": score, "en": 0.1}), provider=provider
        ) == ("qwen3-asr", "zh")
    assert caplog.records[-1].levelname == level


class FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def reshape(self, *shape):
        return FakeTensor(self.values.reshape(*shape))

    def exp(self):
        return FakeTensor(np.exp(self.values))

    def tolist(self):
        return self.values.tolist()

    def __getitem__(self, index):
        return FakeTensor(self.values[index])

    def item(self):
        return self.values.item()

    def unsqueeze(self, dimension):
        return np.expand_dims(self.values, dimension)


@pytest.mark.parametrize(
    ("mapping", "posterior", "valid"),
    [
        (
            {0: " CY: Welsh ", 1: "ZH: Chinese", 2: "EN: English"},
            [0.355, 0.3, 0.1],
            True,
        ),
        (None, None, True),
        ({}, [], False),
        ({0: "cy", 1: "zh"}, [0.355, np.nan], False),
        ({0: ": empty"}, [0.355], False),
        ({0: "cy", 1: "CY: Welsh"}, [0.355, 0.1], False),
        ({0: "cy"}, [1.1], False),
        ({1: "cy"}, [0.355], False),
    ],
)
def test_detect_language_reads_complete_posterior_or_mock_top_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mapping, posterior, valid
) -> None:
    calls = []

    def classify(signal):
        assert signal.shape == (1, 60 * 16_000)
        distribution = None if posterior is None else FakeTensor([np.log(posterior)])
        return distribution, FakeTensor([np.log(0.355)]), None, [" CY: Welsh "]

    def load(**kwargs):
        calls.append(kwargs)
        classifier = SimpleNamespace(classify_batch=classify)
        if mapping is not None:
            classifier.hparams = SimpleNamespace(
                label_encoder=SimpleNamespace(ind2lab=mapping)
            )
        return classifier

    for name in (
        "torch",
        "speechbrain",
        "speechbrain.inference",
        "speechbrain.inference.classifiers",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setattr(sys.modules["torch"], "from_numpy", FakeTensor, raising=False)
    monkeypatch.setattr(
        sys.modules["speechbrain.inference.classifiers"],
        "EncoderClassifier",
        SimpleNamespace(from_hparams=load),
        raising=False,
    )
    monkeypatch.setattr(language_id, "validate_model", lambda *args: calls.append(args))
    monkeypatch.setattr(
        language_id, "clear_optional_aliases", lambda: calls.append("clear")
    )

    samples = np.zeros(61 * 16_000, dtype=np.float32)
    if valid:
        result = detect_language_distribution(samples, tmp_path)
        assert result.top_language == "cy"
        assert result.top_probability == pytest.approx(0.355)
        assert result.probabilities == pytest.approx(
            {"cy": 0.355} if mapping is None else {"cy": 0.355, "zh": 0.3, "en": 0.1}
        )
    else:
        with pytest.raises(RuntimeError, match="invalid result"):
            detect_language_distribution(samples, tmp_path)
    assert calls == [
        ("language-id", tmp_path),
        "clear",
        "clear",
        {
            "source": str(tmp_path),
            "overrides": {"pretrained_path": str(tmp_path)},
            "run_opts": {"device": "cpu"},
        },
    ]
