from pathlib import Path

import numpy as np
import pytest
from audio_transcribe_contract import load_result

from scripts import input_cache, transcribe
from scripts.asr.alignment import AlignedTranscript, AlignmentItem
from scripts.asr.language_resolution import LanguageDetection
from scripts.io_utils import canonical_sha256, read_json, write_json_atomic


@pytest.mark.usefixtures("installed_models")
@pytest.mark.parametrize("automatic", [False, True])
def test_complete_result_reuse_skips_decode_and_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, automatic: bool
) -> None:
    calls = {"decode": 0, "language": 0, "vad": 0, "engine": 0}

    def decode(_path):
        calls["decode"] += 1
        return np.zeros(16000, dtype=np.float32)

    def detect(_samples):
        calls["language"] += 1
        return "en"

    def vad(_audio, _parameters):
        calls["vad"] += 1
        return [(0, 16000)]

    def engine(_samples, _request, _execution):
        calls["engine"] += 1
        return AlignedTranscript("hello.", (AlignmentItem("hello.", 0, 0.5, None),))

    monkeypatch.setattr(transcribe, "_decode_audio", decode)
    monkeypatch.setattr(transcribe, "_detect_language", detect)
    monkeypatch.setattr("scripts.asr.chunking.detect_speech_samples", vad)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture audio")
    options = dict(
        language=None if automatic else "en",
        provider="faster-whisper",
        results_dir=tmp_path / "results",
        decoder=decode,
        language_detector=detect,
        engine=engine,
    )
    first = transcribe.run_transcribe(audio, **options)
    second = transcribe.run_transcribe(audio, **options)
    assert first.manifest_path == second.manifest_path
    assert calls == {
        "decode": 1,
        "language": int(automatic),
        "vad": int(automatic),
        "engine": 1,
    }

    # 损坏的解析缓存不能掩盖解码；有效公共结果仍避免重复推理。
    cache = first.manifest_path.parent.parent / (
        "input-auto.json" if automatic else "input.json"
    )
    if not automatic:
        payload = read_json(cache)
        assert payload["identity"]["language_detection"] is None
        assert payload["language_detection"] is None
    cache.write_text('{"sample_count": 1}', encoding="utf-8")
    assert (
        transcribe.run_transcribe(audio, **options).manifest_path == first.manifest_path
    )
    assert calls["decode"] == 2
    assert calls["engine"] == 1

    previous_version = input_cache.version
    monkeypatch.setattr(
        input_cache,
        "version",
        lambda name: "changed-decoder" if name == "av" else previous_version(name),
    )
    changed = transcribe.run_transcribe(audio, **options)
    assert changed.manifest_path != first.manifest_path
    assert calls["decode"] == 3
    assert calls["engine"] == 2

    if automatic:
        # 缓存命中仍核对实际语言模型安装，不能用旧结果绕过缺失模型。
        marker = (
            transcribe.MODELS_DIR
            / "lang-id-voxlingua107-ecapa"
            / ".model_identity.json"
        )
        marker.unlink()
        with pytest.raises(RuntimeError, match="identity marker"):
            transcribe.run_transcribe(audio, **options)


@pytest.mark.usefixtures("installed_models")
def test_input_auto_reuses_posterior_across_provider_switch_and_rebuilds_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"decode": 0, "detect": 0, "vad": 0}
    probabilities = {"tk": 0.161, "zh": 0.14, "en": 0.13}

    def decode(_path):
        calls["decode"] += 1
        return np.zeros(16_000, dtype=np.float32)

    def detect(_samples):
        calls["detect"] += 1
        return LanguageDetection("tk", 0.161, probabilities)

    def vad(_audio, _parameters):
        calls["vad"] += 1
        return [(0, 16_000)]

    monkeypatch.setattr(transcribe, "_decode_audio", decode)
    monkeypatch.setattr(transcribe, "_detect_language", detect)
    monkeypatch.setattr("scripts.asr.chunking.detect_speech_samples", vad)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture audio")
    options = dict(
        results_dir=tmp_path / "results",
        decoder=decode,
        language_detector=detect,
        engine=lambda *_: AlignedTranscript("ok", (AlignmentItem("ok", 0, 0.5),)),
    )

    qwen = transcribe.run_transcribe(audio, provider="qwen3-asr", **options)
    cache = qwen.manifest_path.parent.parent / "input-auto.json"
    original = cache.read_bytes()
    payload = read_json(cache)
    assert payload["language_detection"] == {
        "top_language": "tk",
        "top_probability": 0.161,
        "probabilities": probabilities,
    }
    assert load_result(qwen.manifest_path).manifest["request"]["language"] == "zh"

    whisper = transcribe.run_transcribe(audio, provider="faster-whisper", **options)
    assert load_result(whisper.manifest_path).manifest["request"]["language"] == "tk"
    assert whisper.manifest_path != qwen.manifest_path
    assert calls == {"decode": 2, "detect": 1, "vad": 1}
    assert cache.read_bytes() == original
    assert (
        transcribe.run_transcribe(audio, provider="qwen3-asr", **options).manifest_path
        == qwen.manifest_path
    )
    assert calls == {"decode": 2, "detect": 1, "vad": 1}

    legacy = {"identity": payload["identity"], "sample_count": 16_000, "language": "tk"}
    write_json_atomic(cache, {**legacy, "digest": canonical_sha256(legacy)})
    assert (
        transcribe.run_transcribe(audio, provider="qwen3-asr", **options).manifest_path
        == qwen.manifest_path
    )
    assert calls == {"decode": 3, "detect": 2, "vad": 2}
    assert cache.read_bytes() == original


@pytest.mark.parametrize(
    "detection",
    [
        None,
        "cy",
        {"top_language": "cy", "top_probability": 0.6, "probabilities": {"cy": 0.5}},
        {
            "top_language": "cy",
            "top_probability": 0.6,
            "probabilities": {"cy": 0.6, "zh": 0.7},
        },
        {"top_language": "cy", "top_probability": True, "probabilities": {"cy": True}},
        {
            "top_language": "cy",
            "top_probability": 1.0,
            "probabilities": {"cy": 1.0, "ZH": 0},
        },
        {
            "top_language": "cy",
            "top_probability": 1.0,
            "probabilities": {"cy": 1.0, "": 0},
        },
        {
            "top_language": "cy",
            "top_probability": 1.0,
            "probabilities": {"cy": 1.0, "en": -0.1},
        },
        {
            "top_language": "cy",
            "top_probability": 1.0,
            "probabilities": {"cy": 1.0},
            "extra": {},
        },
    ],
)
def test_input_auto_rejects_invalid_distribution_even_with_valid_digest(
    tmp_path: Path, detection
) -> None:
    identity = {"language_detection": {"model": "fixture"}}
    payload = {
        "identity": identity,
        "sample_count": 16_000,
        "language_detection": detection,
    }
    path = tmp_path / "input-auto.json"
    write_json_atomic(path, {**payload, "digest": canonical_sha256(payload)})
    assert input_cache.load_input(path, identity) is None
