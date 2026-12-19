import wave

import pytest
from audio_transcribe_contract import load_result

from scripts import artifacts, transcribe
from scripts.asr.alignment import AlignedTranscript, AlignmentItem
from scripts.language_detection import detect_language


@pytest.mark.usefixtures("installed_models")
def test_language_is_detected_once_and_reused(tmp_path, monkeypatch):
    calls = []

    def engine(data, request, execution):
        assert "language" not in request["provider_identity"]
        assert "language" not in request
        calls.append(request["language_detection"]["engine"])
        return AlignedTranscript("臺灣", (AlignmentItem("臺灣", 0, 0.5),))

    path = tmp_path / "source.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(32000))
    for step in ("first", "hit", "recover"):
        result = transcribe.run_transcribe(
            path,
            provider="cohere-nano",
            engine=engine,
            results_dir=tmp_path / "results",
        )
        bundle = load_result(result.manifest_path)
        assert bundle.transcript["language"] == "zh"
        assert bundle.transcript["segments"][0]["text"] == "臺灣"
        monkeypatch.setattr(
            artifacts, "detect_language", lambda _: pytest.fail("redetected")
        )
        if step == "hit":
            bundle.transcript_path.unlink()
    assert calls == ["lingua"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("This is an English sentence.", "en"),
        ("日本語の文章です。", "ja"),
        ("今天我们用 Python 处理音频文件。", "zh"),
        ("123", "und"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected
