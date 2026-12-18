from types import SimpleNamespace

import numpy as np
import pytest
from audio_transcribe_contract import load_result

from scripts import transcribe
from scripts.asr.chunking import ChunkLayout
from scripts.asr.prepared_model import PreparedModel
from scripts.asr.providers import WhisperProvider
from scripts.asr.providers.qwen3_asr import Qwen3AsrProvider


@pytest.mark.usefixtures("installed_models")
@pytest.mark.parametrize("language", [None, "en"])
def test_native_reuse(tmp_path, monkeypatch, language):
    calls = []

    def decode(path):
        calls.append("decode")
        return np.zeros(16000, dtype=np.float32)

    def recognize(samples, **kwargs):
        calls.append("infer")
        assert kwargs["language"] == language
        assert not kwargs["vad_filter"]
        word = SimpleNamespace(word="hello.", start=0.0, end=0.5)
        return [SimpleNamespace(text="hello.", words=[word])], SimpleNamespace(
            language="en"
        )

    def prepare(self, execution):
        return PreparedModel.bind(
            SimpleNamespace(transcribe=recognize), self.request_identity(), execution
        )

    monkeypatch.setattr(WhisperProvider, "prepare", prepare)
    monkeypatch.setattr(transcribe, "_decode_audio", decode)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    for _ in range(2):
        outcome = transcribe.run_transcribe(
            audio,
            provider="faster-whisper",
            language=language,
            decoder=decode,
            results_dir=tmp_path / "results",
        )
        assert load_result(outcome.manifest_path).transcript["language"] == "en"
        assert not (
            outcome.manifest_path.parent / "workspace" / "vad_result.json"
        ).exists()
    assert calls == ["decode", "infer"]


def test_automatic_qwen_uses_first_language():
    provider = Qwen3AsrProvider("auto")
    assert provider.model_language is None
    result = provider.parse_result(
        SimpleNamespace(language="Chinese,English"),
        ChunkLayout(0, 0, 16000, "source", 16000),
        1.0,
    )
    assert result.provider_metadata["language"] == "zh"


@pytest.mark.usefixtures("installed_models")
def test_project_benchmark_keeps_legacy_pipeline(tmp_path, monkeypatch):
    import wave

    from benchmark.project import run_project

    audio = tmp_path / "sample.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(32000))

    def recognize(samples, **kwargs):
        assert kwargs["vad_filter"]
        word = SimpleNamespace(word="hello.", start=0.0, end=0.5)
        return [SimpleNamespace(text="hello.", words=[word])], SimpleNamespace(
            language="en"
        )

    def prepare(self, execution):
        return PreparedModel.bind(
            SimpleNamespace(transcribe=recognize), self.request_identity(), execution
        )

    monkeypatch.setattr(WhisperProvider, "prepare", prepare)
    monkeypatch.setattr(
        "scripts.asr.pipeline.detect_speech_samples", lambda *_: [(0, 16000)]
    )
    outcome = run_project(
        audio,
        language="en",
        provider="faster-whisper",
        results_dir=tmp_path / "results",
    )
    assert outcome.pipeline_outcome is not None
    assert outcome.pipeline_outcome.metrics.chunk_count == 1
    assert load_result(outcome.manifest_path).transcript["language"] == "en"
