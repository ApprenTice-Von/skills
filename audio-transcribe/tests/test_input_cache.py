import wave

import pytest
from audio_transcribe_contract import load_result

from scripts import pipeline, transcribe
from scripts.asr.alignment import AlignedTranscript, AlignmentItem
from scripts.language_detection import detect_language


@pytest.mark.usefixtures("installed_models")
def test_language_is_detected_once_and_cache_hit_skips_decode(tmp_path, monkeypatch):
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

    first = transcribe.run_transcribe(
        path,
        provider="cohere-nano",
        engine=engine,
        results_dir=tmp_path / "results",
    )
    bundle = load_result(first.manifest_path)
    assert bundle.transcript["language"] == "zh"
    assert bundle.transcript["segments"][0]["text"] == "臺灣"

    with monkeypatch.context() as patch:
        patch.setattr(
            pipeline, "detect_language", lambda _: pytest.fail("redetected on hit")
        )
        hit = transcribe.run_transcribe(
            path,
            provider="cohere-nano",
            decoder=lambda _: pytest.fail("redecoded on hit"),
            engine=engine,
            results_dir=tmp_path / "results",
        )
    assert hit.status == "cached"
    assert hit.manifest_path == first.manifest_path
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


@pytest.mark.usefixtures("installed_models")
def test_execution_overrides_partition_results(tmp_path):
    path = tmp_path / "source.wav"
    path.write_bytes(b"test")
    calls = []

    def engine(data, request, execution):
        calls.append((execution["batch_size"], execution["cpu_threads"]))
        return AlignedTranscript("hello", (AlignmentItem("hello", 0, 0.5),))

    paths = []
    for batch, threads in [(2, 3), (3, 3), (3, 5), (2, 3)]:
        result = transcribe.run_transcribe(
            path,
            provider="cohere-nano",
            batch_size=batch,
            cpu_threads=threads,
            decoder=lambda _: range(16000),
            engine=engine,
            results_dir=tmp_path / "results",
        )
        paths.append(result.manifest_path)
        policy = load_result(result.manifest_path).manifest["request"][
            "execution_policy"
        ]
        assert (policy["batch_size"], policy["cpu_threads"]) == (batch, threads)
    assert len(set(paths)) == 3
    assert paths[0] == paths[-1]
    assert calls == [(2, 3), (3, 3), (3, 5)]
