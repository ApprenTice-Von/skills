import wave

import pytest
from audio_transcribe_contract import load_result

from scripts import transcribe
from scripts.asr.alignment import AlignedTranscript, AlignmentItem


@pytest.mark.usefixtures("installed_models")
def test_automatic_language_and_explicit_requests_have_distinct_cache(
    tmp_path, monkeypatch
):
    calls = []

    def engine(data, request, execution):
        calls.append(request["provider_identity"]["language"])
        return AlignedTranscript("臺灣", (AlignmentItem("臺灣", 0, 0.5),))

    path = tmp_path / "source.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(32000))
    for lang, expected in [(None, "臺灣"), ("zh", "台湾"), (None, "臺灣")]:
        result = transcribe.run_transcribe(
            path,
            language=lang,
            provider="cohere-nano",
            engine=engine,
            results_dir=tmp_path / "results",
        )
        bundle = load_result(result.manifest_path)
        assert bundle.transcript["language"] == (lang or "und")
        assert bundle.transcript["segments"][0]["text"] == expected
    assert calls == ["auto", "zh"]
