from __future__ import annotations

import json

import pytest

from scripts import transcribe
from scripts.model_identity import MODEL_REVISIONS, validate_model


@pytest.mark.parametrize("provider", ["cohere-nano", "cohere"])
@pytest.mark.parametrize(
    "marker",
    [
        None,
        "{",
        "[]",
        '{"repo": 1, "revision": true}',
        '{"repo":"wrong","revision":"wrong"}',
        "extra",
        "duplicate",
    ],
)
def test_identity_and_prepare_reject_invalid_installation(
    installed_models, provider, marker
):
    directory = installed_models / MODEL_REVISIONS[provider]["logical_id"]
    path = directory / ".model_identity.json"
    if marker is None:
        path.unlink()
    elif marker == "extra":
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["extra"] = True
        path.write_text(json.dumps(payload), encoding="utf-8")
    elif marker == "duplicate":
        path.write_text(
            path.read_text(encoding="utf-8").replace("{", '{"repo":"old",', 1),
            encoding="utf-8",
        )
    else:
        path.write_text(marker, encoding="utf-8")
    with pytest.raises(RuntimeError, match="marker"):
        transcribe.select_provider(provider)


@pytest.mark.parametrize(
    "file",
    [
        "model.safetensors",
        "alignment_tokenizer/tokenizer.json",
        "processor_config.json",
    ],
)
def test_empty_artifact_is_not_ready(installed_models, file):
    directory = installed_models / "cohere-transcribe-2.0-nano"
    (directory / file).write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty"):
        validate_model("cohere-nano", directory)


def test_auto_selection_excludes_invalid_candidate(installed_models):
    (installed_models / "cohere-transcribe-2.0" / ".model_identity.json").unlink()
    assert transcribe.select_provider(None) == "cohere-nano"
    (installed_models / "cohere-transcribe-2.0-nano" / ".model_identity.json").unlink()
    with pytest.raises(RuntimeError, match="No Cohere"):
        transcribe.select_provider(None)


def test_invalid_installation_cannot_reuse_public_cache(installed_models, tmp_path):
    from scripts.asr.alignment import AlignedTranscript, AlignmentItem

    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    calls = []

    def engine(*_args):
        calls.append(True)
        return AlignedTranscript("ok", (AlignmentItem("ok", 0, 0.5, None),))

    options = dict(
        provider="cohere-nano",
        decoder=lambda _: [0.0] * 16000,
        engine=engine,
        results_dir=tmp_path / "results",
    )
    result = transcribe.run_transcribe(audio, **options)
    before = result.manifest_path.read_bytes()
    (installed_models / "cohere-transcribe-2.0-nano" / ".model_identity.json").unlink()
    with pytest.raises(RuntimeError, match="marker"):
        transcribe.run_transcribe(audio, **options)
    assert calls == [True]
    assert result.manifest_path.read_bytes() == before


def test_auto_selection_excludes_cuda_without_bf16(installed_models, monkeypatch):
    monkeypatch.setattr(
        transcribe,
        "pytorch_capabilities",
        lambda: {
            "cuda_build": "12.6",
            "cuda_available": True,
            "bf16_supported": False,
        },
    )
    assert transcribe.select_provider(None) == "cohere-nano"
    with pytest.raises(RuntimeError, match="BF16"):
        transcribe.select_provider("cohere")
