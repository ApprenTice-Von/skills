from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from audio_transcribe_contract import ResultValidationError, load_result
from result_fixtures import resolved_request

from scripts.artifacts import publish_result
from scripts.asr.alignment import AlignedTranscript, AlignmentItem
from scripts.io_utils import canonical_sha256, read_json, write_json_atomic
from scripts.model_identity import MODEL_REVISIONS
from scripts.process_logging import get_logger
from scripts.transcribe import NoSpeechDetectedError, run_transcribe

pytestmark = pytest.mark.usefixtures("installed_models")


def _samples() -> list[float]:
    return [0.0] * 16_000


def _engine_calls(calls: list[int]):
    def transcribe(_samples, request, _execution):
        calls.append(1)
        assert request["provider"] == "cohere-nano"
        return AlignedTranscript(
            "你好。",
            (
                AlignmentItem("你好", 0.0, 0.5, None),
                AlignmentItem("。", 0.5, 0.6, None),
            ),
        )

    return transcribe


def _publication_inputs(
    *, provider: str = "cohere-nano"
) -> tuple[dict[str, object], dict[str, object], AlignedTranscript]:
    canonical_request = resolved_request(provider)
    audio_id = "a" * 64
    config_digest = canonical_sha256(canonical_request)
    alignment = AlignedTranscript("ok", (AlignmentItem("ok", 0.0, 0.5, None),))
    return (
        {
            "id": audio_id,
            "size": 10,
            "sample_count": 16_000,
            "sample_rate": 16_000,
            "duration": 1.0,
        },
        {"config_digest": config_digest, **canonical_request},
        alignment,
    )


def test_canonical_config_digest_is_stable_and_rejects_nan() -> None:
    left = {"language": "zh", "nested": {"b": 2, "a": "文本"}}
    right = {"nested": {"a": "文本", "b": 2}, "language": "zh"}

    assert canonical_sha256(left) == canonical_sha256(right)
    assert len(canonical_sha256(left)) == 64
    with pytest.raises(ValueError):
        canonical_sha256({"invalid": float("nan")})


def test_model_revisions_are_full_pinned_commits() -> None:
    for identity in MODEL_REVISIONS.values():
        assert len(bytes.fromhex(identity["revision"])) == 20


def test_content_identity_reuses_result_after_input_rename_without_redecoding(
    workspace_tmp_path: Path,
) -> None:
    first = workspace_tmp_path / "first.audio"
    second = workspace_tmp_path / "renamed.audio"
    first.write_bytes(b"same audio bytes")
    calls: list[int] = []
    decode_calls: list[int] = []
    results = workspace_tmp_path / "results"

    def decoder(_path: Path) -> list[float]:
        decode_calls.append(1)
        return _samples()

    first_outcome = run_transcribe(
        first,
        provider="cohere-nano",
        results_dir=results,
        decoder=decoder,
        engine=_engine_calls(calls),
    )
    first.rename(second)
    second_outcome = run_transcribe(
        second,
        provider="cohere-nano",
        results_dir=results,
        decoder=decoder,
        engine=_engine_calls(calls),
    )

    assert first_outcome.status == "published"
    assert second_outcome.status == "cached"
    assert first_outcome.manifest_path == second_outcome.manifest_path
    assert calls == [1]
    assert decode_calls == [1]

    manifest = load_result(first_outcome.manifest_path).manifest
    assert manifest["request"]["provider"] == "cohere-nano"
    assert "text_normalization" not in manifest["request"]
    assert len(manifest["request"]["config_digest"]) == 64
    assert first_outcome.manifest_path.parent.name.endswith(
        manifest["request"]["config_digest"]
    )
    transcript = read_json(first_outcome.manifest_path.parent / "transcript.json")
    assert transcript["segments"] == [
        {"end": 0.6, "id": 0, "start": 0.0, "text": "你好。"}
    ]
    assert "first.audio" not in json.dumps(manifest, ensure_ascii=False)
    request = manifest["request"]
    assert (
        canonical_sha256(
            {key: value for key, value in request.items() if key != "config_digest"}
        )
        == request["config_digest"]
    )


def test_production_reuses_bundle_without_private_state(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    calls: list[int] = []
    kwargs = {
        "provider": "cohere-nano",
        "decoder": lambda _path: _samples(),
        "engine": _engine_calls(calls),
    }
    original_root = workspace_tmp_path / "original"
    source = run_transcribe(audio, results_dir=original_root, **kwargs).manifest_path
    copy_root = workspace_tmp_path / "copied"
    destination = copy_root / source.relative_to(original_root)
    destination.parent.mkdir(parents=True)
    for name in ("manifest.json", "transcript.json"):
        shutil.copy2(source.parent / name, destination.parent / name)
    outcome = run_transcribe(
        audio,
        provider="cohere-nano",
        results_dir=copy_root,
        decoder=lambda _path: pytest.fail("cache hit should not decode"),
        engine=_engine_calls(calls),
    )
    assert outcome.manifest_path == destination
    assert outcome.status == "cached"
    assert calls == [1]
    assert not (destination.parent / "workspace").exists()
    assert not (destination.parent / "transcribe.log").exists()


def test_first_success_log_is_complete_and_cache_calls_do_not_modify_it(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    results = workspace_tmp_path / "results"

    def engine(_samples, _request, _execution):
        get_logger("test").info("engine completed")
        return AlignedTranscript(
            "你好。",
            (AlignmentItem("你好。", 0.0, 0.5, None),),
        )

    kwargs = {
        "provider": "cohere-nano",
        "results_dir": results,
        "decoder": lambda _path: _samples(),
        "engine": engine,
    }
    manifest_path = run_transcribe(audio, **kwargs).manifest_path
    log_path = manifest_path.parent / "transcribe.log"
    original_log = log_path.read_bytes()

    assert b"Transcription invocation:" in original_log
    assert b"engine completed" in original_log
    cached = run_transcribe(audio, **kwargs)
    assert cached.manifest_path == manifest_path
    assert cached.status == "cached"
    assert log_path.read_bytes() == original_log


def test_failed_attempt_log_is_replaced_by_first_success(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    results = workspace_tmp_path / "results"

    def fail(_samples, _request, _execution):
        get_logger("test").info("failed attempt marker")
        raise RuntimeError("expected failure")

    kwargs = {
        "provider": "cohere-nano",
        "results_dir": results,
        "decoder": lambda _path: _samples(),
    }
    with pytest.raises(RuntimeError, match="expected failure"):
        run_transcribe(audio, engine=fail, **kwargs)

    manifest_path = run_transcribe(
        audio, engine=_engine_calls([]), **kwargs
    ).manifest_path
    log_text = (manifest_path.parent / "transcribe.log").read_text(encoding="utf-8")
    assert "failed attempt marker" not in log_text
    assert "Transcription invocation:" in log_text


@pytest.mark.parametrize("damage", ["missing_body", "corrupt_body", "corrupt_manifest"])
def test_damaged_bundle_retranscribes_and_republishes(
    workspace_tmp_path: Path, damage: str
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    calls: list[int] = []
    kwargs = {
        "provider": "cohere-nano",
        "results_dir": workspace_tmp_path / "results",
        "decoder": lambda _path: _samples(),
        "engine": _engine_calls(calls),
    }
    manifest_path = run_transcribe(audio, **kwargs).manifest_path
    body = manifest_path.parent / "transcript.json"
    if damage == "missing_body":
        body.unlink()
    elif damage == "corrupt_body":
        body.write_bytes(b"damaged")
    else:
        manifest_path.write_text("{", encoding="utf-8")

    outcome = run_transcribe(audio, **kwargs)
    assert outcome.status == "published"
    assert calls == [1, 1]
    assert load_result(manifest_path).transcript["segments"][0]["text"] == "你好。"


def test_manifest_write_failure_does_not_publish_manifest(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request, alignment = _publication_inputs()
    manifest_path = result_dir / "manifest.json"
    real_replace = os.replace

    def fail_manifest(source, destination):
        if Path(destination) == manifest_path:
            raise OSError("manifest install failed")
        return real_replace(source, destination)

    monkeypatch.setattr("scripts.io_utils.os.replace", fail_manifest)
    with pytest.raises(OSError, match="manifest install failed"):
        publish_result(
            result_dir,
            audio=audio,
            request=request,
            alignment=alignment,
            language="en",
        )
    assert not manifest_path.exists()
    assert not list(result_dir.glob("*.tmp"))


@pytest.mark.parametrize("identity", ["audio", "request"])
def test_valid_manifest_for_other_identity_is_not_republished(
    workspace_tmp_path: Path,
    identity: str,
) -> None:
    audio_path = workspace_tmp_path / "audio.bin"
    audio_path.write_bytes(b"audio")
    kwargs = {
        "provider": "cohere-nano",
        "results_dir": workspace_tmp_path / "results",
        "decoder": lambda _path: _samples(),
        "engine": _engine_calls([]),
    }
    path = run_transcribe(audio_path, **kwargs).manifest_path
    manifest = read_json(path)
    if identity == "audio":
        manifest["audio"]["id"] = "f" * 64
    else:
        request = manifest["request"]
        request["language_detection"]["accuracy"] = "low"
        request["config_digest"] = canonical_sha256(
            {key: value for key, value in request.items() if key != "config_digest"}
        )
    write_json_atomic(path, manifest)
    before = path.read_bytes()
    body_before = (path.parent / "transcript.json").read_bytes()
    with pytest.raises(ResultValidationError, match="identity"):
        run_transcribe(audio_path, **kwargs)
    assert path.read_bytes() == before
    assert (path.parent / "transcript.json").read_bytes() == body_before


def test_sample_precision_segment_end_preserved(workspace_tmp_path: Path) -> None:
    result_dir = workspace_tmp_path / "result"
    duration = 102377 / 16000
    audio_id = "a" * 64
    canonical_request = resolved_request("cohere-nano")
    config_digest = canonical_sha256(canonical_request)
    manifest_path = publish_result(
        result_dir,
        audio={
            "id": audio_id,
            "size": 10,
            "sample_count": 102377,
            "sample_rate": 16000,
            "duration": duration,
        },
        request={"config_digest": config_digest, **canonical_request},
        alignment=AlignedTranscript("末", (AlignmentItem("末", 6.08, duration, None),)),
        language="zh",
    )
    loaded = load_result(manifest_path)
    assert loaded.transcript["segments"][0]["end"] == duration
    assert loaded.transcript["items"][0]["end"] == duration


def test_existing_complete_manifest_is_never_overwritten(
    workspace_tmp_path: Path,
) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request, alignment = _publication_inputs()
    manifest_path = publish_result(
        result_dir, audio=audio, request=request, alignment=alignment, language="en"
    )
    before = {
        path.name: path.read_bytes() for path in result_dir.iterdir() if path.is_file()
    }

    with pytest.raises(ResultValidationError, match="already exists"):
        publish_result(
            result_dir, audio=audio, request=request, alignment=alignment, language="en"
        )

    assert {
        path.name: path.read_bytes() for path in result_dir.iterdir() if path.is_file()
    } == before
    load_result(manifest_path)


def test_empty_result_never_publishes_complete_manifest(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    results = workspace_tmp_path / "results"

    with pytest.raises(NoSpeechDetectedError, match="No recognizable speech"):
        run_transcribe(
            audio,
            provider="cohere-nano",
            results_dir=results,
            decoder=lambda _path: _samples(),
            engine=lambda *_args: AlignedTranscript("", ()),
        )

    assert not list(results.rglob("manifest.json"))


def test_fake_engine_uses_provider_acceptance_boundary(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")

    manifest_path = run_transcribe(
        audio,
        provider="cohere-nano",
        results_dir=workspace_tmp_path / "results",
        decoder=lambda _path: _samples(),
        engine=lambda *_args: AlignedTranscript(
            "echo echo",
            (
                AlignmentItem("echo", 0.1004, 0.1004, None),
                AlignmentItem("echo", 0.1004, 0.5, None),
            ),
        ),
    ).manifest_path

    result = load_result(manifest_path)
    assert [item["text"] for item in result.transcript["items"]] == ["echo echo"]
    log_text = (manifest_path.parent / "transcribe.log").read_text(encoding="utf-8")
    assert log_text.count("action=reconcile merged_zero_duration=1") == 1


def test_unicode_and_traditional_characters_preserved(workspace_tmp_path: Path) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request, _ = _publication_inputs()
    manifest_path = publish_result(
        result_dir,
        audio=audio,
        request=request,
        alignment=AlignedTranscript(
            "Ａ臺灣彷彿。",
            (
                AlignmentItem("Ａ臺灣", 0.0, 0.2, None),
                AlignmentItem("彷", 0.2, 0.3, None),
                AlignmentItem("彿", 0.3, 0.5, None),
            ),
        ),
        language="zh",
    )
    transcript = load_result(manifest_path).transcript
    assert transcript["segments"][0]["text"] == "Ａ臺灣彷彿。"
    assert [item["text"] for item in transcript["items"]] == ["Ａ臺灣", "彷", "彿"]


def test_publish_rejects_non_null_probability(workspace_tmp_path: Path) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request, _ = _publication_inputs(provider="cohere")
    with pytest.raises(ResultValidationError, match="null probability"):
        publish_result(
            result_dir,
            audio=audio,
            request=request,
            alignment=AlignedTranscript("ok", (AlignmentItem("ok", 0.0, 0.5, 0.9),)),
            language="en",
        )
    assert not (result_dir / "manifest.json").exists()
