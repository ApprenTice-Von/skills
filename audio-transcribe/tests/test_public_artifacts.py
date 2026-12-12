from __future__ import annotations

import errno
import hashlib
import json
import logging
import multiprocessing
import os
import shutil
import time
from pathlib import Path

import pytest
from audio_transcribe_contract import ResultValidationError, load_result
from result_fixtures import resolved_request

from scripts.artifacts import (
    publish_result,
    result_lock,
    write_workspace_result,
)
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
        assert request["provider"] == "faster-whisper"
        return AlignedTranscript(
            "你好。",
            (
                AlignmentItem("你好", 0.0, 0.5, 0.9),
                AlignmentItem("。", 0.5, 0.6, None),
            ),
        )

    return transcribe


def _publication_inputs(
    result_dir: Path,
    *,
    provider: str = "faster-whisper",
) -> tuple[dict[str, object], dict[str, object]]:
    canonical_request = resolved_request(provider, "en")
    audio_id = "a" * 64
    config_digest = canonical_sha256(canonical_request)
    write_workspace_result(
        result_dir / "workspace" / "result.json",
        audio_id=audio_id,
        config_digest=config_digest,
        text="ok",
        items=[AlignmentItem("ok", 0.0, 0.5, None)],
        duration=1.0,
        provider=provider,
        language="en",
    )
    (result_dir / "transcribe.log").write_text("test\n", encoding="utf-8")
    return (
        {
            "id": audio_id,
            "size": 10,
            "sample_count": 16_000,
            "sample_rate": 16_000,
            "duration": 1.0,
        },
        {"config_digest": config_digest, **canonical_request},
    )


def _change_workspace_text(result_dir: Path) -> None:
    path = result_dir / "workspace" / "result.json"
    workspace = read_json(path)
    workspace["text"] = "private replacement"
    workspace["items"] = [
        {"text": "private replacement", "start": 0.0, "end": 0.5, "probability": None}
    ]
    write_json_atomic(path, workspace)


@pytest.mark.skipif(os.name != "nt", reason="Windows sandbox directory permissions")
def test_publication_uses_accessible_staging_and_cleans_up(
    workspace_tmp_path, monkeypatch
):
    result_dir = workspace_tmp_path / "result"
    audio, request = _publication_inputs(result_dir)
    original_mkdir = os.mkdir

    def deny_private_directory(path, mode=0o777, *, dir_fd=None):
        if mode == 0o700:
            raise PermissionError("private directory ACL excludes sandbox identity")
        return original_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "mkdir", deny_private_directory)
    manifest_path = publish_result(result_dir, audio=audio, request=request)
    load_result(manifest_path)
    assert not list(result_dir.glob(".publication-*"))


@pytest.mark.parametrize("changed_result", [True, False])
def test_repair_preserves_custom_manifest_metadata_and_logs_after_install(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    changed_result: bool,
) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request = _publication_inputs(result_dir)
    caplog.set_level(logging.INFO, logger=get_logger("scripts.artifacts").name)
    path = publish_result(result_dir, audio=audio, request=request)
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.INFO
    manifest = read_json(path)
    manifest["artifacts"]["transcript"] = "nested/body.json"
    # Noncanonical formatting must survive exact recovery byte for byte.
    path.write_text(json.dumps(manifest, indent=4), encoding="utf-8")
    original_bytes = path.read_bytes()
    original_snapshot = json.loads(original_bytes)
    old_digest = manifest["artifact_sha256"]["transcript"]
    body = result_dir / "nested" / "body.json"
    body.parent.mkdir()
    (result_dir / "transcript.json").rename(body)
    load_result(path)
    body.write_bytes(b"damaged")
    if changed_result:
        _change_workspace_text(result_dir)
    # Observe the actual loader snapshot to guard against in-place mutation.
    monkeypatch.setattr("scripts.artifacts.load_manifest", lambda _: manifest)
    caplog.clear()
    real_replace = os.replace

    def replace(source, destination):
        assert not caplog.records
        return real_replace(source, destination)

    monkeypatch.setattr("scripts.artifacts.os.replace", replace)
    publish_result(result_dir, audio=audio, request=request, replace_existing=True)
    result = load_result(path)
    new_digest = hashlib.sha256(body.read_bytes()).hexdigest()
    assert result.transcript_path == body
    assert manifest == original_snapshot
    assert result.manifest == {
        **original_snapshot,
        "artifact_sha256": {"transcript": new_digest},
    }
    assert (old_digest != new_digest) == changed_result
    if not changed_result:
        assert path.read_bytes() == original_bytes
    assert not (result_dir / "transcript.json").exists()
    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.levelno == (logging.WARNING if changed_result else logging.INFO)
    message = record.getMessage()
    for value in (audio["id"], request["config_digest"], old_digest, new_digest):
        assert value in message
    assert "private replacement" not in message


def test_complete_bundle_ignores_changed_workspace(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request = _publication_inputs(result_dir)
    path = publish_result(result_dir, audio=audio, request=request)
    _change_workspace_text(result_dir)
    before = {p: p.read_bytes() for p in result_dir.iterdir() if p.is_file()}
    monkeypatch.setattr(
        "scripts.artifacts.load_workspace_result",
        lambda *_args, **_kwargs: pytest.fail("workspace read for valid bundle"),
    )
    caplog.clear()
    caplog.set_level(logging.INFO, logger=get_logger("scripts.artifacts").name)
    assert (
        publish_result(result_dir, audio=audio, request=request, replace_existing=True)
        == path
    )
    assert {p: p.read_bytes() for p in before} == before
    assert not caplog.records


def _hold_result_lock(
    result_dir: str,
    acquired,
    release,
) -> None:
    from scripts.artifacts import result_lock

    with result_lock(Path(result_dir)):
        acquired.set()
        release.wait(10)


def test_canonical_config_digest_is_stable_and_rejects_nan() -> None:
    left = {"language": "zh", "nested": {"b": 2, "a": "文本"}}
    right = {"nested": {"a": "文本", "b": 2}, "language": "zh"}

    assert canonical_sha256(left) == canonical_sha256(right)
    assert len(canonical_sha256(left)) == 64
    with pytest.raises(ValueError):
        canonical_sha256({"invalid": float("nan")})


def test_result_lock_serializes_windows_processes(
    workspace_tmp_path: Path,
) -> None:
    context = multiprocessing.get_context("spawn")
    first_acquired = context.Event()
    first_release = context.Event()
    second_acquired = context.Event()
    second_release = context.Event()
    result_dir = str(workspace_tmp_path / "result")
    first = context.Process(
        target=_hold_result_lock,
        args=(result_dir, first_acquired, first_release),
    )
    second = context.Process(
        target=_hold_result_lock,
        args=(result_dir, second_acquired, second_release),
    )
    try:
        first.start()
        assert first_acquired.wait(5)
        second.start()
        time.sleep(0.25)
        assert not second_acquired.is_set()
        first_release.set()
        assert second_acquired.wait(5)
        second_release.set()
    finally:
        first_release.set()
        second_release.set()
        first.join(5)
        second.join(5)
        if first.is_alive():
            first.terminate()
        if second.is_alive():
            second.terminate()
    assert first.exitcode == 0
    assert second.exitcode == 0


def test_result_lock_does_not_unlock_after_acquisition_failure(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acquisition_error = OSError(errno.EDEADLK, "lock acquisition failed")
    calls: list[int] = []
    if os.name == "nt":
        import msvcrt

        lock_module = msvcrt
        lock_mode = msvcrt.LK_LOCK
        lock_function = "locking"
    else:
        import fcntl

        lock_module = fcntl
        lock_mode = fcntl.LOCK_EX
        lock_function = "flock"

    def fail_lock(_fd: int, mode: int, *_args: int) -> None:
        calls.append(mode)
        if mode == lock_mode:
            raise acquisition_error
        raise PermissionError("attempted to release an unowned lock")

    monkeypatch.setattr(lock_module, lock_function, fail_lock)

    with pytest.raises(OSError) as caught:
        with result_lock(workspace_tmp_path / "result"):
            pass

    assert caught.value is acquisition_error
    assert calls == [lock_mode]


def test_model_revisions_are_full_pinned_commits() -> None:
    assert MODEL_REVISIONS["faster-whisper"]["revision"] == (
        "536b0662742c02347bc0e980a01041f333bce120"
    )
    assert MODEL_REVISIONS["qwen3-asr"]["revision"] == (
        "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
    )
    assert MODEL_REVISIONS["qwen3-asr"]["aligner_revision"] == (
        "c7cbfc2048c462b0d63a45797104fc9db3ad62b7"
    )


def test_content_identity_reuses_result_after_input_rename(
    workspace_tmp_path: Path,
) -> None:
    first = workspace_tmp_path / "first.audio"
    second = workspace_tmp_path / "renamed.audio"
    first.write_bytes(b"same audio bytes")
    calls: list[int] = []
    results = workspace_tmp_path / "results"

    first_manifest = run_transcribe(
        first,
        language="zh",
        provider="faster-whisper",
        results_dir=results,
        decoder=lambda _path: _samples(),
        engine=_engine_calls(calls),
    ).manifest_path
    first.rename(second)
    second_manifest = run_transcribe(
        second,
        language="zh",
        provider="faster-whisper",
        results_dir=results,
        decoder=lambda _path: _samples(),
        engine=_engine_calls(calls),
    ).manifest_path

    assert first_manifest == second_manifest
    assert calls == [1]
    manifest = load_result(first_manifest).manifest
    assert manifest["request"]["provider"] == "faster-whisper"
    assert manifest["request"]["text_normalization"] == {
        "unicode_normalization": "NFKC",
        "zh_conversion": "OpenCC t2s",
    }
    assert manifest["request"]["alignment_policy"] == {
        "timestamp_resolution_ms": 0,
        "zero_duration": "merge_in_bounds_drop_runs_and_oob",
        "max_in_bounds_zero_duration_run": 4,
        "bounds_reconciliation": "clamp_and_drop_oob",
        "ordering": "reconcile_monotonic",
    }
    assert len(manifest["request"]["config_digest"]) == 64
    assert first_manifest.parent.name.endswith(manifest["request"]["config_digest"])
    transcript = read_json(first_manifest.parent / "transcript.json")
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
    changed_policy = {
        key: value for key, value in request.items() if key != "config_digest"
    }
    changed_policy["alignment_policy"] = {
        **request["alignment_policy"],
        "max_in_bounds_zero_duration_run": 3,
    }
    assert canonical_sha256(changed_policy) != request["config_digest"]


def test_production_reuses_bundle_without_private_state(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    calls: list[int] = []
    kwargs = {
        "language": "zh",
        "provider": "faster-whisper",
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
    assert (
        run_transcribe(audio, results_dir=copy_root, **kwargs).manifest_path
        == destination
    )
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
        "language": "zh",
        "provider": "faster-whisper",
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
    assert cached.pipeline_outcome is None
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
        "language": "zh",
        "provider": "faster-whisper",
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


def test_malformed_manifest_is_republished_from_workspace(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    calls: list[int] = []
    kwargs = {
        "language": "zh",
        "provider": "faster-whisper",
        "results_dir": workspace_tmp_path / "results",
        "decoder": lambda _path: _samples(),
        "engine": _engine_calls(calls),
    }
    manifest_path = run_transcribe(audio, **kwargs).manifest_path
    manifest_path.write_text("{", encoding="utf-8")

    run_transcribe(audio, **kwargs)

    load_result(manifest_path)
    assert calls == [1]


@pytest.mark.parametrize(
    ("manifest_state", "changed_chunk"),
    [
        ("valid", False),
        ("damaged", False),
        ("missing", False),
        ("valid", True),
        ("damaged", True),
    ],
)
def test_production_recovers_from_chunks_without_model(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manifest_state: str,
    changed_chunk: bool,
) -> None:
    from scripts.asr.pipeline_types import ChunkTranscript
    from scripts.asr.providers import WhisperProvider

    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(WhisperProvider, "prepare", lambda *_: object())
    audio_opens = 0
    original_open = Path.open

    def count_audio_open(path: Path, *args, **kwargs):
        nonlocal audio_opens
        if path == audio:
            audio_opens += 1
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", count_audio_open)

    def transcribe(_self, _model, _samples, layout):
        return ChunkTranscript(
            layout.index,
            layout.start_sample,
            layout.end_sample,
            "你好。",
            (AlignmentItem("你好。", 0.0, 0.5, 0.9),),
            {},
            0.0,
        )

    monkeypatch.setattr(WhisperProvider, "transcribe_one", transcribe)
    kwargs = {
        "language": "zh",
        "provider": "faster-whisper",
        "results_dir": workspace_tmp_path / "results",
        "decoder": lambda _path: _samples(),
        "vad_detector": lambda _audio: [(0, 16_000)],
    }
    manifest_path = run_transcribe(audio, **kwargs).manifest_path
    assert audio_opens == 1
    original_manifest = manifest_path.read_bytes()
    body = manifest_path.parent / "transcript.json"
    original_body = body.read_bytes()
    workspace = manifest_path.parent / "workspace"
    (workspace / "result.json").write_text("{", encoding="utf-8")
    (workspace / "vad_result.json").write_text("{", encoding="utf-8")
    body.write_text("damaged body", encoding="utf-8")
    if changed_chunk:
        chunk_path = workspace / "chunk_results" / "chunk_000.json"
        chunk = read_json(chunk_path)
        chunk["text"] = "再见。"
        chunk["items"][0]["text"] = "再见。"
        write_json_atomic(chunk_path, chunk)
    if manifest_state == "damaged":
        manifest_path.write_text("{", encoding="utf-8")
    elif manifest_state == "missing":
        manifest_path.unlink()
    monkeypatch.setattr(
        WhisperProvider,
        "prepare",
        lambda *_: pytest.fail("model loaded for chunk recovery"),
    )
    monkeypatch.setattr(
        WhisperProvider,
        "transcribe_one",
        lambda *_: pytest.fail("inference ran for chunk recovery"),
    )
    audio_opens = 0
    run_transcribe(audio, **kwargs)
    assert audio_opens == 1
    result = load_result(manifest_path)
    if changed_chunk:
        assert result.transcript["segments"][0]["text"] == "再见。"
        assert manifest_path.read_bytes() != original_manifest
    else:
        assert body.read_bytes() == original_body
        assert manifest_path.read_bytes() == original_manifest


@pytest.mark.parametrize("manifest_valid", [True, False])
@pytest.mark.parametrize("changed_result", [True, False])
def test_missing_cache_falls_back_to_inference(
    workspace_tmp_path: Path, manifest_valid: bool, changed_result: bool
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    calls: list[int] = []
    kwargs = {
        "language": "zh",
        "provider": "faster-whisper",
        "results_dir": workspace_tmp_path / "results",
        "decoder": lambda _path: _samples(),
        "engine": _engine_calls(calls),
    }
    path = run_transcribe(audio, **kwargs).manifest_path
    original = path.read_bytes()
    (path.parent / "workspace" / "result.json").unlink()
    (path.parent / "transcript.json").unlink()
    if not manifest_valid:
        path.write_text("{", encoding="utf-8")
    if changed_result:

        def changed_engine(*_args):
            calls.append(1)
            return AlignedTranscript(
                "再见。", (AlignmentItem("再见。", 0.0, 0.5, None),)
            )

        kwargs["engine"] = changed_engine
    run_transcribe(audio, **kwargs)
    assert calls == [1, 1]
    result = load_result(path)
    assert (path.read_bytes() != original) == changed_result
    assert result.transcript["segments"][0]["text"] == (
        "再见。" if changed_result else "你好。"
    )


@pytest.mark.parametrize("phase", ["validation", "manifest_install"])
@pytest.mark.parametrize("manifest_valid", [True, False])
@pytest.mark.parametrize("changed_result", [True, False])
def test_publication_failure_preserves_previous_files(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    manifest_valid: bool,
    changed_result: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request = _publication_inputs(result_dir)
    manifest_path = publish_result(result_dir, audio=audio, request=request)
    if changed_result:
        _change_workspace_text(result_dir)
    body = result_dir / "transcript.json"
    body.write_text("damaged body", encoding="utf-8")
    if not manifest_valid:
        manifest_path.write_text("{", encoding="utf-8")
    before = {path: path.read_bytes() for path in (manifest_path, body)}
    caplog.clear()
    caplog.set_level(logging.INFO, logger=get_logger("scripts.artifacts").name)
    if phase == "validation":

        def validate(path, *, manifest=None):
            if path.parent.name.startswith(".publication-"):
                raise ResultValidationError("candidate rejected")
            return load_result(path, manifest=manifest)

        monkeypatch.setattr("scripts.artifacts.load_result", validate)
    else:
        real_replace = os.replace

        def replace(source, destination):
            if Path(destination) == manifest_path:
                raise OSError("manifest install failed")
            return real_replace(source, destination)

        monkeypatch.setattr("scripts.artifacts.os.replace", replace)
    with pytest.raises((ResultValidationError, OSError)):
        publish_result(result_dir, audio=audio, request=request, replace_existing=True)
    assert {path: path.read_bytes() for path in before} == before
    assert not list(result_dir.glob(".publication-*"))
    assert not caplog.records


@pytest.mark.parametrize("identity", ["audio", "request"])
def test_valid_manifest_for_other_identity_is_not_republished(
    workspace_tmp_path: Path,
    identity: str,
) -> None:
    audio_path = workspace_tmp_path / "audio.bin"
    audio_path.write_bytes(b"audio")
    kwargs = {
        "language": "zh",
        "provider": "faster-whisper",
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
        request["language"] = "en"
        request["provider_identity"]["language"] = "en"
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


def test_sample_precision_segment_end_recovers_identically(
    workspace_tmp_path: Path,
) -> None:
    result_dir = workspace_tmp_path / "result"
    workspace_path = result_dir / "workspace" / "result.json"
    duration = 102377 / 16000
    audio_id = "a" * 64
    canonical_request = resolved_request()
    config_digest = canonical_sha256(canonical_request)
    write_workspace_result(
        workspace_path,
        audio_id=audio_id,
        config_digest=config_digest,
        text="末",
        items=[AlignmentItem("末", 6.08, duration, None)],
        duration=duration,
        provider="faster-whisper",
        language="zh",
    )
    (result_dir / "transcribe.log").write_text("test\n", encoding="utf-8")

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
    )
    transcript_path = result_dir / "transcript.json"
    original_manifest = manifest_path.read_bytes()
    original_transcript = transcript_path.read_bytes()
    manifest = read_json(manifest_path)

    assert load_result(manifest_path).transcript["segments"][0]["end"] == duration
    assert load_result(manifest_path).transcript["items"][0]["end"] == duration

    transcript_path.unlink()
    publish_result(
        manifest_path.parent,
        audio=manifest["audio"],
        request=manifest["request"],
        replace_existing=True,
    )

    assert transcript_path.read_bytes() == original_transcript
    assert manifest_path.read_bytes() == original_manifest
    assert read_json(manifest_path)["artifact_sha256"] == manifest["artifact_sha256"]


def test_preprocessing_decodes_and_runs_vad_once_before_language_resolution(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    calls = {"decode": 0, "vad": 0, "language": 0}

    def decode(_path: Path):
        calls["decode"] += 1
        return [0.0] * 16_000

    def vad(normalized):
        calls["vad"] += 1
        assert normalized.sample_count == 16_000
        return [(100, 300)]

    def detect(samples):
        calls["language"] += 1
        assert len(samples) == 200
        return "zh"

    run_transcribe(
        audio,
        provider="faster-whisper",
        results_dir=workspace_tmp_path / "results",
        decoder=decode,
        vad_detector=vad,
        language_detector=detect,
        engine=_engine_calls([]),
    )

    assert calls == {"decode": 1, "vad": 1, "language": 1}


def test_specified_language_does_not_run_vad_for_engine(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")

    run_transcribe(
        audio,
        language="zh",
        provider="faster-whisper",
        results_dir=workspace_tmp_path / "results",
        decoder=lambda _path: _samples(),
        vad_detector=lambda _audio: pytest.fail("VAD ran for a specified language"),
        engine=_engine_calls([]),
    )


def test_invalid_workspace_without_manifest_is_rebuilt(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    calls: list[int] = []
    kwargs = {
        "language": "zh",
        "provider": "faster-whisper",
        "results_dir": workspace_tmp_path / "results",
        "decoder": lambda _path: _samples(),
        "engine": _engine_calls(calls),
    }
    first = run_transcribe(audio, **kwargs).manifest_path
    workspace_path = first.parent / "workspace" / "result.json"
    workspace_path.write_text("{", encoding="utf-8")
    first.unlink()
    (first.parent / "transcript.json").unlink()

    rebuilt = run_transcribe(audio, **kwargs).manifest_path

    assert rebuilt == first
    assert calls == [1, 1]
    load_result(rebuilt)


def test_missing_public_artifact_is_rebuilt_without_inference(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    calls: list[int] = []
    kwargs = {
        "language": "zh",
        "provider": "faster-whisper",
        "results_dir": workspace_tmp_path / "results",
        "decoder": lambda _path: _samples(),
        "engine": _engine_calls(calls),
    }
    manifest_path = run_transcribe(audio, **kwargs).manifest_path
    original_manifest = manifest_path.read_bytes()
    (manifest_path.parent / "transcript.json").unlink()

    assert run_transcribe(audio, **kwargs).manifest_path == manifest_path
    assert calls == [1]
    assert manifest_path.read_bytes() == original_manifest
    load_result(manifest_path)


def test_workspace_without_current_fields_is_rejected(
    workspace_tmp_path: Path,
) -> None:
    result_dir = workspace_tmp_path / "result"
    workspace_path = result_dir / "workspace" / "result.json"
    audio_id = "a" * 64
    canonical_request = resolved_request()
    config_digest = canonical_sha256(canonical_request)
    write_json_atomic(
        workspace_path,
        {
            "schema_version": 1,
            "plan": {
                "source": {"sample_count": 16_000, "sample_rate": 16_000},
                "provider_request": {
                    "provider": "faster-whisper",
                    "language": "zh",
                },
            },
            "text": "原文。",
            "words": [
                {"text": "原文", "start": 0.0, "end": 0.5, "probability": 0.8},
                {"text": "。", "start": 0.5, "end": 0.6, "probability": None},
            ],
            "segments": [],
        },
    )
    (result_dir / "transcribe.log").write_text("test\n", encoding="utf-8")

    with pytest.raises(ResultValidationError, match="Invalid workspace result"):
        publish_result(
            result_dir,
            audio={
                "id": audio_id,
                "size": 10,
                "sample_count": 16_000,
                "sample_rate": 16_000,
                "duration": 1.0,
            },
            request={"config_digest": config_digest, **canonical_request},
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda workspace: workspace.__setitem__("extra", True),
        lambda workspace: workspace.__setitem__("audio_id", "b" * 64),
        lambda workspace: workspace.__setitem__("config_digest", "c" * 64),
        lambda workspace: workspace.__setitem__("duration", "1.0"),
        lambda workspace: workspace.__setitem__("duration", 2.0),
        lambda workspace: workspace.__setitem__("provider", 1),
        lambda workspace: workspace.__setitem__("provider", "qwen3-asr"),
        lambda workspace: workspace.__setitem__("language", []),
        lambda workspace: workspace.__setitem__("language", "zh"),
        lambda workspace: workspace["items"][0].__setitem__("extra", True),
        lambda workspace: workspace["items"][0].__setitem__("start", "0.0"),
        lambda workspace: workspace["items"][0].__setitem__("end", 0.0),
        lambda workspace: workspace["items"][0].__setitem__("probability", True),
    ],
)
def test_publication_rejects_corrupt_workspace_shape_and_types(
    workspace_tmp_path: Path,
    mutate,
) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request = _publication_inputs(result_dir)
    workspace_path = result_dir / "workspace" / "result.json"
    workspace = read_json(workspace_path)
    mutate(workspace)
    write_json_atomic(workspace_path, workspace)

    with pytest.raises(ResultValidationError, match="Invalid workspace result"):
        publish_result(result_dir, audio=audio, request=request)

    assert not (result_dir / "manifest.json").exists()


def test_publication_rejects_qwen_probability_in_workspace(
    workspace_tmp_path: Path,
) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request = _publication_inputs(result_dir, provider="qwen3-asr")
    workspace_path = result_dir / "workspace" / "result.json"
    workspace = read_json(workspace_path)
    workspace["items"][0]["probability"] = 0.9
    write_json_atomic(workspace_path, workspace)

    with pytest.raises(ResultValidationError, match="Invalid workspace result"):
        publish_result(result_dir, audio=audio, request=request)


def test_candidate_validation_failure_never_publishes_manifest(
    workspace_tmp_path: Path,
) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request = _publication_inputs(result_dir)
    request.pop("alignment_policy")
    request["config_digest"] = canonical_sha256(
        {key: value for key, value in request.items() if key != "config_digest"}
    )
    workspace_path = result_dir / "workspace" / "result.json"
    workspace = read_json(workspace_path)
    workspace["config_digest"] = request["config_digest"]
    write_json_atomic(workspace_path, workspace)

    with pytest.raises(ResultValidationError, match="alignment_policy"):
        publish_result(result_dir, audio=audio, request=request)

    assert not (result_dir / "manifest.json").exists()
    assert not (result_dir / "transcript.json").exists()
    assert not list(result_dir.glob(".publication-*"))


def test_existing_complete_manifest_is_never_overwritten(
    workspace_tmp_path: Path,
) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request = _publication_inputs(result_dir)
    manifest_path = publish_result(result_dir, audio=audio, request=request)
    before = {
        path.name: path.read_bytes() for path in result_dir.iterdir() if path.is_file()
    }

    with pytest.raises(ResultValidationError, match="already exists"):
        publish_result(result_dir, audio=audio, request=request)

    assert {
        path.name: path.read_bytes() for path in result_dir.iterdir() if path.is_file()
    } == before
    load_result(manifest_path)


def test_recovery_republishes_workspace_that_changes_published_digest(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    kwargs = {
        "language": "zh",
        "provider": "faster-whisper",
        "results_dir": workspace_tmp_path / "results",
        "decoder": lambda _path: _samples(),
        "engine": _engine_calls([]),
    }
    manifest_path = run_transcribe(audio, **kwargs).manifest_path
    original = load_result(manifest_path)
    workspace_path = manifest_path.parent / "workspace" / "result.json"
    workspace = read_json(workspace_path)
    workspace["text"] = "再见。"
    workspace["items"] = [
        {"text": "再见", "start": 0.0, "end": 0.5, "probability": None},
        {"text": "。", "start": 0.5, "end": 0.6, "probability": None},
    ]
    write_json_atomic(workspace_path, workspace)
    (manifest_path.parent / "transcript.json").unlink()

    assert run_transcribe(audio, **kwargs).manifest_path == manifest_path
    result = load_result(manifest_path)
    assert result.manifest["audio"] == original.manifest["audio"]
    assert result.manifest["request"] == original.manifest["request"]
    assert result.manifest["artifact_sha256"] != original.manifest["artifact_sha256"]
    assert result.transcript["segments"][0]["text"] == "再见。"
    log = (manifest_path.parent / "transcribe.log").read_text(encoding="utf-8")
    assert "WARNING" in log
    assert original.manifest["artifact_sha256"]["transcript"] in log
    assert result.manifest["artifact_sha256"]["transcript"] in log
    assert "再见" not in log and "你好" not in log


@pytest.mark.parametrize("identity_field", ["audio_id", "config_digest"])
def test_recovery_rejects_workspace_with_wrong_identity(
    workspace_tmp_path: Path,
    identity_field: str,
) -> None:
    result_dir = workspace_tmp_path / "result"
    audio, request = _publication_inputs(result_dir)
    manifest_path = publish_result(result_dir, audio=audio, request=request)
    workspace_path = result_dir / "workspace" / "result.json"
    workspace = read_json(workspace_path)
    workspace[identity_field] = "f" * 64
    write_json_atomic(workspace_path, workspace)
    (result_dir / "transcript.json").unlink()

    with pytest.raises(ResultValidationError, match="Invalid workspace result"):
        publish_result(result_dir, audio=audio, request=request, replace_existing=True)

    assert manifest_path.is_file()


def test_empty_result_never_publishes_complete_manifest(
    workspace_tmp_path: Path,
) -> None:
    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    results = workspace_tmp_path / "results"

    with pytest.raises(NoSpeechDetectedError, match="No recognizable speech"):
        run_transcribe(
            audio,
            language="en",
            provider="faster-whisper",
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
        language="en",
        provider="faster-whisper",
        results_dir=workspace_tmp_path / "results",
        decoder=lambda _path: _samples(),
        engine=lambda *_args: AlignedTranscript(
            "echo echo",
            (
                AlignmentItem("echo", 0.1004, 0.1004, 0.9),
                AlignmentItem("echo", 0.1004, 0.5, 0.8),
            ),
        ),
    ).manifest_path

    result = load_result(manifest_path)
    assert [item["text"] for item in result.transcript["items"]] == ["echo echo"]
    log_text = (manifest_path.parent / "transcribe.log").read_text(encoding="utf-8")
    assert log_text.count("action=reconcile merged_zero_duration=1") == 1


def test_workspace_normalizes_public_text_and_items(workspace_tmp_path: Path) -> None:
    workspace_path = workspace_tmp_path / "result.json"

    write_workspace_result(
        workspace_path,
        audio_id="a" * 64,
        config_digest="b" * 64,
        text="Ａ臺灣。",
        items=[AlignmentItem("Ａ臺灣。", 0.0, 0.5, None)],
        duration=1.0,
        provider="faster-whisper",
        language="zh",
    )

    workspace = read_json(workspace_path)
    assert workspace["audio_id"] == "a" * 64
    assert workspace["config_digest"] == "b" * 64
    assert "schema_version" not in workspace
    assert workspace["text"] == "A台湾。"
    assert workspace["items"][0]["text"] == "A台湾。"


def test_workspace_projects_phrase_normalization_onto_items(
    workspace_tmp_path: Path,
) -> None:
    workspace_path = workspace_tmp_path / "result.json"

    write_workspace_result(
        workspace_path,
        audio_id="a" * 64,
        config_digest="b" * 64,
        text="彷彿",
        items=[
            AlignmentItem("彷", 0.0, 0.2, 0.9),
            AlignmentItem("彿", 0.2, 0.5, 0.8),
        ],
        duration=1.0,
        provider="faster-whisper",
        language="zh",
    )

    assert read_json(workspace_path)["items"] == [
        {"text": "仿", "start": 0.0, "end": 0.2, "probability": 0.9},
        {"text": "佛", "start": 0.2, "end": 0.5, "probability": 0.8},
    ]


def test_workspace_merges_items_for_length_changing_normalization(
    workspace_tmp_path: Path,
) -> None:
    workspace_path = workspace_tmp_path / "result.json"

    write_workspace_result(
        workspace_path,
        audio_id="a" * 64,
        config_digest="b" * 64,
        text="㍿",
        items=[AlignmentItem("㍿", 0.1, 0.6, 0.7)],
        duration=1.0,
        provider="faster-whisper",
        language="en",
    )

    workspace = read_json(workspace_path)
    assert workspace["text"] == "株式会社"
    assert workspace["items"] == [
        {"text": "株式会社", "start": 0.1, "end": 0.6, "probability": 0.7}
    ]


def test_non_zh_workspace_only_applies_nfkc(workspace_tmp_path: Path) -> None:
    workspace_path = workspace_tmp_path / "result.json"

    write_workspace_result(
        workspace_path,
        audio_id="a" * 64,
        config_digest="b" * 64,
        text="Ａ臺灣",
        items=[AlignmentItem("Ａ臺灣", 0.0, 0.5, None)],
        duration=1.0,
        provider="faster-whisper",
        language="yue",
    )

    assert read_json(workspace_path)["text"] == "A臺灣"


def test_cache_hit_and_workspace_recovery_avoid_duplicate_manifest_and_workspace_reads(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import audio_transcribe_contract._loader as contract_loader

    import scripts.artifacts as artifacts_mod
    import scripts.transcribe as transcribe_mod

    audio = workspace_tmp_path / "audio.bin"
    audio.write_bytes(b"audio")
    kwargs = {
        "language": "zh",
        "provider": "faster-whisper",
        "results_dir": workspace_tmp_path / "results",
        "decoder": lambda _path: _samples(),
        "engine": _engine_calls([]),
    }
    manifest_path = run_transcribe(audio, **kwargs).manifest_path

    # 1. Cache hit: manifest loaded once, workspace never loaded.
    manifest_paths: list[Path] = []
    workspace_loads = 0
    real_load_manifest = contract_loader.load_manifest
    real_load_workspace = artifacts_mod.load_workspace_result

    def count_manifest(path):
        manifest_paths.append(Path(path).resolve())
        return real_load_manifest(path)

    def count_workspace(*args, **kwargs):
        nonlocal workspace_loads
        workspace_loads += 1
        return real_load_workspace(*args, **kwargs)

    monkeypatch.setattr(contract_loader, "load_manifest", count_manifest)
    monkeypatch.setattr(artifacts_mod, "load_manifest", count_manifest)
    monkeypatch.setattr(artifacts_mod, "load_workspace_result", count_workspace)
    monkeypatch.setattr(transcribe_mod, "load_workspace_result", count_workspace)

    assert run_transcribe(audio, **kwargs).manifest_path == manifest_path
    assert manifest_paths == [manifest_path]
    assert workspace_loads == 0

    # 2. Recovery from valid workspace when body is damaged:
    # existing manifest loaded once (plus staged candidate validation),
    # workspace validated once.
    (manifest_path.parent / "transcript.json").write_bytes(b"damaged")
    manifest_paths.clear()
    workspace_loads = 0
    assert run_transcribe(audio, **kwargs).manifest_path == manifest_path
    assert manifest_paths.count(manifest_path) == 1
    assert workspace_loads == 1
    load_result(manifest_path)
