from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pytest

from benchmark import runner as benchmark
from scripts import transcribe
from scripts.asr.alignment import AlignedTranscript, AlignmentItem
from scripts.process_logging import filtered_log_messages

pytestmark = pytest.mark.usefixtures("installed_models")


@pytest.mark.parametrize(
    ("logger_name", "message"),
    [
        (
            "speechbrain.dataio.encoder",
            "CategoricalEncoder.expect_len was never called: continuing",
        ),
        (
            "transformers.generation.utils",
            "Setting `pad_token_id` to `eos_token_id`:123 for open-end generation.",
        ),
    ],
)
def test_filtered_log_messages_suppresses_only_target_prefix(
    logger_name: str,
    message: str,
) -> None:
    logger = logging.getLogger(logger_name)
    records: list[logging.LogRecord] = []

    class CollectingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = CollectingHandler()
    previous_handlers = list(logger.handlers)
    previous_level = logger.level
    previous_propagate = logger.propagate
    try:
        logger.handlers[:] = [handler]
        logger.setLevel(logging.WARNING)
        logger.propagate = False
        with filtered_log_messages():
            logger.warning(message)
            logger.warning("A different warning")
        logger.warning(message)
    finally:
        logger.handlers[:] = previous_handlers
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate

    assert [record.getMessage() for record in records] == [
        "A different warning",
        message,
    ]


@pytest.mark.parametrize(
    ("elapsed", "formatted"),
    [
        (12.34, "12.34s"),
        (123.45, "2m 03.45s"),
        (3723.45, "1h 2m 03.45s"),
    ],
)
def test_main_reports_elapsed_time_before_manifest(
    elapsed: float,
    formatted: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = Path("manifest.json")
    times = iter((10.0, 10.0 + elapsed))
    monkeypatch.setattr(transcribe.time, "perf_counter", lambda: next(times))
    monkeypatch.setattr(
        transcribe,
        "run_transcribe",
        lambda *_args, **_kwargs: transcribe.TranscribeOutcome(manifest, None),
    )

    assert transcribe.main(["audio.wav"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        f"[Stage] Transcribe completed in {formatted}",
        f"manifest: {manifest}",
    ]


def test_main_does_not_report_completion_when_transcription_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(transcribe.time, "perf_counter", lambda: 10.0)

    def fail(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(transcribe, "run_transcribe", fail)

    assert transcribe.main(["audio.wav"]) == 1

    captured = capsys.readouterr()
    assert "Transcribe completed" not in captured.out
    assert "Transcription failed: boom" in captured.err


@pytest.mark.parametrize(
    ("stage", "message"),
    [
        ("vad", "No usable speech detected for language identification."),
        ("engine", "No recognizable speech remained after transcription."),
    ],
)
def test_main_skips_no_speech_without_publishing_manifest(
    stage: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture audio")
    data_dir = tmp_path / "runtime"
    original = transcribe.run_transcribe
    args = [str(audio), "--data-dir", str(data_dir), "--provider", "faster-whisper"]
    if stage == "engine":
        args.extend(["--language", "zh"])

    def must_not_detect(_samples):
        pytest.fail("language detector should not run")

    def engine(*_args):
        assert stage == "engine"
        return AlignedTranscript("嗯。", (AlignmentItem("嗯", 101.36, 101.36),))

    def run(*args, **kwargs):
        return original(
            *args,
            **kwargs,
            decoder=lambda _: np.zeros(16_000, dtype=np.float32),
            vad_detector=lambda _: [],
            language_detector=must_not_detect,
            engine=engine,
        )

    monkeypatch.setattr(transcribe, "run_transcribe", run)
    assert transcribe.main(args) == transcribe.EXIT_CODE_NO_SPEECH == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    diagnostic, log = captured.err.splitlines()
    assert diagnostic == f"Transcription skipped (no speech): {message}"
    assert log.startswith("Full log: ")
    assert Path(log.removeprefix("Full log: ")).is_file()
    assert not list(data_dir.rglob("manifest.json"))


def test_transcribe_parse_args_uses_provider() -> None:
    args = transcribe.parse_args(["audio.wav", "--provider", "qwen3-asr"])

    assert args.provider == "qwen3-asr"
    assert not hasattr(args, "model")


def test_transcribe_parse_args_rejects_old_qwen_provider() -> None:
    with pytest.raises(SystemExit):
        transcribe.parse_args(["audio.wav", "--provider", "qwen3"])


def test_transcribe_parse_args_rejects_model_provider_alias() -> None:
    with pytest.raises(SystemExit):
        transcribe.parse_args(["audio.wav", "--model", "qwen3"])


def test_benchmark_parse_args_uses_provider() -> None:
    args = benchmark.parse_args(["--provider", "faster-whisper"])

    assert args.provider == ["faster-whisper"]
    assert not hasattr(args, "model")


def test_benchmark_parse_args_rejects_model_provider_alias() -> None:
    with pytest.raises(SystemExit):
        benchmark.parse_args(["audio.wav", "--model", "qwen3"])


def test_benchmark_defaults_to_three_repetitions() -> None:
    args = benchmark.parse_args([])

    config = benchmark.resolve_config(args)

    assert args.repetitions is None
    assert config["repetitions"] == 3


def test_benchmark_config_is_canonical_and_partial_resume_inherits() -> None:
    args = benchmark.parse_args(
        [
            "--provider",
            "qwen3-asr",
            "--provider",
            "faster-whisper",
            "--provider",
            "qwen3-asr",
            "--language",
            "en",
        ]
    )
    config = benchmark.resolve_config(args)

    assert config["providers"] == ["faster-whisper", "qwen3-asr"]
    assert config["languages"] == ["en"]
    resumed = argparse.Namespace(
        provider=["qwen3-asr", "faster-whisper"],
        language=None,
        minutes=None,
        mode=None,
        repetitions=None,
    )
    assert benchmark.resolve_config(resumed, config) == config
