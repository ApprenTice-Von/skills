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
        lambda *_args, **_kwargs: transcribe.TranscribeOutcome(manifest),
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


def test_main_skips_no_speech_without_publishing_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture audio")
    data_dir = tmp_path / "runtime"
    original = transcribe.run_transcribe
    args = [str(audio), "--data-dir", str(data_dir), "--provider", "cohere-nano"]
    message = "No recognizable speech remained after transcription."

    def engine(*_args):
        return AlignedTranscript("嗯。", (AlignmentItem("嗯", 101.36, 101.36),))

    def run(*args, **kwargs):
        return original(
            *args,
            **kwargs,
            decoder=lambda _: np.zeros(16_000, dtype=np.float32),
            engine=engine,
        )

    monkeypatch.setattr(transcribe, "run_transcribe", run)
    assert transcribe.main(args) == transcribe.EXIT_CODE_NO_SPEECH == 3
    captured = capsys.readouterr()
    assert captured.out == ""
    diagnostic, log = captured.err.splitlines()
    assert diagnostic == f"Transcription skipped (no speech): {message}"
    assert log.startswith("Full log: ")
    assert Path(log.removeprefix("Full log: ")).is_file()
    assert not list(data_dir.rglob("manifest.json"))


def test_transcribe_parse_args_uses_provider() -> None:
    args = transcribe.parse_args(["audio.wav", "--provider", "cohere-nano"])

    assert args.provider == "cohere-nano"
    assert not hasattr(args, "model")


def test_transcribe_parse_args_rejects_old_qwen_provider() -> None:
    with pytest.raises(SystemExit):
        transcribe.parse_args(["audio.wav", "--provider", "qwen3"])


def test_transcribe_parse_args_rejects_model_provider_alias() -> None:
    with pytest.raises(SystemExit):
        transcribe.parse_args(["audio.wav", "--model", "qwen3"])


def test_benchmark_parse_args_uses_provider() -> None:
    args = benchmark.parse_args(["--provider", "cohere"])

    assert args.provider == ["cohere"]
    assert not hasattr(args, "model")


def test_benchmark_parse_args_rejects_model_provider_alias() -> None:
    with pytest.raises(SystemExit):
        benchmark.parse_args(["audio.wav", "--model", "qwen3"])


def test_benchmark_defaults_to_one_repetition() -> None:
    args = benchmark.parse_args([])

    config = benchmark.resolve_config(args)

    assert args.repetitions is None
    assert config["repetitions"] == 1


def test_benchmark_config_is_canonical_and_partial_resume_inherits() -> None:
    args = benchmark.parse_args(
        [
            "--provider",
            "cohere-nano",
            "--provider",
            "cohere",
            "--provider",
            "cohere-nano",
            "--language",
            "en",
        ]
    )
    config = benchmark.resolve_config(args)

    assert config["providers"] == ["cohere", "cohere-nano"]
    assert config["languages"] == ["en"]
    resumed = argparse.Namespace(
        provider=["cohere-nano", "cohere"],
        language=None,
        minutes=None,
        repetitions=None,
    )
    assert benchmark.resolve_config(resumed, config) == config


def test_argument_error_distinct_from_no_speech():
    with pytest.raises(SystemExit) as error:
        transcribe.main(["dummy.wav", "--language", "zh"])
    assert error.value.code == 2
    assert error.value.code != transcribe.EXIT_CODE_NO_SPEECH


@pytest.mark.parametrize("parser", [transcribe.parse_args, benchmark.parse_args])
@pytest.mark.parametrize("option", ["--batch-size", "--cpu-threads"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_execution_arguments_require_positive_integer(parser, option, value):
    paths = ["audio.wav"] if parser is transcribe.parse_args else []
    with pytest.raises(SystemExit) as error:
        parser([*paths, option, value])
    assert error.value.code == 2


def test_transcribe_forwards_execution_arguments(monkeypatch):
    def run(path, **kwargs):
        assert kwargs["batch_size"] == 3
        assert kwargs["cpu_threads"] == 5
        return transcribe.TranscribeOutcome(Path("manifest.json"))

    monkeypatch.setattr(transcribe, "run_transcribe", run)
    assert (
        transcribe.main(["input.wav", "--batch-size", "3", "--cpu-threads", "5"]) == 0
    )


def test_benchmark_freezes_execution_arguments():
    args = benchmark.parse_args(["--batch-size", "3", "--cpu-threads", "5"])
    config = benchmark.resolve_config(args)
    inherited = benchmark.resolve_config(
        benchmark.parse_args(["--cpu-threads", "5"]), config
    )
    assert inherited == config
    for run in benchmark.build_matrix(**inherited):
        assert (run["batch_size"], run["cpu_threads"]) == (3, 5)
    with pytest.raises(ValueError, match="differs"):
        benchmark.resolve_config(benchmark.parse_args(["--batch-size", "4"]), config)


def test_known_alignment_failure_is_explained(tmp_path, monkeypatch, capsys):
    from scripts.asr.alignment import AlignmentContractError

    def fail(*args, **kwargs):
        raise AlignmentContractError("Cohere 第 2 片拆分重试后仍异常")

    monkeypatch.setattr(transcribe, "run_transcribe", fail)
    assert transcribe.main(["audio.wav", "--data-dir", str(tmp_path)]) == 1
    output = capsys.readouterr()
    assert not output.out
    assert (
        "audio.wav" in output.err
        and "未发布结果" in output.err
        and "第 2 片" in output.err
    )
    log = Path(output.err.split("Full log: ")[1].strip()).read_text(encoding="utf8")
    assert "拆分重试" in log
    assert "Traceback" not in log + output.err
