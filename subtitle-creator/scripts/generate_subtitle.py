from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
from pathlib import Path

from scripts.runtime_paths import RuntimePaths, add_data_dir_argument
from scripts.subtitle_rendering import (
    DEFAULT_SUBTITLE_OPTIONS,
    expected_subtitle_bytes,
    validate_subtitle_options,
)

from .process_logging import emit, get_logger
from .subtitle_job import (
    ArgumentParser,
    SubtitleJobError,
    atomic_write_bytes,
    atomic_write_json,
    load_job,
    run_cli,
    validate_job,
)


def _positive_seconds(value: str) -> Decimal:
    try:
        number = Decimal(value)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("seconds must be finite and positive") from error
    if not number.is_finite() or number <= 0:
        raise argparse.ArgumentTypeError("seconds must be finite and positive")
    return number


def _positive_chars(value: str) -> int:
    if not value.isascii() or not value.isdecimal() or int(value) <= 0:
        raise argparse.ArgumentTypeError("target-chars must be a positive integer")
    return int(value)


def generate_subtitle(
    job_path: Path,
    *,
    results_dir: Path | None = None,
    target_chars: int | None = None,
    target_seconds: Decimal | float | None = None,
    min_gap: Decimal | float | None = None,
    output_format: str | None = None,
) -> Path:
    if not job_path.is_absolute():
        raise SubtitleJobError("subtitle job path must be absolute")
    job_path = job_path.resolve()
    if not job_path.is_file():
        raise SubtitleJobError(f"subtitle job is not a regular file: {job_path}")

    job = load_job(job_path)
    transcripts = validate_job(job_path, job, results_dir=results_dir, allow_stale_derived=True)
    if transcripts is None:
        raise SubtitleJobError("subtitle job has no bound transcription")

    artifacts = job["artifacts"]
    options = dict(job["subtitle_options"] or DEFAULT_SUBTITLE_OPTIONS)
    if target_chars is not None:
        options["target_chars"] = target_chars
    for field, value in (("target_seconds", target_seconds), ("min_gap", min_gap)):
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (Decimal, int, float)):
                raise SubtitleJobError(f"{field} must be a number")
            options[field] = Decimal(str(value))
    options = validate_subtitle_options(options)
    if output_format is None:
        recorded = artifacts["subtitle"]
        output_format = Path(recorded).suffix.lower().removeprefix(".") if recorded else "srt"
    if output_format not in {"srt", "json"}:
        raise SubtitleJobError("subtitle format must be srt or json")
    subtitle_path = (job_path.parent / f"subtitle.{output_format}").resolve()
    expected_subtitle = expected_subtitle_bytes(
        transcripts.normalized,
        transcripts.baseline,
        options,
        output_format=output_format,
        warn=True,
        validated=True,
    )
    atomic_write_bytes(subtitle_path, expected_subtitle)

    job["changed_segment_ids"] = transcripts.changed_segment_ids
    job["subtitle_options"] = options
    artifacts["subtitle"] = str(subtitle_path)
    atomic_write_json(job_path, job)
    return subtitle_path


def _handle(arguments: argparse.Namespace, paths: RuntimePaths) -> int:
    subtitle_path = generate_subtitle(
        Path(arguments.subtitle_job_path),
        results_dir=paths.results_dir,
        target_chars=arguments.target_chars,
        target_seconds=arguments.target_seconds,
        min_gap=arguments.min_gap,
        output_format=arguments.format,
    )
    emit(get_logger(__name__), "subtitle: %s", subtitle_path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Generate and publish JSON or SRT subtitles.")
    parser.add_argument("subtitle_job_path", help="Absolute path to subtitle_job.json.")
    parser.add_argument("--target-chars", type=_positive_chars, help="非空白码点软目标，默认 24。")
    parser.add_argument("--target-seconds", type=_positive_seconds, help="时长软目标，默认 6 秒。")
    parser.add_argument("--min-gap", type=_positive_seconds, help="最小停顿，默认 0.2 秒。")
    parser.add_argument(
        "--format",
        choices=("srt", "json"),
        help="输出格式；省略时沿用当前产物格式，首次默认 srt。",
    )
    add_data_dir_argument(parser)
    return run_cli("generate-subtitle", parser, argv, _handle)


if __name__ == "__main__":
    raise SystemExit(main())
