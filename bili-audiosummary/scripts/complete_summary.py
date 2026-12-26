from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.config import SKILL_ROOT
from scripts.process_logging import (
    create_timestamped_log_path,
    error,
    file_logging,
    filesystem_cli,
    get_logger,
    report_failure,
)
from scripts.process_logging import result as log_result
from scripts.runtime_paths import RuntimePaths, add_data_dir_argument
from scripts.summary_job import (
    JobValidationError,
    load_job,
    publish_job,
    require_configured_job_path,
    resolve_local_path,
)
from scripts.transcript_output import validate_segments
from scripts.utils import read_json

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str]


def validate_summary(summary_path: Path) -> ValidationResult:
    if not summary_path.exists():
        return ValidationResult(False, [f"summary file does not exist: {summary_path}"])

    try:
        text = summary_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ValidationResult(False, ["summary file is not valid UTF-8"])

    errors: list[str] = []
    if not text.strip():
        errors.append("summary body is empty")
    return ValidationResult(not errors, errors)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and complete a Bilibili summary job."
    )
    parser.add_argument("job", type=Path, help="Path to summary_job.json.")
    add_data_dir_argument(parser)
    return parser.parse_args(argv)


def _validate_source(job_path: Path, job: dict[str, Any]) -> None:
    transcript = job["transcript"]
    transcript_path = resolve_local_path(
        job_path, transcript["path"], "transcript.path"
    )
    if not transcript_path.is_file():
        raise JobValidationError(f"transcript does not exist: {transcript_path}")
    if transcript["source"] == "bilibili_subtitle":
        transcript_payload = read_json(transcript_path)
        if (
            not isinstance(transcript_payload, dict)
            or transcript_payload.get("bvid") != job["video"]["bvid"]
            or transcript_payload.get("source") != "subtitle"
        ):
            raise JobValidationError("subtitle transcript is invalid")
        try:
            validate_segments(transcript_payload.get("segments"))
        except ValueError as exc:
            raise JobValidationError(f"subtitle transcript is invalid: {exc}") from exc


def complete_summary(
    job_path: Path,
    *,
    results_dir: Path | None = None,
) -> tuple[dict[str, Any], ValidationResult]:
    require_configured_job_path(
        job_path.absolute(), results_dir or RuntimePaths.resolve().results_dir
    )
    job_path = job_path.resolve()
    job = load_job(job_path)
    if job["status"] not in {"prompt_ready", "complete"}:
        raise JobValidationError(
            f"cannot complete summary job from status {job['status']!r}"
        )

    try:
        _validate_source(job_path, job)

        prompt_path = resolve_local_path(job_path, job["prompt"]["path"], "prompt.path")
        if not prompt_path.is_file():
            raise JobValidationError(f"summary prompt does not exist: {prompt_path}")
        summary_path = resolve_local_path(
            job_path, job["prompt"]["summary_path"], "prompt.summary_path"
        )
        result = validate_summary(summary_path)
    except (OSError, ValueError):
        if job["status"] == "complete":
            publish_job(job_path, {**job, "status": "prompt_ready"})
        raise
    if not result.ok:
        if job["status"] == "complete":
            job = {**job, "status": "prompt_ready"}
            publish_job(job_path, job)
        return job, result

    if job["status"] != "complete":
        job = {**job, "status": "complete"}
        publish_job(job_path, job)
    return job, result


@filesystem_cli
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = RuntimePaths.resolve(args.data_dir, root=SKILL_ROOT)
    log_path = create_timestamped_log_path(paths.logs_dir, "complete")
    with file_logging(log_path) as active_log:
        try:
            resolved_job_path = args.job.resolve()
            job, validation = complete_summary(args.job, results_dir=paths.results_dir)
        except (OSError, ValueError) as exc:
            report_failure(exc, active_log)
            return 1
        if not validation.ok:
            message = "Summary validation failed:\n" + "\n".join(
                f"- {item}" for item in validation.errors
            )
            error(logger, "%s\nFull log: %s", message, active_log)
            return 1
        log_result(logger, "Summary validation passed.")
        log_result(
            logger,
            "Summary job is %s: %s",
            job["status"],
            resolved_job_path,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
