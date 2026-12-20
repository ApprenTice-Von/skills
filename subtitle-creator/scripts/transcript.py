from __future__ import annotations

import argparse
import hashlib
import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal, NoReturn, overload

from scripts.subtitle_rendering import validate_segment_timeline
from scripts.transcript_validation import compare_normalized_correction

from .process_logging import (
    LoggingSession,
    create_workflow_log_path,
    detail,
    filesystem_cli,
    get_logger,
    result,
)
from .runtime_paths import RuntimePaths, add_data_dir_argument
from .subtitle_job import (
    SubtitleJobError,
    load_job,
    publish_transcript,
    read_json_object,
    transcript_json,
    validate_job,
    validate_job_identity,
)


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise SubtitleJobError(message)


def _segment_id(value: str) -> int | str:
    if value == "all":
        return value
    if not value.isascii() or not value.isdecimal():
        raise SubtitleJobError("id must be a non-negative integer or all")
    return int(value)


def _context(value: str) -> int:
    parsed = _segment_id(value)
    if not isinstance(parsed, int):
        raise SubtitleJobError("context must be a non-negative integer")
    return parsed


def _seconds(value: str) -> Decimal:
    try:
        seconds = Decimal(value)
    except InvalidOperation as error:
        raise SubtitleJobError("time must be a finite non-negative number of seconds") from error
    if not seconds.is_finite() or seconds < 0:
        raise SubtitleJobError("time must be a finite non-negative number of seconds")
    return seconds


def _show_time_range(
    command: str,
    segment_id: int | str | None,
    context: int | None,
    start: Decimal | float | None,
    end: Decimal | float | None,
) -> tuple[Decimal, Decimal] | None:
    if start is None and end is None:
        return None
    if command != "show" or segment_id is not None or context is not None:
        raise SubtitleJobError("time range requires show without id or context")
    if start is None or end is None:
        raise SubtitleJobError("time range requires both start and end")
    if any(
        isinstance(value, bool) or not isinstance(value, (Decimal, int, float))
        for value in (start, end)
    ):
        raise SubtitleJobError("time must be a finite non-negative number of seconds")
    first, last = _seconds(str(start)), _seconds(str(end))
    if first >= last:
        raise SubtitleJobError("time range requires start < end")
    return first, last


def _load_bound_baseline(
    job_path: Path, job: dict[str, Any], results_dir: Path | None
) -> tuple[bytes, dict[str, Any]]:
    validate_job_identity(job_path, job, results_dir=results_dir)
    if job["status"] != "transcription_bound":
        raise SubtitleJobError("subtitle job has no bound transcription")
    artifacts = job["artifacts"]
    baseline_path = Path(artifacts["before_correction"])
    if not baseline_path.is_file():
        raise SubtitleJobError("before-correction artifact digest mismatch")
    baseline_bytes = baseline_path.read_bytes()
    if hashlib.sha256(baseline_bytes).hexdigest() != artifacts["before_correction_sha256"]:
        raise SubtitleJobError("before-correction artifact digest mismatch")
    baseline = read_json_object(baseline_path, decimal_numbers=True)
    compare_normalized_correction(baseline, baseline)
    validate_segment_timeline(baseline)
    return baseline_bytes, baseline


def _validate_edits(edits: Any) -> list[dict[str, Any]]:
    if not isinstance(edits, list) or not edits:
        raise SubtitleJobError("edits must be a non-empty array of {id, text} objects")
    seen: set[int] = set()
    for edit in edits:
        if (
            not isinstance(edit, dict)
            or set(edit) != {"id", "text"}
            or type(edit["id"]) is not int
            or edit["id"] < 0
            or not isinstance(edit["text"], str)
            or not edit["text"].strip()
        ):
            raise SubtitleJobError(
                "each edit requires a non-negative integer id and non-blank text"
            )
        if edit["id"] in seen:
            raise SubtitleJobError("edits must not contain duplicate ids")
        seen.add(edit["id"])
    return edits


@overload
def operate(
    command: Literal["show"],
    job_path: Path,
    segment_id: int | str | None = None,
    *,
    context: int | None = None,
    start: Decimal | float | None = None,
    end: Decimal | float | None = None,
    text: str | None = None,
    edits: list[dict[str, Any]] | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]: ...


@overload
def operate(
    command: Literal["edit", "reset"],
    job_path: Path,
    segment_id: int | str | None = None,
    *,
    context: int | None = None,
    start: Decimal | float | None = None,
    end: Decimal | float | None = None,
    text: str | None = None,
    edits: list[dict[str, Any]] | None = None,
    results_dir: Path | None = None,
) -> Path: ...


def operate(
    command: str,
    job_path: Path,
    segment_id: int | str | None = None,
    *,
    context: int | None = None,
    start: Decimal | float | None = None,
    end: Decimal | float | None = None,
    text: str | None = None,
    edits: list[dict[str, Any]] | None = None,
    results_dir: Path | None = None,
) -> Path | dict[str, Any]:
    if command not in {"show", "edit", "reset"}:
        raise SubtitleJobError("unsupported transcript command")
    time_range = _show_time_range(command, segment_id, context, start, end)
    if edits is not None:
        if command != "edit" or segment_id is not None or text is not None:
            raise SubtitleJobError("batch edits cannot be combined with id or text")
        edits = _validate_edits(edits)
    elif (
        time_range is None
        and segment_id != "all"
        and (type(segment_id) is not int or segment_id < 0)
    ):
        raise SubtitleJobError("id must be a non-negative integer or all")
    if context is not None and (type(context) is not int or context < 0):
        raise SubtitleJobError("context must be a non-negative integer")
    if context is not None and (command != "show" or segment_id == "all"):
        raise SubtitleJobError("context requires show with an integer id")
    if (
        command == "edit"
        and edits is None
        and (segment_id == "all" or not isinstance(text, str) or not text.strip())
    ):
        raise SubtitleJobError("edit requires an integer id and non-blank text")
    if not job_path.is_absolute():
        raise SubtitleJobError("subtitle job path must be absolute")
    job_path = job_path.resolve()
    job = load_job(job_path)
    if command == "reset" and segment_id == "all":
        baseline_bytes, baseline = _load_bound_baseline(job_path, job, results_dir)
        normalized_path = Path(job["artifacts"]["normalized_transcript"])
        try:
            current = read_json_object(normalized_path, decimal_numbers=True)
            unchanged = not compare_normalized_correction(baseline, current)
            validate_segment_timeline(current)
        except SubtitleJobError:
            unchanged = False
        if unchanged:
            return normalized_path
        return publish_transcript(
            job_path, job, normalized_bytes=baseline_bytes, results_dir=results_dir
        )
    transcripts = validate_job(job_path, job, results_dir=results_dir, allow_stale_derived=True)
    if transcripts is None:
        raise SubtitleJobError("subtitle job has no bound transcription")
    baseline = transcripts.baseline
    normalized = transcripts.normalized
    segments = normalized["segments"]
    ids = [edit["id"] for edit in edits] if edits is not None else [segment_id]
    if any(isinstance(item, int) and item >= len(segments) for item in ids):
        raise SubtitleJobError("segment id does not exist")
    if command == "show":
        if time_range is not None:
            first, last = time_range
            segments = [
                segment
                for segment in segments
                if segment["start"] < last and segment["end"] > first
            ]
        elif isinstance(segment_id, int):
            count = context or 0
            segments = segments[max(0, segment_id - count) : segment_id + count + 1]
        return {"target_id": None if segment_id == "all" else segment_id, "segments": segments}
    if edits is None:
        assert isinstance(segment_id, int)
        edits = [
            {
                "id": segment_id,
                "text": text if command == "edit" else baseline["segments"][segment_id]["text"],
            }
        ]
    changed = False
    for edit in edits:
        if segments[edit["id"]]["text"] != edit["text"]:
            changed = True
            segments[edit["id"]]["text"] = edit["text"]
    if not changed:
        return Path(job["artifacts"]["normalized_transcript"])
    return publish_transcript(
        job_path,
        job,
        normalized_bytes=(transcript_json(normalized) + "\n").encode("utf-8"),
        results_dir=results_dir,
    )


@filesystem_cli
def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="查看、编辑或恢复本地转写分段。")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("show", "edit", "reset"):
        child = commands.add_parser(command)
        child.add_argument("subtitle_job_path", help="subtitle_job.json 的绝对路径。")
        child.add_argument("--id", required=command == "reset", type=_segment_id)
        add_data_dir_argument(child)
        if command == "show":
            child.add_argument("--context", type=_context, default=None)
            child.add_argument("--start", type=_seconds, help="查询起点，单位为秒。")
            child.add_argument("--end", type=_seconds, help="查询终点，单位为秒。")
        if command == "edit":
            child.add_argument("--text")
            child.add_argument("--edits-file", help="UTF-8 JSON 数组，每项仅含 id 和 text。")
    try:
        arguments = parser.parse_args(argv)
        if arguments.command == "show" and arguments.id == "all" and arguments.context is not None:
            raise SubtitleJobError("--id all forbids --context")
        if arguments.command == "show":
            time_range = _show_time_range(
                "show", arguments.id, arguments.context, arguments.start, arguments.end
            )
            if arguments.id is None and time_range is None:
                raise SubtitleJobError("show requires --id or both --start and --end")
        edits = None
        if arguments.command == "edit":
            if arguments.edits_file:
                if arguments.id is not None or arguments.text is not None:
                    raise SubtitleJobError("--edits-file cannot be combined with --id or --text")
                try:
                    edits = _validate_edits(
                        json.loads(Path(arguments.edits_file).read_text(encoding="utf-8"))
                    )
                except (OSError, UnicodeError, json.JSONDecodeError) as error:
                    raise SubtitleJobError(f"cannot read edits file: {error}") from error
            elif type(arguments.id) is not int or not arguments.text or not arguments.text.strip():
                raise SubtitleJobError("edit requires an integer id and non-blank text")
    except SubtitleJobError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    paths = RuntimePaths.resolve(arguments.data_dir)
    session = LoggingSession(create_workflow_log_path("transcript", paths)).start()
    try:
        try:
            job_path = Path(arguments.subtitle_job_path)
            output = operate(
                arguments.command,
                job_path,
                arguments.id,
                context=getattr(arguments, "context", None),
                start=getattr(arguments, "start", None),
                end=getattr(arguments, "end", None),
                text=getattr(arguments, "text", None),
                edits=edits,
                results_dir=paths.results_dir,
            )
            if isinstance(output, dict):
                detail(get_logger(__name__), "show: %s segments", len(output["segments"]))
                print(transcript_json(output))
            else:
                detail(
                    get_logger(__name__),
                    "%s: %s segments",
                    arguments.command,
                    len(edits)
                    if edits is not None
                    else 1
                    if arguments.id != "all"
                    else len(read_json_object(output)["segments"]),
                )
                result(get_logger(__name__), "normalized_transcript: %s", output)
            return 0
        except (OSError, SubtitleJobError, TypeError, ValueError) as error:
            session.report_failure(error)
            return 1
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
