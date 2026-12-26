from __future__ import annotations

import argparse
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from scripts.subtitle_rendering import validate_segment_timeline
from scripts.transcript_validation import compare_normalized_correction

from .process_logging import emit, get_logger
from .runtime_paths import RuntimePaths, add_data_dir_argument
from .subtitle_job import (
    ArgumentParser,
    JobTranscripts,
    SubtitleJobError,
    encode_json_bytes,
    load_job,
    publish_transcript,
    read_json_object,
    read_verified_json_bytes,
    run_cli,
    transcript_json,
    validate_job,
    validate_job_identity,
)


def _segment_id(value: str) -> int | Literal["all"]:
    if value == "all":
        return "all"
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


def _validate_show_query(
    segment_id: int | Literal["all"] | None,
    context: int | None,
    start: Decimal | float | None,
    end: Decimal | float | None,
) -> tuple[Decimal, Decimal] | None:
    if start is not None or end is not None:
        if segment_id is not None or context is not None:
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

    if segment_id is None:
        raise SubtitleJobError("show requires --id or both --start and --end")
    if segment_id != "all" and (type(segment_id) is not int or segment_id < 0):
        raise SubtitleJobError("id must be a non-negative integer or all")
    if context is not None:
        if type(context) is not int or context < 0:
            raise SubtitleJobError("context must be a non-negative integer")
        if segment_id == "all":
            raise SubtitleJobError("context requires show with an integer id")
    return None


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


def _require_bound_job(
    job_path: Path, results_dir: Path | None
) -> tuple[Path, dict[str, Any], JobTranscripts]:
    if not job_path.is_absolute():
        raise SubtitleJobError("subtitle job path must be absolute")
    resolved = job_path.resolve()
    job = load_job(resolved)
    transcripts = validate_job(resolved, job, results_dir=results_dir, allow_stale_derived=True)
    if transcripts is None:
        raise SubtitleJobError("subtitle job has no bound transcription")
    return resolved, job, transcripts


def show_segments(
    job_path: Path,
    segment_id: int | Literal["all"] | None = None,
    *,
    context: int | None = None,
    start: Decimal | float | None = None,
    end: Decimal | float | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    time_range = _validate_show_query(segment_id, context, start, end)
    _, _, transcripts = _require_bound_job(job_path, results_dir)
    segments = transcripts.normalized["segments"]
    if isinstance(segment_id, int) and segment_id >= len(segments):
        raise SubtitleJobError("segment id does not exist")
    if time_range is not None:
        first, last = time_range
        selected = [
            segment for segment in segments if segment["start"] < last and segment["end"] > first
        ]
    elif isinstance(segment_id, int):
        count = context or 0
        selected = segments[max(0, segment_id - count) : segment_id + count + 1]
    else:
        selected = segments
    get_logger(__name__).info("show: %s segments", len(selected))
    return {"target_id": None if segment_id == "all" else segment_id, "segments": selected}


def edit_segments(
    job_path: Path,
    edits: list[dict[str, Any]],
    *,
    results_dir: Path | None = None,
) -> Path:
    validated_edits = _validate_edits(edits)
    resolved, job, transcripts = _require_bound_job(job_path, results_dir)
    segments = transcripts.normalized["segments"]
    if any(edit["id"] >= len(segments) for edit in validated_edits):
        raise SubtitleJobError("segment id does not exist")
    changed = False
    for edit in validated_edits:
        if segments[edit["id"]]["text"] != edit["text"]:
            changed = True
            segments[edit["id"]]["text"] = edit["text"]
    get_logger(__name__).info("edit: %s segments", len(validated_edits))
    if not changed:
        return Path(job["artifacts"]["normalized_transcript"])
    changed_ids = [
        before["id"]
        for before, after in zip(transcripts.baseline["segments"], segments, strict=True)
        if before["text"] != after["text"]
    ]
    return publish_transcript(
        resolved,
        job,
        normalized_bytes=encode_json_bytes(transcripts.normalized),
        changed_segment_ids=changed_ids,
        results_dir=results_dir,
    )


def reset_segments(
    job_path: Path,
    segment_id: int | Literal["all"],
    *,
    results_dir: Path | None = None,
) -> Path:
    if segment_id != "all" and (type(segment_id) is not int or segment_id < 0):
        raise SubtitleJobError("id must be a non-negative integer or all")
    if not job_path.is_absolute():
        raise SubtitleJobError("subtitle job path must be absolute")
    resolved = job_path.resolve()
    job = load_job(resolved)
    if segment_id == "all":
        artifacts = validate_job_identity(resolved, job, results_dir=results_dir)
        if artifacts is None:
            raise SubtitleJobError("subtitle job has no bound transcription")
        baseline_bytes, baseline = read_verified_json_bytes(
            artifacts.baseline_path, artifacts.baseline_digest
        )
        compare_normalized_correction(baseline, baseline)
        validate_segment_timeline(baseline)
        get_logger(__name__).info("reset: %s segments", len(baseline["segments"]))
        try:
            current = read_json_object(artifacts.normalized_path, decimal_numbers=True)
            unchanged = not compare_normalized_correction(baseline, current)
            validate_segment_timeline(current)
        except SubtitleJobError:
            unchanged = False
        if unchanged:
            return artifacts.normalized_path
        return publish_transcript(
            resolved,
            job,
            normalized_bytes=baseline_bytes,
            changed_segment_ids=[],
            results_dir=results_dir,
        )

    transcripts = validate_job(resolved, job, results_dir=results_dir, allow_stale_derived=True)
    if transcripts is None:
        raise SubtitleJobError("subtitle job has no bound transcription")
    segments = transcripts.normalized["segments"]
    if segment_id >= len(segments):
        raise SubtitleJobError("segment id does not exist")
    get_logger(__name__).info("reset: 1 segments")
    baseline_text = transcripts.baseline["segments"][segment_id]["text"]
    if segments[segment_id]["text"] == baseline_text:
        return Path(job["artifacts"]["normalized_transcript"])
    segments[segment_id]["text"] = baseline_text
    changed_ids = [
        before["id"]
        for before, after in zip(transcripts.baseline["segments"], segments, strict=True)
        if before["text"] != after["text"]
    ]
    return publish_transcript(
        resolved,
        job,
        normalized_bytes=encode_json_bytes(transcripts.normalized),
        changed_segment_ids=changed_ids,
        results_dir=results_dir,
    )


def _validate_cli_args(arguments: argparse.Namespace) -> None:
    if arguments.command == "show":
        _validate_show_query(arguments.id, arguments.context, arguments.start, arguments.end)
    elif arguments.command == "edit":
        if arguments.edits_file:
            if arguments.id is not None or arguments.text is not None:
                raise SubtitleJobError("--edits-file cannot be combined with --id or --text")
            try:
                raw_edits = json.loads(Path(arguments.edits_file).read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as error:
                raise SubtitleJobError(f"cannot read edits file: {error}") from error
            arguments.parsed_edits = _validate_edits(raw_edits)
        else:
            arguments.parsed_edits = _validate_edits([{"id": arguments.id, "text": arguments.text}])


def _handle(arguments: argparse.Namespace, paths: RuntimePaths) -> int:
    job_path = Path(arguments.subtitle_job_path)
    if arguments.command == "show":
        output = show_segments(
            job_path,
            arguments.id,
            context=arguments.context,
            start=arguments.start,
            end=arguments.end,
            results_dir=paths.results_dir,
        )
        print(transcript_json(output))
        return 0
    if arguments.command == "edit":
        output_path = edit_segments(job_path, arguments.parsed_edits, results_dir=paths.results_dir)
    else:
        output_path = reset_segments(job_path, arguments.id, results_dir=paths.results_dir)
    emit(get_logger(__name__), "normalized_transcript: %s", output_path)
    return 0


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
    return run_cli("transcript", parser, argv, _handle, validate_args=_validate_cli_args)


if __name__ == "__main__":
    raise SystemExit(main())
