from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from scripts.process_logging import get_logger, status, warning
from scripts.subtitle_utils import infer_subtitle_language
from scripts.transcript_output import join_text, write_markdown_from_json
from scripts.utils import path_to_posix, write_json

SRT_TIME_PATTERN = re.compile(
    r"(?P<start>\d{1,2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(?P<end>\d{1,2}:\d{2}:\d{2}[,.]\d{3})(?:\s+.*)?$"
)
MAX_OVERLAP_TOLERANCE = 0.5
logger = get_logger(__name__)


def parse_srt_timestamp(value: str) -> float:
    hours, minutes, rest = value.split(":")
    seconds, milliseconds = rest.replace(".", ",").split(",")
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(seconds)
        + int(milliseconds) / 1000.0
    )


def normalize_text(lines: list[str]) -> str:
    combined = ""
    for line in lines:
        cleaned = re.sub(r"\s+", " ", line).strip()
        if cleaned:
            combined = join_text(combined, cleaned)
    return combined


def parse_srt(path: Path, *, report_zero_duration: bool = True) -> list[dict[str, Any]]:
    blocks = re.split(
        r"\r?\n[ \t]*\r?\n+", path.read_text(encoding="utf-8-sig").strip()
    )
    segments: list[dict[str, Any]] = []

    for cue_number, block in enumerate(blocks, start=1):
        lines = [line.rstrip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue

        time_index = 1 if lines[0].isdigit() and len(lines) >= 3 else 0
        match = SRT_TIME_PATTERN.fullmatch(lines[time_index].strip())
        if not match:
            continue

        start = round(parse_srt_timestamp(match.group("start")), 3)
        end = round(parse_srt_timestamp(match.group("end")), 3)
        if start == end:
            if report_zero_duration:
                warning(
                    logger,
                    "Skipping zero-duration subtitle cue: %s (cue %s, %s --> %s)",
                    path_to_posix(path),
                    lines[0] if time_index == 1 else cue_number,
                    match.group("start"),
                    match.group("end"),
                )
            continue

        text = normalize_text(lines[time_index + 1 :])
        if not text:
            continue

        segments.append(
            {
                "id": len(segments),
                "start": start,
                "end": end,
                "text": text,
            }
        )

    return segments


def probe_srt(
    path: Path, *, report_zero_duration: bool = True
) -> tuple[list[dict[str, Any]] | None, str | None]:
    try:
        segments = parse_srt(
            path,
            report_zero_duration=report_zero_duration,
        )
    except PermissionError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"

    if not segments:
        return None, "Subtitle SRT is empty or invalid."

    normalized: list[dict[str, Any]] = []
    previous_end = 0.0
    for segment in segments:
        start = segment["start"]
        end = segment["end"]
        if end <= start:
            return None, "Subtitle SRT timestamps are invalid or overlapping."
        if start < previous_end:
            if previous_end - start > MAX_OVERLAP_TOLERANCE:
                return None, "Subtitle SRT timestamps are invalid or overlapping."
            start = max(start, previous_end)
            if end <= start:
                if normalized and segment["text"] != normalized[-1]["text"]:
                    normalized[-1]["text"] = join_text(
                        normalized[-1]["text"], segment["text"]
                    )
                continue
        normalized.append(
            {
                "id": len(normalized),
                "start": start,
                "end": end,
                "text": segment["text"],
            }
        )
        previous_end = end

    if not normalized:
        return None, "Subtitle SRT is empty or invalid."
    return normalized, None


def subtitle_to_transcript(
    subtitle_path: Path,
    manifest: dict[str, Any],
    metadata: dict[str, Any],
    output_dir: Path,
    *,
    report_zero_duration: bool = True,
    segments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    status(logger, "[Stage] Build transcript from subtitle")
    suffix = subtitle_path.suffix.lower()
    if suffix != ".srt":
        raise ValueError(f"Unsupported subtitle format: {subtitle_path}")

    if segments is None:
        segments, error = probe_srt(
            subtitle_path,
            report_zero_duration=report_zero_duration,
        )
        if segments is None:
            raise ValueError(error or "Subtitle SRT is empty or invalid.")
    video_id = manifest.get("id") or subtitle_path.stem
    output_stem = f"{video_id}_transcript"
    json_path = output_dir / f"{output_stem}.json"
    md_path = output_dir / "transcript.md"
    subtitle_language = infer_subtitle_language(subtitle_path)

    payload = {
        "bvid": video_id,
        "title": manifest.get("title"),
        "url": manifest.get("url"),
        "uploader": metadata.get("uploader"),
        "duration": metadata.get("duration"),
        "duration_string": metadata.get("duration_string"),
        "source": "subtitle",
        "language": subtitle_language,
        "subtitle_path": path_to_posix(subtitle_path),
        "segments": segments,
    }

    write_json(json_path, payload)
    write_markdown_from_json(json_path, md_path)

    logger.info("Subtitle: %s", path_to_posix(subtitle_path))
    logger.info("JSON: %s", path_to_posix(json_path))
    logger.info("Markdown: %s", path_to_posix(md_path))
    logger.info("Segments: %d", len(segments))
    return {
        "subtitle_path": subtitle_path,
        "json_path": json_path,
        "markdown_path": md_path,
        "segments": segments,
        "payload": payload,
    }
