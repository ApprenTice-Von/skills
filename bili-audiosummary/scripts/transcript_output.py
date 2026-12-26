import math
import re
import unicodedata
from pathlib import Path
from typing import Any

from scripts.utils import read_json, write_text_atomic

STRONG_ENDINGS = frozenset("。！？.!?")
_UNSAFE_TEXT = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


def _safe_line(value: Any, *, limit: int = 1024) -> str:
    text = _UNSAFE_TEXT.sub(" ", str(value))
    return " ".join(text.split())[:limit]


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3000 <= code <= 0x30FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
    )


def _is_non_cjk_word_char(char: str) -> bool:
    category = unicodedata.category(char)
    return (category.startswith("L") or category.startswith("N")) and not _is_cjk(char)


def join_text(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    prev_ch, next_ch = left[-1], right[0]
    if _is_non_cjk_word_char(prev_ch) and _is_non_cjk_word_char(next_ch):
        return f"{left} {right}"
    if prev_ch in ",.;:!?)]}" and _is_non_cjk_word_char(next_ch):
        return f"{left} {right}"
    return f"{left}{right}"


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def validate_segments(segments: Any) -> list[tuple[float, float, str]]:
    if not isinstance(segments, list) or not segments:
        raise ValueError("transcript segments must be a non-empty array")

    validated: list[tuple[float, float, str]] = []
    previous_end = 0.0
    for expected_id, segment in enumerate(segments):
        if not isinstance(segment, dict) or segment.get("id") != expected_id:
            raise ValueError("transcript segment ids must be continuous")
        start = segment.get("start")
        end = segment.get("end")
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, float))
            or isinstance(end, bool)
            or not isinstance(end, (int, float))
            or not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or start < previous_end
            or end <= start
        ):
            raise ValueError("transcript segment timestamps are invalid")
        text = segment.get("text")
        if not isinstance(text, str) or not (cleaned := _safe_line(text)):
            raise ValueError("transcript segment text must be non-empty")
        validated.append((float(start), float(end), cleaned))
        previous_end = float(end)
    return validated


def write_markdown_from_json(
    json_path: Path,
    markdown_path: Path,
) -> None:
    payload = read_json(json_path)
    write_markdown(markdown_path, payload)


def _merged_segments(segments: Any) -> list[tuple[float, float, str]]:
    validated = validate_segments(segments)

    merged: list[tuple[float, float, str]] = []
    current_start = current_end = 0.0
    current_text = ""
    for start, end, text in validated:
        if current_text and start - current_end > 5:
            merged.append((current_start, current_end, current_text))
            current_text = ""
        if not current_text:
            current_start = start
            current_text = text
        else:
            current_text = join_text(current_text, text)
        current_end = end
        if current_text[-1] in STRONG_ENDINGS or len(current_text) > 64:
            merged.append((current_start, current_end, current_text))
            current_text = ""

    if current_text:
        merged.append((current_start, current_end, current_text))
    return merged


def render_markdown(payload: dict[str, Any]) -> str:
    segments = _merged_segments(payload.get("segments"))

    lines = [
        "## metadata",
        "",
        f"title: {_safe_line(payload.get('title') or '')}",
        f"bvid: {_safe_line(payload.get('bvid') or '')}",
        f"url: {_safe_line(payload.get('url') or '')}",
        f"uploader: {_safe_line(payload.get('uploader') or '')}",
        f"duration: {_safe_line(payload.get('duration_string') or payload.get('duration') or '')}",
        f"source: {_safe_line(payload.get('source') or '')}",
        f"language: {_safe_line(payload.get('language') or '')}",
        "",
        "## transcript text",
        "",
    ]

    for start_seconds, end_seconds, text in segments:
        start = format_timestamp(start_seconds)
        end = format_timestamp(end_seconds)
        lines.append(f"[{start} - {end}] {text}")

    return "\n".join(lines).rstrip() + "\n"


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    write_text_atomic(path, render_markdown(payload))
