"""从本地转写快照切分、取整并渲染 JSON 或 SRT 字幕。"""

from __future__ import annotations

import json
import unicodedata
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise
from pathlib import Path
from typing import Any

from .process_logging import get_logger, warning
from .transcript_validation import SubtitleJobError, compare_normalized_correction, decimal_number

DEFAULT_SUBTITLE_OPTIONS = {
    "target_chars": 24,
    "target_seconds": Decimal(6),
    "min_gap": Decimal("0.2"),
}


def validate_subtitle_options(options: Any) -> dict[str, Any]:
    if not isinstance(options, dict) or set(options) != set(DEFAULT_SUBTITLE_OPTIONS):
        raise SubtitleJobError("subtitle_options has invalid fields")
    if type(options["target_chars"]) is not int or options["target_chars"] <= 0:
        raise SubtitleJobError("target_chars must be a positive integer")
    options = dict(options)
    for field in ("target_seconds", "min_gap"):
        if isinstance(options[field], float):
            options[field] = Decimal(str(options[field]))
        if decimal_number(options[field], field) <= 0:
            raise SubtitleJobError(f"{field} must be finite and positive")
    return options


def _milliseconds(seconds: Decimal) -> int:
    return int((seconds * 1000).to_integral_value(rounding=ROUND_HALF_UP))


def validate_segment_timeline(normalized: dict[str, Any]) -> None:
    duration = decimal_number(normalized.get("duration"), "normalized_transcript.duration")
    segments = normalized["segments"]
    previous_end = 0
    for segment in segments:
        segment_id = segment["id"]
        start = decimal_number(segment["start"], f"segments[{segment_id}].start")
        end = decimal_number(segment["end"], f"segments[{segment_id}].end")
        if end > duration:
            raise SubtitleJobError(f"segments[{segment_id}].end exceeds duration")
        start_ms = _milliseconds(start)
        end_ms = _milliseconds(end)
        if end_ms <= start_ms:
            raise SubtitleJobError(f"segments[{segment_id}] is empty after millisecond rounding")
        if start_ms < previous_end:
            raise SubtitleJobError(f"segments[{segment_id}] overlaps the previous segment")
        if not segment["text"].strip():
            raise SubtitleJobError(f"segments[{segment_id}].text is empty")
        previous_end = end_ms


def _separator(character: str) -> bool:
    return character.isspace() or unicodedata.category(character).startswith("P")


def _item_groups(baseline: dict[str, Any]) -> tuple[list[list[dict[str, Any]]], set[int]]:
    """仅按完整时间包含关系归属；跨段、歧义或缺少 items 的段不猜测。"""
    segments = baseline["segments"]
    groups: list[list[dict[str, Any]]] = [[] for _ in segments]
    invalid: set[int] = set()
    first = 0
    for item in baseline["items"]:
        while first < len(segments) and segments[first]["end"] <= item["start"]:
            first += 1
        overlaps = []
        index = first
        while index < len(segments) and segments[index]["start"] < item["end"]:
            overlaps.append(index)
            index += 1
        if len(overlaps) == 1:
            index = overlaps[0]
            segment = segments[index]
            if segment["start"] <= item["start"] and item["end"] <= segment["end"]:
                groups[index].append(item)
                continue
        invalid.update(overlaps)
    return groups, invalid


def _item_offsets(text: str, items: list[dict[str, Any]]) -> list[int] | None:
    positions = [index for index, character in enumerate(text) if not _separator(character)]
    keys = ["".join(c for c in item["text"] if not _separator(c)) for item in items]
    # 无实字的 item 没有唯一文字锚点，不能据此确定切点。
    if not keys or any(not key for key in keys):
        return None
    if "".join(keys) != "".join(text[index] for index in positions):
        return None
    offsets = [0]
    consumed = 0
    for key in keys[:-1]:
        consumed += len(key)
        # 两个 item 之间的标点和空白归前条。
        offsets.append(positions[consumed])
    offsets.append(len(text))
    return offsets


def _correction_keeps_offsets(before: str, after: str) -> bool:
    return len(before) == len(after) and all(
        left == right or (not _separator(left) and not _separator(right))
        for left, right in zip(before, after, strict=True)
    )


type SubtitleBlock = tuple[Decimal, Decimal, str]


def _split_segment(
    segment: dict[str, Any],
    text: str,
    items: list[dict[str, Any]],
    offsets: list[int],
    options: dict[str, Any],
) -> list[SubtitleBlock]:
    blocks: list[SubtitleBlock] = []
    start = Decimal(segment["start"])
    text_start = 0
    chars = 0
    for index, (current, following) in enumerate(pairwise(items)):
        text_end = offsets[index + 1]
        chars += sum(not character.isspace() for character in text[offsets[index] : text_end])
        reached = (
            chars >= options["target_chars"] or current["end"] - start >= options["target_seconds"]
        )
        if reached and following["start"] - current["end"] >= options["min_gap"]:
            blocks.append((start, Decimal(current["end"]), text[text_start:text_end]))
            start = Decimal(following["start"])
            text_start = text_end
            chars = 0
    blocks.append((start, Decimal(segment["end"]), text[text_start:]))
    return blocks


def _round_segment(blocks: list[SubtitleBlock]) -> list[tuple[int, int, str]]:
    """只在当前原段内撤销零时长切点；首块向后并，其余向前并。"""
    rounded: list[tuple[int, int, str]] = []
    index = 0
    while index < len(blocks):
        start, end, text = blocks[index]
        start_ms, end_ms = _milliseconds(start), _milliseconds(end)
        index += 1
        if end_ms <= start_ms:
            if rounded:
                previous_start, _, previous_text = rounded[-1]
                rounded[-1] = (previous_start, end_ms, previous_text + text)
                continue
            if index == len(blocks):
                raise SubtitleJobError("segment is empty after millisecond rounding")
            _, next_end, next_text = blocks[index]
            blocks[index] = (start, next_end, text + next_text)
            continue
        rounded.append((start_ms, end_ms, text))
    return [(start, end, text.strip()) for start, end, text in rounded]


def rendered_subtitle_segments(
    normalized: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
    *,
    warn: bool = False,
) -> list[tuple[int, int, str]]:
    options = validate_subtitle_options(DEFAULT_SUBTITLE_OPTIONS if options is None else options)
    baseline = baseline if baseline is not None else normalized
    compare_normalized_correction(baseline, normalized)
    validate_segment_timeline(normalized)
    groups, invalid = _item_groups(baseline)
    result: list[tuple[int, int, str]] = []
    fallback = set(invalid)
    for before, after, items in zip(
        baseline["segments"], normalized["segments"], groups, strict=True
    ):
        original = " ".join(before["text"].split())
        text = " ".join(after["text"].split())
        offsets = _item_offsets(original, items)
        if (
            before["id"] in invalid
            or offsets is None
            or not _correction_keeps_offsets(original, text)
        ):
            fallback.add(before["id"])
            blocks = [(Decimal(before["start"]), Decimal(before["end"]), text)]
        else:
            blocks = _split_segment(before, text, items, offsets, options)
        result.extend(_round_segment(blocks))
    if warn and fallback:
        warning(
            get_logger(__name__),
            "cannot subdivide segment IDs %s: missing/unmatched items or incompatible correction; "
            "keeping original segment boundaries",
            sorted(fallback),
        )

    return result


def _timestamp(milliseconds: int) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def expected_srt_bytes(
    normalized: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
    *,
    warn: bool = False,
) -> bytes:
    blocks = [
        f"{index}\n{_timestamp(start)} --> {_timestamp(end)}\n{text}"
        for index, (start, end, text) in enumerate(
            rendered_subtitle_segments(normalized, baseline, options, warn=warn), start=1
        )
    ]
    return ("\n\n".join(blocks) + "\n").encode("utf-8-sig")


def expected_subtitle_bytes(
    normalized: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
    *,
    output_format: str = "srt",
    warn: bool = False,
) -> bytes:
    if output_format == "srt":
        return expected_srt_bytes(normalized, baseline, options, warn=warn)
    if output_format != "json":
        raise SubtitleJobError("subtitle format must be srt or json")
    cues = [
        {"id": str(index), "text": text, "startMs": start, "endMs": end}
        for index, (start, end, text) in enumerate(
            rendered_subtitle_segments(normalized, baseline, options, warn=warn), start=1
        )
    ]
    return (json.dumps({"version": 1, "cues": cues}, ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8"
    )


def subtitle_matches_normalized(
    subtitle_path: Path,
    normalized: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
) -> bool:
    output_format = subtitle_path.suffix.lower().removeprefix(".")
    return (
        output_format in {"srt", "json"}
        and subtitle_path.is_file()
        and subtitle_path.read_bytes()
        == expected_subtitle_bytes(normalized, baseline, options, output_format=output_format)
    )
