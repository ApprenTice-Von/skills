"""从本地转写快照切分、取整并渲染 JSON 或 SRT 字幕。"""

from __future__ import annotations

import json
import logging
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise
from pathlib import Path
from typing import Any

from .process_logging import emit, get_logger
from .transcript_validation import SubtitleJobError, compare_normalized_correction, decimal_number

DEFAULT_SUBTITLE_OPTIONS = {
    "target_chars": 24,
    "target_seconds": Decimal(6),
    "min_gap": Decimal("0.2"),
}
MAX_ALIGNMENT_CELLS = 250_000


@dataclass(frozen=True)
class CutPoint:
    text_offset: int
    end: Decimal
    next_start: Decimal


type SubtitleBlock = tuple[Decimal, Decimal, str]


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


def _non_separator_positions(text: str) -> tuple[list[int], str]:
    positions = [index for index, character in enumerate(text) if not _separator(character)]
    return positions, "".join(text[index] for index in positions)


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
    positions, chars = _non_separator_positions(text)
    keys = ["".join(c for c in item["text"] if not _separator(c)) for item in items]
    # 无实字的 item 没有唯一文字锚点，不能据此确定切点。
    if not keys or any(not key for key in keys):
        return None
    if "".join(keys) != chars:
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


def _lcs_tables(source: str, target: str) -> tuple[list[list[int]], list[list[int]]]:
    m, n = len(source), len(target)
    prefix = [[0] * (n + 1) for _ in range(m + 1)]
    for i, left in enumerate(source, start=1):
        prev_row = prefix[i - 1]
        row = prefix[i]
        for j, right in enumerate(target, start=1):
            if left == right:
                row[j] = prev_row[j - 1] + 1
            else:
                row[j] = max(prev_row[j], row[j - 1])

    suffix = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        left = source[i]
        next_row = suffix[i + 1]
        row = suffix[i]
        for j in range(n - 1, -1, -1):
            if left == target[j]:
                row[j] = next_row[j + 1] + 1
            else:
                row[j] = max(next_row[j], row[j + 1])
    return prefix, suffix


def _mapped_cut_points(
    original: str,
    text: str,
    items: list[dict[str, Any]],
    offsets: list[int],
) -> list[CutPoint] | None:
    if len(items) <= 1:
        return []
    # 第一优先分支：保留原等长替换快速路径（含纯改字场景），避免退化。
    if _correction_keeps_offsets(original, text):
        return [
            CutPoint(offsets[index + 1], Decimal(current["end"]), Decimal(following["start"]))
            for index, (current, following) in enumerate(pairwise(items))
        ]

    _, orig_chars = _non_separator_positions(original)
    after_positions, after_chars = _non_separator_positions(text)
    if not after_chars:
        return None

    orig_cut_indices: list[int] = []
    consumed = 0
    for item in items[:-1]:
        consumed += sum(not _separator(ch) for ch in item["text"])
        orig_cut_indices.append(consumed)

    if orig_chars == after_chars:
        return [
            CutPoint(
                after_positions[cut_index],
                Decimal(items[boundary]["end"]),
                Decimal(items[boundary + 1]["start"]),
            )
            for boundary, cut_index in enumerate(orig_cut_indices)
        ]

    m, n = len(orig_chars), len(after_chars)
    if m * n > MAX_ALIGNMENT_CELLS:
        return None
    prefix, suffix = _lcs_tables(orig_chars, after_chars)
    lcs_len = prefix[m][n]
    if lcs_len == 0:
        return None

    cut_points: list[CutPoint] = []
    for boundary, cut_index in enumerate(orig_cut_indices):
        candidates = [
            j for j in range(n + 1) if prefix[cut_index][j] + suffix[cut_index][j] == lcs_len
        ]
        if len(candidates) != 1:
            continue
        mapped_j = candidates[0]
        if not (0 < mapped_j < n):
            continue
        left_matched = (
            orig_chars[cut_index - 1] == after_chars[mapped_j - 1]
            and prefix[cut_index - 1][mapped_j - 1] + 1 == prefix[cut_index][mapped_j]
        )
        right_matched = (
            orig_chars[cut_index] == after_chars[mapped_j]
            and suffix[cut_index + 1][mapped_j + 1] + 1 == suffix[cut_index][mapped_j]
        )
        if left_matched and right_matched:
            cut_points.append(
                CutPoint(
                    after_positions[mapped_j],
                    Decimal(items[boundary]["end"]),
                    Decimal(items[boundary + 1]["start"]),
                )
            )
    return cut_points if cut_points else None


def _needs_subdivision(segment: dict[str, Any], text: str, options: dict[str, Any]) -> bool:
    return (
        sum(not character.isspace() for character in text) >= options["target_chars"]
        or Decimal(segment["end"]) - Decimal(segment["start"]) >= options["target_seconds"]
    )


def _split_segment(
    segment: dict[str, Any],
    text: str,
    cut_points: Sequence[CutPoint],
    options: dict[str, Any],
) -> list[SubtitleBlock]:
    blocks: list[SubtitleBlock] = []
    start = Decimal(segment["start"])
    text_start = 0
    cursor = 0
    chars = 0
    for cut in cut_points:
        if cut.text_offset <= text_start or cut.text_offset >= len(text):
            continue
        chars += sum(not character.isspace() for character in text[cursor : cut.text_offset])
        cursor = cut.text_offset
        reached = chars >= options["target_chars"] or cut.end - start >= options["target_seconds"]
        if reached and cut.next_start - cut.end >= options["min_gap"]:
            blocks.append((start, cut.end, text[text_start : cut.text_offset]))
            start = cut.next_start
            text_start = cut.text_offset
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
    validated: bool = False,
) -> list[tuple[int, int, str]]:
    options = validate_subtitle_options(DEFAULT_SUBTITLE_OPTIONS if options is None else options)
    baseline = baseline if baseline is not None else normalized
    if not validated:
        compare_normalized_correction(baseline, normalized)
        validate_segment_timeline(normalized)
    groups, invalid = _item_groups(baseline)
    result: list[tuple[int, int, str]] = []
    fallback: list[int] = []
    for before, after, items in zip(
        baseline["segments"], normalized["segments"], groups, strict=True
    ):
        original = " ".join(before["text"].split())
        text = " ".join(after["text"].split())
        offsets = None if before["id"] in invalid else _item_offsets(original, items)
        cut_points = None if offsets is None else _mapped_cut_points(original, text, items, offsets)
        if cut_points is None:
            if _needs_subdivision(before, text, options):
                fallback.append(before["id"])
            blocks = [(Decimal(before["start"]), Decimal(before["end"]), text)]
        else:
            blocks = _split_segment(before, text, cut_points, options)
        result.extend(_round_segment(blocks))
    if warn and fallback:
        emit(
            get_logger(__name__),
            "cannot subdivide segment IDs %s: missing/unmatched items or incompatible correction; "
            "keeping original segment boundaries",
            fallback,
            level=logging.WARNING,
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
    validated: bool = False,
) -> bytes:
    blocks = [
        f"{index}\n{_timestamp(start)} --> {_timestamp(end)}\n{text}"
        for index, (start, end, text) in enumerate(
            rendered_subtitle_segments(
                normalized, baseline, options, warn=warn, validated=validated
            ),
            start=1,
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
    validated: bool = False,
) -> bytes:
    if output_format == "srt":
        return expected_srt_bytes(normalized, baseline, options, warn=warn, validated=validated)
    if output_format != "json":
        raise SubtitleJobError("subtitle format must be srt or json")
    cues = [
        {"id": str(index), "text": text, "startMs": start, "endMs": end}
        for index, (start, end, text) in enumerate(
            rendered_subtitle_segments(
                normalized, baseline, options, warn=warn, validated=validated
            ),
            start=1,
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
    *,
    validated: bool = False,
) -> bool:
    output_format = subtitle_path.suffix.lower().removeprefix(".")
    return (
        output_format in {"srt", "json"}
        and subtitle_path.is_file()
        and subtitle_path.read_bytes()
        == expected_subtitle_bytes(
            normalized, baseline, options, output_format=output_format, validated=validated
        )
    )
