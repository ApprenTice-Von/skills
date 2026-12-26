"""本地转写快照的结构、时间轴与文字校正约束。"""

from __future__ import annotations

from decimal import Decimal
from typing import Any


class SubtitleJobError(ValueError):
    """Raised when an input or persisted subtitle job is invalid."""


def compare_normalized_correction(
    baseline: dict[str, Any],
    normalized: dict[str, Any],
) -> list[int]:
    for name, payload in (("before_correction", baseline), ("normalized_transcript", normalized)):
        fields = {
            "source",
            "provider",
            "language",
            "duration",
            "segments",
            "items",
        }
        if set(payload) != fields:
            raise SubtitleJobError(f"{name} has invalid fields")
        _validate_items(payload)
        if payload.get("source") != "audio_transcribe":
            raise SubtitleJobError(f"{name} source is invalid")
        segments = payload.get("segments")
        if not isinstance(segments, list) or not segments:
            raise SubtitleJobError(f"{name} segments must be a non-empty array")
        if not isinstance(payload.get("provider"), str) or not payload["provider"]:
            raise SubtitleJobError(f"{name} provider must be a non-empty string")
        if not isinstance(payload.get("language"), str) or not payload["language"]:
            raise SubtitleJobError(f"{name} language must be a non-empty string")
        for index, segment in enumerate(segments):
            if (
                not isinstance(segment, dict)
                or set(segment) != {"id", "start", "end", "text"}
                or type(segment.get("id")) is not int
                or segment.get("id") != index
                or not isinstance(segment.get("text"), str)
                or not segment["text"].strip()
            ):
                raise SubtitleJobError(f"{name} contains an invalid segment")

    if len(baseline["segments"]) != len(normalized["segments"]):
        raise SubtitleJobError("normalized transcript changed the segment count")
    if {key: value for key, value in baseline.items() if key != "segments"} != {
        key: value for key, value in normalized.items() if key != "segments"
    }:
        raise SubtitleJobError("normalized transcript changed metadata")
    for before, after in zip(baseline["segments"], normalized["segments"], strict=True):
        if {key: value for key, value in before.items() if key != "text"} != {
            key: value for key, value in after.items() if key != "text"
        }:
            raise SubtitleJobError("normalized transcript changed segment identity or timestamps")
    return [
        before["id"]
        for before, after in zip(baseline["segments"], normalized["segments"], strict=True)
        if before["text"] != after["text"]
    ]


def decimal_number(value: object, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise SubtitleJobError(f"{field} must be a JSON number")
    number = Decimal(value)
    if not number.is_finite() or number < 0:
        raise SubtitleJobError(f"{field} must be finite and non-negative")
    return number


def _validate_items(payload: dict[str, Any]) -> None:
    duration = decimal_number(payload.get("duration"), "duration")
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        raise SubtitleJobError("items must be a non-empty array")
    previous_end = Decimal(0)
    for index, item in enumerate(items):
        field = f"items[{index}]"
        if (
            not isinstance(item, dict)
            or set(item) != {"text", "start", "end", "probability"}
            or not isinstance(item["text"], str)
            or not item["text"]
        ):
            raise SubtitleJobError(f"{field} has invalid fields or text")
        start = decimal_number(item["start"], f"{field}.start")
        end = decimal_number(item["end"], f"{field}.end")
        if start < previous_end or end <= start or end > duration:
            raise SubtitleJobError(f"{field} has invalid or overlapping timestamps")
        if item["probability"] is not None:
            probability = decimal_number(item["probability"], f"{field}.probability")
            if probability > 1:
                raise SubtitleJobError(f"{field}.probability must be between zero and one")
        previous_end = end
