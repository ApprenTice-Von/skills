from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import groupby
from logging import Logger
from typing import Any, Final

from scripts.asr.errors import NoSpeechDetectedError

PUNCTUATION: Final = frozenset("，,；;。.!！？?")
MAX_IN_BOUNDS_ZERO_DURATION_RUN: Final = 4
ALIGNMENT_POLICY: Final = {
    "timestamp_resolution_ms": 0,
    "zero_duration": "merge_in_bounds_drop_runs_and_oob",
    "max_in_bounds_zero_duration_run": MAX_IN_BOUNDS_ZERO_DURATION_RUN,
    "bounds_reconciliation": "clamp_and_drop_oob",
    "ordering": "reconcile_monotonic",
}


class AlignmentContractError(RuntimeError):
    """Provider text and timestamp items violate the alignment contract."""

    def user_message(self) -> str:
        return f"转写与时间戳未通过校验，本次未发布结果。{self}"


class AlignmentEndOutOfBoundsError(AlignmentContractError):
    """An otherwise valid alignment item extends past the audio end."""


@dataclass(frozen=True)
class AlignmentItem:
    text: str
    start: float
    end: float
    probability: float | None = None


@dataclass(frozen=True)
class AlignedTranscript:
    text: str
    items: tuple[AlignmentItem, ...]


@dataclass(frozen=True)
class CleanupReport:
    merged_zero_duration_items: int = 0
    dropped_zero_duration_items: int = 0
    clamped_items: int = 0
    dropped_out_of_bounds_items: int = 0
    first_start: float | None = None
    last_end: float | None = None

    @property
    def counts(self) -> tuple[int, int, int, int]:
        return (
            self.merged_zero_duration_items,
            self.dropped_zero_duration_items,
            self.clamped_items,
            self.dropped_out_of_bounds_items,
        )

    @property
    def has_changes(self) -> bool:
        return any(self.counts)

    def validate(self) -> None:
        if any(type(count) is not int or count < 0 for count in self.counts):
            raise AlignmentContractError("Invalid alignment cleanup report counts.")
        if not self.has_changes:
            if self.first_start is not None or self.last_end is not None:
                raise AlignmentContractError("Invalid alignment cleanup report bounds.")
        elif (
            self.first_start is None
            or self.last_end is None
            or not _is_finite_number(self.first_start)
            or not _is_finite_number(self.last_end)
            or self.last_end < self.first_start
        ):
            raise AlignmentContractError("Invalid alignment cleanup report bounds.")


def log_cleanup_report(
    logger: Logger, provider: str, chunk: str, report: CleanupReport
) -> None:
    if report.has_changes:
        logger.warning(
            "ASR timestamp cleanup: provider=%s chunk=%s action=reconcile "
            "merged_zero_duration=%d dropped_zero_duration=%d clamped=%d "
            "dropped_out_of_bounds=%d first_start=%.3f last_end=%.3f",
            provider,
            chunk,
            *report.counts,
            report.first_start,
            report.last_end,
        )


# Transitional aliases for pipeline callers. There is only one item definition.
TranscriptWord = AlignmentItem


def _is_skippable_source_character(char: str) -> bool:
    return char.isspace() or unicodedata.category(char).startswith("P")


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _contract_error(
    *,
    chunk_index: int | str,
    language: str,
    item_index: int,
    expected: Any,
    actual: Any,
    reason: str,
    error_type: type[AlignmentContractError] = AlignmentContractError,
) -> AlignmentContractError:
    return error_type(
        "ASR alignment contract mismatch: "
        f"chunk={chunk_index}, language={language}, item_index={item_index}, "
        f"expected={expected!r}, actual={actual!r}, reason={reason}"
    )


def _walk_source_text(
    alignment: AlignedTranscript,
    *,
    chunk_index: int | str,
    language: str,
    on_boundary: Callable[[int, int], None] | None = None,
) -> tuple[int | None, ...]:
    if not isinstance(alignment.text, str):
        raise AlignmentContractError("Provider alignment source text must be a string.")
    for item_index, item in enumerate(alignment.items):
        if not isinstance(item.text, str) or not item.text:
            raise _contract_error(
                chunk_index=chunk_index,
                language=language,
                item_index=item_index,
                expected="non-empty alignment text",
                actual=item.text,
                reason="empty alignment item",
            )

    owners: list[int | None] = [None] * len(alignment.text)
    item_index = 0
    item_char_index = 0
    pending_boundary: tuple[int, int] | None = None
    for source_index, actual_char in enumerate(alignment.text):
        expected_char = (
            alignment.items[item_index].text[item_char_index]
            if item_index < len(alignment.items)
            else None
        )
        if actual_char == expected_char:
            if pending_boundary is not None and item_char_index == 0:
                if on_boundary is not None:
                    on_boundary(*pending_boundary)
                pending_boundary = None
            owners[source_index] = item_index
            item_char_index += 1
            if item_char_index == len(alignment.items[item_index].text):
                item_index += 1
                item_char_index = 0
                if actual_char in PUNCTUATION:
                    pending_boundary = (source_index + 1, item_index)
            continue

        if _is_skippable_source_character(actual_char):
            if actual_char in PUNCTUATION and item_char_index == 0:
                pending_boundary = (source_index + 1, item_index)
            continue
        if item_index >= len(alignment.items):
            raise _contract_error(
                chunk_index=chunk_index,
                language=language,
                item_index=item_index,
                expected=actual_char,
                actual="<end-of-alignment>",
                reason="source text has unmatched content",
            )
        raise _contract_error(
            chunk_index=chunk_index,
            language=language,
            item_index=item_index,
            expected=expected_char,
            actual=actual_char,
            reason="alignment text differs from source order",
        )

    if item_index < len(alignment.items):
        raise _contract_error(
            chunk_index=chunk_index,
            language=language,
            item_index=item_index,
            expected=alignment.items[item_index].text[item_char_index],
            actual="<end-of-text>",
            reason="alignment text continues after source text",
        )
    return tuple(owners)


def source_character_owners(
    alignment: AlignedTranscript,
    *,
    chunk_index: int | str = "alignment",
    language: str = "unknown",
) -> tuple[int | None, ...]:
    """Map source characters to timestamp items without guessing punctuation owners."""
    return _walk_source_text(
        alignment,
        chunk_index=chunk_index,
        language=language,
    )


def sentence_boundaries(
    alignment: AlignedTranscript,
    *,
    chunk_index: int | str = "merged",
    language: str = "unknown",
) -> tuple[tuple[int, int], ...]:
    boundaries: list[tuple[int, int]] = []
    _walk_source_text(
        alignment,
        chunk_index=chunk_index,
        language=language,
        on_boundary=lambda source_index, item_index: boundaries.append(
            (source_index, item_index)
        ),
    )
    return tuple(boundaries)


def validate_alignment(
    alignment: AlignedTranscript,
    duration: float,
    *,
    chunk_index: int | str = "alignment",
    language: str = "unknown",
) -> None:
    if not _is_finite_number(duration) or duration < 0:
        raise AlignmentContractError(
            "Alignment duration must be finite and non-negative."
        )
    _walk_source_text(
        alignment,
        chunk_index=chunk_index,
        language=language,
    )
    previous_end = 0.0
    for index, item in enumerate(alignment.items):
        valid = (
            _is_finite_number(item.start)
            and _is_finite_number(item.end)
            and item.start >= 0.0
            and item.start >= previous_end
            and item.end > item.start
            and (
                item.probability is None
                or (
                    _is_finite_number(item.probability)
                    and 0.0 <= item.probability <= 1.0
                )
            )
        )
        if not valid or item.end > duration:
            raise _contract_error(
                chunk_index=chunk_index,
                language=language,
                item_index=index,
                expected=f"finite ordered time satisfying 0 <= start < end <= {duration}",
                actual=item,
                reason="invalid timestamp item",
                error_type=AlignmentEndOutOfBoundsError
                if valid
                else AlignmentContractError,
            )
        previous_end = item.end


def _validate_provider_candidate(
    alignment: AlignedTranscript,
    *,
    chunk_index: int | str,
    language: str,
) -> None:
    for index, item in enumerate(alignment.items):
        probability = item.probability
        valid_probability = probability is None or (
            _is_finite_number(probability) and 0.0 <= probability <= 1.0
        )
        if not (
            _is_finite_number(item.start)
            and _is_finite_number(item.end)
            and item.end >= item.start
            and valid_probability
        ):
            raise _contract_error(
                chunk_index=chunk_index,
                language=language,
                item_index=index,
                expected="finite provider time satisfying start <= end and valid probability",
                actual=item,
                reason="invalid provider timestamp item",
            )


def accept_transcription(
    candidate: AlignedTranscript,
    duration: float,
    provider: str,
    logger: Logger | None = None,
) -> AlignedTranscript:
    result, report = accept_provider_transcript(
        candidate, duration=duration, chunk_index="whole_audio"
    )
    if logger is not None:
        log_cleanup_report(logger, provider, "whole_audio", report)
    if not result.text.strip() or not result.items:
        raise NoSpeechDetectedError(
            "No recognizable speech remained after transcription."
        )
    return result


def accept_provider_transcript(
    candidate: AlignedTranscript,
    *,
    duration: float,
    chunk_index: int | str,
    language: str = "unknown",
) -> tuple[AlignedTranscript, CleanupReport]:
    """校验 candidate，修复时间轴和字符归属。"""
    if not _is_finite_number(duration) or duration < 0:
        raise AlignmentContractError(
            "Alignment duration must be finite and non-negative."
        )
    _validate_provider_candidate(
        candidate,
        chunk_index=chunk_index,
        language=language,
    )
    owners = source_character_owners(
        candidate,
        chunk_index=chunk_index,
        language=language,
    )
    positive: dict[int, AlignmentItem] = {}
    zero_times: dict[int, float] = {}
    surviving: list[int] = []
    out_of_bounds: set[int] = set()
    clamped: set[int] = set()
    previous_end = 0.0
    for index, item in enumerate(candidate.items):
        if (
            item.end < 0.0
            or (item.start < 0.0 and item.end == 0.0)
            or item.start >= duration
            or previous_end >= duration
        ):
            out_of_bounds.add(index)
            continue
        start = max(0.0, previous_end, item.start)
        end = min(duration, item.end)
        if start != item.start or end != item.end:
            clamped.add(index)
        surviving.append(index)
        if start < end:
            positive[index] = replace(item, start=start, end=end)
            previous_end = end
        else:
            zero_times[index] = start

    groups, dropped_zero = _group_reconciled_items(
        candidate.text, owners, surviving, positive, zero_times
    )
    cleaned = _clean_alignment(
        candidate.text,
        owners,
        groups,
        out_of_bounds | dropped_zero,
        positive,
        candidate.items,
    )
    if not cleaned.items and all(
        _is_skippable_source_character(char) for char in cleaned.text
    ):
        cleaned = AlignedTranscript("", ())
    validate_alignment(
        cleaned,
        duration,
        chunk_index=chunk_index,
        language=language,
    )
    merged_zero = zero_times.keys() - dropped_zero
    modified = clamped | out_of_bounds | dropped_zero | merged_zero
    return cleaned, CleanupReport(
        merged_zero_duration_items=len(merged_zero),
        dropped_zero_duration_items=len(dropped_zero),
        clamped_items=len(clamped),
        dropped_out_of_bounds_items=len(out_of_bounds),
        first_start=min(
            (candidate.items[index].start for index in modified), default=None
        ),
        last_end=max((candidate.items[index].end for index in modified), default=None),
    )


def _group_reconciled_items(
    text: str,
    owners: tuple[int | None, ...],
    surviving: list[int],
    positive: dict[int, AlignmentItem],
    zero_times: dict[int, float],
) -> tuple[dict[int, list[int]], set[int]]:
    groups = {index: [index] for index in positive}
    dropped: set[int] = set()
    if not zero_times:
        return groups, dropped

    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for position, owner in enumerate(owners):
        if owner is not None:
            first.setdefault(owner, position)
            last[owner] = position

    runs = [
        (is_positive, list(run))
        for is_positive, run in groupby(surviving, key=positive.__contains__)
    ]
    previous: int | None = None
    for index, (is_positive, run) in enumerate(runs):
        if is_positive:
            previous = run[-1]
            continue
        following = runs[index + 1][1][0] if index + 1 < len(runs) else None
        if len(run) > MAX_IN_BOUNDS_ZERO_DURATION_RUN or (
            previous is None and following is None
        ):
            dropped.update(run)
            continue
        if previous is None:
            assert following is not None
            target = following
        elif following is None:
            target = previous
        else:
            punct_before = any(
                char in PUNCTUATION for char in text[last[previous] + 1 : first[run[0]]]
            )
            punct_after = any(
                char in PUNCTUATION
                for char in text[last[run[-1]] + 1 : first[following]]
            )
            if punct_before != punct_after:
                target = following if punct_before else previous
            else:
                before = abs(zero_times[run[0]] - positive[previous].end)
                after = abs(positive[following].start - zero_times[run[-1]])
                target = previous if before <= after else following
        if target == previous:
            groups[target].extend(run)
        else:
            groups[target][:0] = run
    return groups, dropped


def _clean_alignment(
    source: str,
    owners: tuple[int | None, ...],
    groups: dict[int, list[int]],
    dropped: set[int],
    positive: dict[int, AlignmentItem],
    original: tuple[AlignmentItem, ...],
) -> AlignedTranscript:
    characters: list[str] = []
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for char, owner in zip(source, owners, strict=True):
        if owner in dropped:
            continue
        if owner is not None:
            first.setdefault(owner, len(characters))
            last[owner] = len(characters)
        characters.append(char)

    cleaned_text = "".join(characters)
    items: list[AlignmentItem] = []
    for index, members in groups.items():
        item = positive[index]
        if len(members) > 1:
            probabilities = [
                probability
                for member in members
                if (probability := original[member].probability) is not None
            ]
            item = replace(
                item,
                text=cleaned_text[first[members[0]] : last[members[-1]] + 1],
                probability=min(probabilities, default=None),
            )
        items.append(item)
    return AlignedTranscript(cleaned_text, tuple(items))
