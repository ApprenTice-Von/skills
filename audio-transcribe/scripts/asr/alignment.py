from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from itertools import groupby
from logging import Logger
from typing import Any, Final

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

    def combine(self, other: CleanupReport, *, offset: float = 0.0) -> CleanupReport:
        starts = [
            value
            for value in (
                self.first_start,
                other.first_start + offset if other.first_start is not None else None,
            )
            if value is not None
        ]
        ends = [
            value
            for value in (
                self.last_end,
                other.last_end + offset if other.last_end is not None else None,
            )
            if value is not None
        ]
        return CleanupReport(
            merged_zero_duration_items=(
                self.merged_zero_duration_items + other.merged_zero_duration_items
            ),
            dropped_zero_duration_items=(
                self.dropped_zero_duration_items + other.dropped_zero_duration_items
            ),
            clamped_items=self.clamped_items + other.clamped_items,
            dropped_out_of_bounds_items=(
                self.dropped_out_of_bounds_items + other.dropped_out_of_bounds_items
            ),
            first_start=min(starts, default=None),
            last_end=max(ends, default=None),
        )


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


def accept_provider_transcript(
    candidate: AlignedTranscript,
    *,
    duration: float,
    chunk_index: int | str,
    language: str,
    max_end_overrun_seconds: float | None = None,
) -> tuple[AlignedTranscript, CleanupReport]:
    """校验 candidate，按需触发块尾重试，再修复时间轴和字符归属。"""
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
    if max_end_overrun_seconds is not None:
        for index, item in enumerate(candidate.items):
            if (
                item.end > item.start
                and item.end > duration + max_end_overrun_seconds + 1e-9
            ):
                raise _contract_error(
                    chunk_index=chunk_index,
                    language=language,
                    item_index=index,
                    expected=f"end <= {duration} + {max_end_overrun_seconds}",
                    actual=(item.start, item.end),
                    reason="positive-duration timestamp exceeds retry tolerance",
                    error_type=AlignmentEndOutOfBoundsError,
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


def offset_alignment(
    alignment: AlignedTranscript, offset: float, *, end: float
) -> AlignedTranscript:
    """Translate accepted local times within the exact global sample boundary."""
    return AlignedTranscript(
        alignment.text,
        tuple(
            AlignmentItem(
                item.text,
                min(offset + item.start, end),
                min(offset + item.end, end),
                item.probability,
            )
            for item in alignment.items
        ),
    )


def project_normalized_text(
    alignment: AlignedTranscript,
    normalized_text: str,
    *,
    chunk_index: int | str = "normalization",
    language: str = "unknown",
) -> AlignedTranscript:
    owners = source_character_owners(
        alignment,
        chunk_index=chunk_index,
        language=language,
    )
    fragments: list[tuple[str, object, float, float, float | None]] = []

    def append(text: str, owner_indexes: list[int]) -> None:
        if not text or not owner_indexes:
            return
        unique_owners = list(dict.fromkeys(owner_indexes))
        owner_items = [alignment.items[index] for index in unique_owners]
        probabilities = [
            item.probability for item in owner_items if item.probability is not None
        ]
        key: object = (
            ("item", unique_owners[0])
            if len(unique_owners) == 1
            else ("group", tuple(unique_owners))
        )
        fragment = (
            text,
            key,
            owner_items[0].start,
            owner_items[-1].end,
            min(probabilities) if probabilities else None,
        )
        if fragments and fragments[-1][1:] == fragment[1:]:
            previous = fragments[-1]
            fragments[-1] = (previous[0] + text, *previous[1:])
        else:
            fragments.append(fragment)

    def adjacent_owner(position: int) -> int | None:
        return next(
            (owner for owner in reversed(owners[:position]) if owner is not None),
            next((owner for owner in owners[position:] if owner is not None), None),
        )

    for (
        tag,
        source_start,
        source_end,
        normalized_start,
        normalized_end,
    ) in SequenceMatcher(
        None, alignment.text, normalized_text, autojunk=False
    ).get_opcodes():
        replacement = normalized_text[normalized_start:normalized_end]
        if tag == "equal" or (
            tag == "replace"
            and source_end - source_start == normalized_end - normalized_start
        ):
            for offset, char in enumerate(replacement):
                owner = owners[source_start + offset]
                if owner is not None:
                    append(char, [owner])
        elif tag == "replace":
            affected = [
                owner for owner in owners[source_start:source_end] if owner is not None
            ]
            if affected:
                append(replacement, affected)
            else:
                owner = adjacent_owner(source_start)
                if owner is not None:
                    append(
                        "".join(
                            char
                            for char in replacement
                            if not _is_skippable_source_character(char)
                        ),
                        [owner],
                    )
        elif tag == "insert":
            owner = adjacent_owner(source_start)
            if owner is not None:
                append(
                    "".join(
                        char
                        for char in replacement
                        if not _is_skippable_source_character(char)
                    ),
                    [owner],
                )

    return AlignedTranscript(
        normalized_text,
        tuple(
            AlignmentItem(text, start, end, probability)
            for text, _, start, end, probability in fragments
        ),
    )
