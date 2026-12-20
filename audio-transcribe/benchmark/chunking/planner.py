from __future__ import annotations

import math
from typing import Iterable

from benchmark.chunking.optimizer import optimize_chunk_boundaries
from benchmark.chunking.types import (
    BOUNDARY_AUDIO_END,
    BOUNDARY_HARD,
    BOUNDARY_SILENCE,
    BOUNDARY_TYPES,
    MAX_CHUNK_SAMPLES,
    MIN_CHUNK_SAMPLES,
    ChunkLayout,
)


def legal_chunk_count_range(
    sample_count: int,
) -> tuple[int, int]:
    """
    返回合法的切片数量范围 (min, max)
    """
    if (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or sample_count <= 0
    ):
        raise ValueError(f"Invalid audio sample count: {sample_count!r}.")
    if sample_count < MIN_CHUNK_SAMPLES:
        return 1, 1
    minimum = math.ceil(sample_count / MAX_CHUNK_SAMPLES)
    maximum = sample_count // MIN_CHUNK_SAMPLES
    if minimum > maximum:
        raise ValueError("Unable to split audio within the configured chunk bounds.")
    return minimum, maximum


def _normalize_speech_samples(
    sample_count: int,
    intervals: Iterable[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    normalized = []
    for start, end in intervals:
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
        ):
            raise ValueError("Speech sample coordinates must be integers.")
        start_value = max(0, min(sample_count, start))
        end_value = max(0, min(sample_count, end))
        if end_value < start_value:
            raise ValueError(f"Invalid speech interval: {(start, end)!r}.")
        if end_value > start_value:
            normalized.append((start_value, end_value))
    return tuple(normalized)


def validate_layouts(
    layouts: Iterable[ChunkLayout],
    sample_count: int,
) -> tuple[ChunkLayout, ...]:
    chunks = tuple(layouts)
    if not chunks:
        raise ValueError("Chunk layouts must not be empty.")
    short_audio = sample_count < MIN_CHUNK_SAMPLES
    previous_end = 0
    for index, chunk in enumerate(chunks):
        if chunk.index != index or chunk.start_sample != previous_end:
            raise ValueError("Chunks must continuously cover the source audio.")
        length = chunk.sample_count
        if length <= 0 or length > MAX_CHUNK_SAMPLES:
            raise ValueError("Invalid chunk sample count.")
        if not short_audio and length < MIN_CHUNK_SAMPLES:
            raise ValueError("Invalid chunk sample count.")
        if not 0 <= chunk.estimated_speech_samples <= length:
            raise ValueError("Invalid estimated speech sample count.")
        if chunk.end_boundary not in BOUNDARY_TYPES:
            raise ValueError("Invalid chunk boundary.")
        expected_final = index == len(chunks) - 1
        if (chunk.end_boundary == BOUNDARY_AUDIO_END) != expected_final:
            raise ValueError("Only the final chunk may end at audio_end.")
        previous_end = chunk.end_sample
    if previous_end != sample_count:
        raise ValueError("Chunks do not cover the complete source audio.")
    return chunks


def plan_fixed_chunk_count(
    sample_count: int,
    chunk_count: int,
    speech_intervals: Iterable[tuple[int, int]],
) -> tuple[ChunkLayout, ...]:
    minimum, maximum = legal_chunk_count_range(sample_count)
    if not minimum <= chunk_count <= maximum:
        raise ValueError("Chunk count is outside the legal range.")
    intervals = _normalize_speech_samples(sample_count, speech_intervals)
    optimized = optimize_chunk_boundaries(
        duration_samples=sample_count,
        chunk_count=chunk_count,
        speech_intervals=intervals,
        min_chunk_samples=min(sample_count, MIN_CHUNK_SAMPLES),
        max_chunk_samples=MAX_CHUNK_SAMPLES,
    )
    layouts = []
    for index, (start, end, speech) in enumerate(
        zip(
            optimized.boundaries[:-1],
            optimized.boundaries[1:],
            optimized.speech_loads,
            strict=True,
        )
    ):
        boundary = BOUNDARY_AUDIO_END
        if index < chunk_count - 1:
            boundary = (
                BOUNDARY_HARD
                if any(left < end < right for left, right in intervals)
                else BOUNDARY_SILENCE
            )
        layouts.append(ChunkLayout(index, start, end, boundary, speech))
    return validate_layouts(layouts, sample_count)
