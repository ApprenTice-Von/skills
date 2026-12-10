from __future__ import annotations

from collections.abc import Iterable, Iterator

from scripts.asr.alignment import (
    AlignedTranscript,
    AlignmentItem,
    offset_alignment,
    validate_alignment,
)
from scripts.asr.chunking import SAMPLE_RATE
from scripts.asr.pipeline_types import AsrPipelinePlan, ChunkTranscript
from scripts.asr.workspace import chunk_key


def merge_chunk_transcripts(
    plan: AsrPipelinePlan,
    results: dict[str, ChunkTranscript],
) -> AlignedTranscript:
    def planned_results() -> Iterator[ChunkTranscript]:
        for layout in plan.chunks:
            key = chunk_key(layout.index)
            if key not in results:
                raise RuntimeError(f"Missing ASR chunk result: {key}")
            yield results[key]

    return merge_chunk_alignments(
        planned_results(),
        plan.source.duration,
        language=str(plan.provider_request["language"]),
    )


def merge_chunk_alignments(
    transcripts: Iterable[ChunkTranscript], duration: float, *, language: str
) -> AlignedTranscript:
    text_parts: list[str] = []
    items: list[AlignmentItem] = []
    for transcript in transcripts:
        if not transcript.text and not transcript.words:
            continue
        text_parts.append(transcript.text)
        transcript.validate(language=language)
        items.extend(
            offset_alignment(
                transcript.alignment,
                transcript.start_sample / SAMPLE_RATE,
                end=transcript.end_sample / SAMPLE_RATE,
            ).items
        )
    text = " ".join(text_parts)
    alignment = AlignedTranscript(text, tuple(items))
    validate_alignment(
        alignment,
        duration,
        chunk_index="merged",
        language=language,
    )
    if not alignment.text.strip() or not alignment.items:
        raise RuntimeError("A complete transcription must contain text and timestamps.")
    return alignment
