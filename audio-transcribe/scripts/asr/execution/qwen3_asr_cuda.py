from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from typing import Any, Callable

from scripts.asr.alignment import (
    AlignmentEndOutOfBoundsError,
    CleanupReport,
    accept_provider_transcript,
)
from scripts.asr.chunking import (
    DEFAULT_PLANNING_PARAMETERS,
    DEFAULT_VAD_PARAMETERS,
    SAMPLE_RATE,
    ChunkLayout,
    NormalizedAudio,
    PlanningParameters,
    detect_speech_samples,
    plan_chunks,
)
from scripts.asr.chunking.planner import plan_silence_split
from scripts.asr.merge import merge_chunk_alignments
from scripts.asr.pipeline_types import ChunkTranscript
from scripts.asr.providers.base import BatchAsrProvider
from scripts.asr.providers.qwen3_asr import QWEN3_ASR_END_TIME_TOLERANCE_SECONDS
from scripts.config import QWEN3_ASR_MAX_INFERENCE_BATCH_SIZE
from scripts.process_logging import get_logger

logger = get_logger(__name__)


class Qwen3AsrCudaPolicy:
    name = "qwen3-asr-cuda"
    planning_parameters = DEFAULT_PLANNING_PARAMETERS

    def execution_identity(self, sample_count: int) -> dict[str, Any]:
        del sample_count
        return {
            "policy": self.name,
            "batch_size": QWEN3_ASR_MAX_INFERENCE_BATCH_SIZE,
            "count_strategy": "full",
            "group_size": QWEN3_ASR_MAX_INFERENCE_BATCH_SIZE,
            "batch_isolation": True,
            "silence_split_retry": {
                "min_silence_duration_ms": 60,
                "silence_step_ms": 60,
                "min_chunk_samples": 15 * SAMPLE_RATE,
                "max_chunk_samples": 66 * SAMPLE_RATE,
                "overrun_trigger_seconds": QWEN3_ASR_END_TIME_TOLERANCE_SECONDS,
                "fallback_to_reconcile": True,
            },
        }

    def layouts(
        self,
        sample_count: int,
        speech_intervals: list[tuple[int, int]],
        identity: dict[str, Any],
    ) -> tuple[ChunkLayout, ...]:
        return plan_chunks(
            sample_count,
            speech_intervals,
            group_size=int(identity["group_size"]),
            count_strategy="full",
            parameters=self.planning_parameters,
        )

    def execute(
        self,
        provider: BatchAsrProvider,
        audio: NormalizedAudio,
        pending: list[ChunkLayout],
        identity: dict[str, Any],
        cache: Callable[[ChunkTranscript], None],
        prepared_model: Any | None = None,
    ) -> dict[str, BaseException]:
        if not pending:
            return {}
        model = (
            prepared_model if prepared_model is not None else provider.prepare(identity)
        )
        failures: dict[str, BaseException] = {}
        batch_size = int(identity["batch_size"])
        for offset in range(0, len(pending), batch_size):
            batch_number = offset // batch_size + 1
            batch = pending[offset : offset + batch_size]
            items = [(audio.slice(layout), layout) for layout in batch]
            batch_failed = False
            try:
                for transcript in provider.transcribe_batch(model, items):
                    cache(transcript)
            except Exception:
                batch_failed = True
                logger.warning(
                    "ASR batch failed: provider=%s policy=%s batch=%d "
                    "chunks=chunk_%03d..chunk_%03d attempt=batch action=isolate",
                    provider.name,
                    self.name,
                    batch_number,
                    batch[0].index,
                    batch[-1].index,
                    exc_info=True,
                )
            if not batch_failed:
                continue
            for samples, layout in items:
                try:
                    raw = provider.transcribe_one(model, samples, layout)
                    try:
                        cache(raw)
                    except AlignmentEndOutOfBoundsError as error:
                        retry_settings = identity["silence_split_retry"]
                        logger.warning(
                            "ASR chunk end out of bounds: chunk=chunk_%03d action=silence_split error=%s",
                            layout.index,
                            error,
                        )
                        try:
                            recovered = _transcribe_silence_split(
                                provider,
                                model,
                                NormalizedAudio(samples),
                                layout,
                                retry_settings,
                            )
                        except Exception as retry_error:
                            if not retry_settings.get("fallback_to_reconcile", False):
                                raise RuntimeError(
                                    f"{error}; silence split retry failed: {retry_error}"
                                ) from retry_error
                            logger.warning(
                                "ASR silence split retry: chunk=chunk_%03d "
                                "action=fallback_reconcile error=%s",
                                layout.index,
                                retry_error,
                            )
                            alignment, report = accept_provider_transcript(
                                raw.alignment,
                                duration=layout.sample_count / SAMPLE_RATE,
                                chunk_index=layout.index,
                                language=provider.language,
                            )
                            recovered = replace(
                                raw,
                                text=alignment.text,
                                words=alignment.items,
                                cleanup_report=raw.cleanup_report.combine(report),
                            )
                        cache(recovered)
                except Exception as exc:
                    logger.error(
                        "ASR chunk failed: provider=%s policy=%s batch=%d "
                        "chunk=chunk_%03d attempt=isolation action=fail",
                        provider.name,
                        self.name,
                        batch_number,
                        layout.index,
                        exc_info=True,
                    )
                    failures[f"chunk_{layout.index:03d}"] = exc
        return failures


def _transcribe_silence_split(
    provider: BatchAsrProvider,
    model: Any,
    audio: NormalizedAudio,
    parent: ChunkLayout,
    settings: dict[str, int],
) -> ChunkTranscript:
    started = perf_counter()
    limits = PlanningParameters(
        min_chunk_samples=settings["min_chunk_samples"],
        max_chunk_samples=settings["max_chunk_samples"],
    )
    if audio.sample_count < 2 * limits.min_chunk_samples:
        raise RuntimeError(
            "Audio chunk is too short to split into two legal subchunks."
        )

    minimum = settings["min_silence_duration_ms"]
    step = settings["silence_step_ms"]
    for threshold in range(
        DEFAULT_VAD_PARAMETERS.min_silence_duration_ms, minimum - step, -step
    ):
        threshold = max(threshold, minimum)
        speech = detect_speech_samples(
            audio, replace(DEFAULT_VAD_PARAMETERS, min_silence_duration_ms=threshold)
        )
        layouts = plan_silence_split(audio.sample_count, speech, limits)
        logger.info(
            "ASR silence split plan: chunk=chunk_%03d min_silence_ms=%d subchunk_samples=%s",
            parent.index,
            threshold,
            [layout.sample_count for layout in layouts],
        )
        if layouts:
            break
    else:
        raise RuntimeError(f"No legal silence split at or above {minimum} ms.")

    accepted = []
    cleanup = CleanupReport()
    for layout in layouts:
        raw = provider.transcribe_one(model, audio.slice(layout), layout)
        raw.validate_metadata()
        if (raw.chunk_index, raw.start_sample, raw.end_sample) != (
            layout.index,
            layout.start_sample,
            layout.end_sample,
        ):
            raise RuntimeError("Provider returned mismatched ASR subchunk identity.")
        alignment, report = accept_provider_transcript(
            raw.alignment,
            duration=layout.sample_count / SAMPLE_RATE,
            chunk_index=f"chunk_{parent.index:03d}/{layout.index}",
            language=provider.language,
        )
        report = raw.cleanup_report.combine(report)
        cleanup = cleanup.combine(report, offset=layout.start_sample / SAMPLE_RATE)
        accepted.append(
            replace(
                raw, text=alignment.text, words=alignment.items, cleanup_report=report
            )
        )
    merged = merge_chunk_alignments(
        accepted, audio.duration, language=provider.language, allow_empty=True
    )
    elapsed = perf_counter() - started
    logger.info(
        "ASR silence split retry: chunk=chunk_%03d subchunks=%d status=succeeded",
        parent.index,
        len(layouts),
    )
    return ChunkTranscript(
        parent.index,
        parent.start_sample,
        parent.end_sample,
        merged.text,
        merged.items,
        {},
        elapsed,
        cleanup,
    )
