"""使用 Cohere 原生切片的转写评测。"""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter
from typing import Any

from scripts.asr.alignment import AlignmentContractError, accept_transcription
from scripts.asr.cohere import (
    COMMIT,
    MODELS,
    CohereRuntime,
    TranscriptionTrace,
    execution_policy,
)
from scripts.asr.decode import SAMPLE_RATE, decode_audio
from scripts.asr.errors import NoSpeechDetectedError
from scripts.io_utils import sha256_file
from scripts.model_identity import MODELS_DIR, validate_model


class Cohere:
    def __init__(
        self,
        provider: str,
        *,
        batch_size: int | None = None,
        cpu_threads: int | None = None,
    ):
        name, revision, digest = MODELS[provider]
        self.path = MODELS_DIR / name
        self.provider = provider
        self.config = dict(
            model=name,
            revision=revision,
            sha256=digest,
            transformers_commit=COMMIT,
            **execution_policy(provider, cpu_threads, batch_size=batch_size),
            language="auto",
        )

        self.gpu = self.config["device"] == "cuda"

    def prepare(self) -> None:
        validate_model(self.provider, self.path)
        if sha256_file(self.path / "model.safetensors") != self.config["sha256"]:
            raise ValueError("Cohere 权重不匹配")
        os.environ.update(
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_PROGRESS_BARS="1",
            TOKENIZERS_PARALLELISM="false",
        )
        self.runtime = CohereRuntime(self.path, self.config)

    def transcribe(self, path: Path) -> dict[str, Any]:
        import torch

        start = perf_counter()
        free_mib = None
        if self.gpu:
            torch.cuda.empty_cache()
            free_mib = torch.cuda.mem_get_info()[0] // 1048576
            torch.cuda.reset_peak_memory_stats()
        audio = decode_audio(path)
        decoded = perf_counter()
        trace = TranscriptionTrace()
        candidate = self.runtime.transcribe(audio, diagnostic_trace=trace)
        end = perf_counter()
        last = 0.0
        boundaries = []
        invalid = begin = 0
        for cut, stop in zip(
            trace.chunk_end_samples, trace.chunk_end_items, strict=True
        ):
            words = candidate.items[begin:stop]
            for word in words:
                invalid += int(
                    not last <= word.start < word.end <= cut / SAMPLE_RATE + 0.01
                )
                last = word.end
            boundaries.append(
                [words[0].start, words[-1].end] if words else [None, None]
            )
            begin = stop
        if trace.alignment_errors or trace.unaligned_words:
            acceptance = "alignment_error"
        else:
            try:
                accept_transcription(candidate, len(audio) / SAMPLE_RATE, self.provider)
            except AlignmentContractError:
                acceptance = "alignment_error"
            except NoSpeechDetectedError:
                acceptance = "no_speech"
            else:
                acceptance = "accepted"
        return dict(
            status="succeeded",
            worker_seconds=perf_counter() - start,
            provider_stage_seconds=end - trace.split_at,
            decode_seconds=decoded - start,
            split_seconds=trace.split_at - decoded,
            chunk_count=len(trace.chunk_end_samples),
            batch_count=trace.batch_count,
            chunk_end_samples=trace.chunk_end_samples,
            chunk_speech_bounds_seconds=boundaries,
            transcript_acceptance=acceptance,
            alignment_errors=trace.alignment_errors,
            unaligned_words=trace.unaligned_words,
            invalid_timestamps=invalid,
            timed_words=len(candidate.items),
            cuda_free_before_mib=free_mib,
            cuda_peak_reserved_mib=torch.cuda.max_memory_reserved() // 1048576
            if self.gpu
            else None,
            cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() // 1048576
            if self.gpu
            else None,
            text=candidate.text,
            execution_identity=self.config,
            provider_identity={
                "model": self.config["model"],
                "revision": self.config["revision"],
                "torch": str(torch.__version__),
            },
        )
