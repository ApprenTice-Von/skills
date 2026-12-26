"""使用 Cohere 原生切片的转写评测。"""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter
from typing import Any

from scripts.asr.alignment import (
    AlignedTranscript,
    AlignmentContractError,
    AlignmentItem,
    accept_transcription,
)
from scripts.asr.cohere import COMMIT, MODELS, CohereRuntime, execution_policy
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
        self.config: dict[str, Any] = dict(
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

        torch.manual_seed(self.config["seed"])
        parts = self.runtime.split(audio)
        split_at = perf_counter()

        size = self.config["batch_size"]
        texts: list[str] = []
        items: list[AlignmentItem] = []
        chunk_end_samples: list[int] = []
        chunk_end_items: list[int] = []
        batch_count = 0
        alignment_errors = 0
        unaligned_words = 0
        offset = 0
        for batch_start in range(0, len(parts), size):
            batch_count += 1
            batch = parts[batch_start : batch_start + size]
            for part, row in zip(batch, self.runtime.infer(batch), strict=True):
                alignment_errors += int(bool(row["alignment_error"]))
                unaligned_words += len(row["unaligned_words"])
                texts.append(row["text"])
                for word in row["chunks"]:
                    word_start, word_end = word["timestamp"]
                    items.append(
                        AlignmentItem(
                            word["text"],
                            offset / SAMPLE_RATE + word_start,
                            offset / SAMPLE_RATE + word_end,
                        )
                    )
                offset += len(part)
                chunk_end_samples.append(offset)
                chunk_end_items.append(len(items))

        compact = self.runtime._compact_script("".join(texts))
        candidate = AlignedTranscript(
            ("" if compact else " ").join(filter(None, texts)), tuple(items)
        )
        end = perf_counter()

        last = 0.0
        boundaries = []
        invalid = begin = 0
        for cut, stop in zip(chunk_end_samples, chunk_end_items, strict=True):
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

        if alignment_errors or unaligned_words:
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
            transcribe_seconds=perf_counter() - start,
            provider_stage_seconds=end - split_at,
            decode_seconds=decoded - start,
            split_seconds=split_at - decoded,
            chunk_count=len(chunk_end_samples),
            batch_count=batch_count,
            chunk_end_samples=chunk_end_samples,
            chunk_speech_bounds_seconds=boundaries,
            transcript_acceptance=acceptance,
            alignment_errors=alignment_errors,
            unaligned_words=unaligned_words,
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
