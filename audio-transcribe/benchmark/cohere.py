"""使用 Cohere 原生切片的转写评测。"""

from __future__ import annotations

import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any

from scripts.asr.cohere import COMMIT, MODELS, CohereRuntime
from scripts.asr.decode import SAMPLE_RATE, decode_audio
from scripts.io_utils import sha256_file
from scripts.model_identity import MODELS_DIR, validate_model


class Cohere:
    def __init__(self, provider: str):
        name, revision, digest = MODELS[provider]
        self.path = MODELS_DIR / name
        self.provider = provider
        self.gpu = provider == "cohere"
        self.batch = 8 if self.gpu else 4
        self.config = dict(
            model=name,
            revision=revision,
            sha256=digest,
            transformers_commit=COMMIT,
            device="cuda" if self.gpu else "cpu",
            dtype="bfloat16" if self.gpu else "float32",
            batch_size=self.batch,
            cpu_threads=24,
            language="auto",
        )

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

    def infer(self, parts: list[Any]) -> list[dict[str, Any]]:
        return self.runtime.infer(parts)

    def transcribe(self, path: Path) -> dict[str, Any]:
        import torch

        start = perf_counter()
        torch.manual_seed(0)
        free_mib = None
        if self.gpu:
            torch.cuda.empty_cache()
            free_mib = torch.cuda.mem_get_info()[0] // 1048576
            torch.cuda.reset_peak_memory_stats()
        audio = decode_audio(path)
        decoded = perf_counter()
        parts = self.runtime.split(audio)
        if sum(map(len, parts)) != len(audio):
            raise ValueError("切片总长度不符")
        ready = perf_counter()
        offset = 0
        last = 0.0
        boundaries = []
        texts = []
        cuts = []
        errors = unaligned = invalid = words = 0
        for i in range(0, len(parts), self.batch):
            batch = parts[i : i + self.batch]
            for part, row in zip(batch, self.infer(batch), strict=True):
                texts.append(row["text"])
                errors += int(bool(row["alignment_error"]))
                unaligned += len(row["unaligned_words"])
                first = None
                for word in row["chunks"]:
                    a, b = word["timestamp"]
                    a += offset / SAMPLE_RATE
                    b += offset / SAMPLE_RATE
                    if first is None:
                        first = a
                    invalid += int(
                        not last <= a < b <= (offset + len(part)) / SAMPLE_RATE + 0.01
                    )
                    last = b
                    words += 1
                boundaries.append([first, last if first is not None else None])
                offset += len(part)
                cuts.append(offset)
        end = perf_counter()
        return dict(
            status="succeeded",
            worker_seconds=end - start,
            provider_stage_seconds=end - ready,
            decode_seconds=decoded - start,
            split_seconds=ready - decoded,
            chunk_count=len(parts),
            batch_count=math.ceil(len(parts) / self.batch),
            chunk_end_samples=cuts,
            chunk_speech_bounds_seconds=boundaries,
            alignment_errors=errors,
            unaligned_words=unaligned,
            invalid_timestamps=invalid,
            timed_words=words,
            cuda_free_before_mib=free_mib,
            cuda_peak_reserved_mib=torch.cuda.max_memory_reserved() // 1048576
            if self.gpu
            else None,
            cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() // 1048576
            if self.gpu
            else None,
            text=" ".join(texts),
            execution_identity=self.config,
            provider_identity={
                "model": self.config["model"],
                "revision": self.config["revision"],
                "torch": str(torch.__version__),
            },
        )
