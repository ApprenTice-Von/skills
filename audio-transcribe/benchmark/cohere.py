"""Cohere 切片对照实验，仅供 benchmark 的独立 worker 使用。"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

from benchmark import ROOT
from scripts.asr.cohere import COMMIT, MODELS, CohereRuntime
from scripts.io_utils import sha256_file

HOME = ROOT / "tmp/cohere-probe"


def project_chunks(audio: Any) -> tuple[list[Any], int, float]:
    from scripts.asr.chunking import DEFAULT_VAD_PARAMETERS, detect_speech_samples
    from scripts.asr.chunking.planner import PlanningParameters, plan_fixed_chunk_count

    start = perf_counter()
    speech = detect_speech_samples(audio, DEFAULT_VAD_PARAMETERS)
    vad = perf_counter() - start
    layouts = plan_fixed_chunk_count(
        audio.sample_count,
        math.ceil(audio.sample_count / (32 * 16000)),
        speech,
        PlanningParameters(15 * 16000, 35 * 16000),
    )
    return (
        [audio.samples[c.start_sample : c.end_sample] for c in layouts],
        sum(c.end_boundary == "hard" for c in layouts),
        vad,
    )


class Cohere:
    def __init__(self, provider: str):
        name, revision, digest = MODELS[provider]
        self.path = HOME / name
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

    def prepare(self, identity: dict[str, Any]) -> Cohere:
        if (
            identity != self.config
            or sha256_file(self.path / "model.safetensors") != identity["sha256"]
        ):
            raise ValueError("Cohere 权重或配置不匹配")
        # 仅此 worker 优先加载隔离环境的 Transformers，复用项目 CUDA 和 VAD。
        sys.path.insert(0, str(HOME / ".venv/Lib/site-packages"))
        os.environ.update(
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_PROGRESS_BARS="1",
            TOKENIZERS_PARALLELISM="false",
        )
        self.runtime = CohereRuntime(self.path, self.config, None)
        return self

    def infer(self, parts: list[Any]) -> list[dict[str, Any]]:
        return self.runtime.infer(parts)

    def transcribe(self, path: Path, mode: str) -> dict[str, Any]:
        import torch

        from scripts.asr.chunking import decode_normalized_audio

        start = perf_counter()
        torch.manual_seed(0)
        free_mib = None
        if self.gpu:
            torch.cuda.empty_cache()
            free_mib = torch.cuda.mem_get_info()[0] // 1048576
            torch.cuda.reset_peak_memory_stats()
        audio = decode_normalized_audio(path)
        decoded = perf_counter()
        vad = 0.0
        hard = None
        if mode == "project-slicing":
            parts, hard, vad = project_chunks(audio)
        else:
            # 复用固定版本的原生切点，用真实采样数累计偏移，避免逐片 10ms 舍入误差。
            parts = self.runtime.split(audio.samples)
        if sum(map(len, parts)) != audio.sample_count:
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
                    a += offset / 16000
                    b += offset / 16000
                    if first is None:
                        first = a
                    invalid += int(
                        not last <= a < b <= (offset + len(part)) / 16000 + 0.01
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
            vad_seconds=vad,
            split_seconds=ready - decoded - vad,
            chunk_count=len(parts),
            batch_count=math.ceil(len(parts) / self.batch),
            hard_cut_count=hard,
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
            execution_identity={**self.config, "mode": mode},
            provider_identity={
                "model": self.config["model"],
                "revision": self.config["revision"],
                "torch": str(torch.__version__),
            },
        )
