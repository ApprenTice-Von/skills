"""Cohere 切片对照实验，仅供 benchmark 的独立 worker 使用。"""

from __future__ import annotations

import math
import os
import sys
from importlib.metadata import distribution
from pathlib import Path
from time import perf_counter
from typing import Any

from benchmark import ROOT
from scripts.io_utils import sha256_file

HOME = ROOT / "tmp/cohere-probe"
COMMIT = "7e9e270f4cc745639346a7a334924d672c1866fd"
MODELS = {
    "cohere": (
        "cohere-transcribe-2.0",
        "e7a14c47621a0b2f905fe22e42f601ac0e218201",
        "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30",
    ),
    "cohere-nano": (
        "cohere-transcribe-2.0-nano",
        "d99838e261282b5198596c33d7a106ca66230ff0",
        "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14",
    ),
}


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
        if COMMIT not in (
            distribution("transformers").read_text("direct_url.json") or ""
        ):
            raise RuntimeError("请检查 Cohere 隔离环境的 Transformers 提交")
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        torch.set_num_threads(24)
        self.processor: Any = AutoProcessor.from_pretrained(
            str(self.path), local_files_only=True
        )
        self.model: Any = (
            AutoModelForSpeechSeq2Seq.from_pretrained(
                str(self.path),
                local_files_only=True,
                dtype=getattr(torch, identity["dtype"]),
            )
            .eval()
            .to(identity["device"])
        )
        return self

    def infer(self, parts: list[Any]) -> list[dict[str, Any]]:
        import torch

        p = self.processor
        with torch.inference_mode():
            x = p.apply_transcription_request(parts, language=None)
            if len(x.pop("audio_chunk_index")) != len(parts):
                raise ValueError("Cohere 输入被重复切片")
            mask = x["attention_mask"]
            y = self.model.generate(
                **x.to(self.config["device"], dtype=self.model.dtype),
                return_alignment_logits=True,
            )
            txt = p.decode(y.sequences, skip_special_tokens=True)
            logits = y.alignment_logits
            cpu_logits = type(logits)(**{k: v.cpu() for k, v in logits.items()})
            return p.align_word_timestamps(txt, cpu_logits, mask, language=None)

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
            parts = [
                t.numpy()
                for t in self.processor.feature_extractor._split_audio_chunks_energy(
                    torch.from_numpy(audio.samples)
                )
            ]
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
