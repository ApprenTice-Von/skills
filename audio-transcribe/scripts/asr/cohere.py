"""Cohere 原生切片、批量生成与逐词时间戳。"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from importlib.metadata import distribution
from pathlib import Path
from time import perf_counter
from typing import Any

from scripts.asr.alignment import (
    AlignedTranscript,
    AlignmentContractError,
    AlignmentItem,
)
from scripts.asr.decode import SAMPLE_RATE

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


def pinned_transformers() -> bool:
    import json
    from importlib.metadata import PackageNotFoundError

    try:
        origin = json.loads(
            distribution("transformers").read_text("direct_url.json") or "{}"
        )
        return (
            isinstance(origin, dict)
            and origin.get("url")
            == f"https://github.com/huggingface/transformers/archive/{COMMIT}.zip"
        )
    except (PackageNotFoundError, ValueError, OSError):
        return False


def add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    def positive(value: str) -> int:
        number = int(value)
        if number < 1:
            raise argparse.ArgumentTypeError("expected a positive integer")
        return number

    parser.add_argument(
        "--batch-size", type=positive, help="Maximum audio chunks per inference batch"
    )
    parser.add_argument(
        "--cpu-threads", type=positive, help="PyTorch CPU intra-op threads"
    )


def execution_policy(
    provider: str, cpu_threads: int | None = None, *, batch_size: int | None = None
) -> dict[str, Any]:
    for name, value in (("cpu_threads", cpu_threads), ("batch_size", batch_size)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer.")
    gpu = provider == "cohere"
    return {
        "device": "cuda" if gpu else "cpu",
        "dtype": "bfloat16" if gpu else "float32",
        "batch_size": batch_size or (16 if gpu else 8),
        "cpu_threads": cpu_threads or min(4 if gpu else 24, os.cpu_count() or 1),
        "seed": 0,
    }


@dataclass
class TranscriptionTrace:
    split_at: float = 0.0
    batch_count: int = 0
    chunk_end_samples: list[int] = field(default_factory=list)
    chunk_end_items: list[int] = field(default_factory=list)
    alignment_errors: int = 0
    unaligned_words: int = 0


class CohereRuntime:
    def __init__(self, path: Path, config: dict[str, Any]):
        self.path = path
        self.config = config
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        if not pinned_transformers():
            raise RuntimeError("请检查 Cohere 环境的 Transformers 提交")
        import torch
        from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import (
            _is_chinese_or_japanese_script,
        )

        self._compact_script = _is_chinese_or_japanese_script
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        torch.set_num_threads(self.config["cpu_threads"])
        self.processor: Any = AutoProcessor.from_pretrained(
            str(self.path), local_files_only=True
        )
        self.model: Any = (
            AutoModelForSpeechSeq2Seq.from_pretrained(
                str(self.path),
                local_files_only=True,
                dtype=getattr(torch, self.config["dtype"]),
            )
            .eval()
            .to(self.config["device"])
        )

    def infer(self, parts: list[Any]) -> list[dict[str, Any]]:
        import torch

        processor = self.processor
        with torch.inference_mode():
            inputs = processor.apply_transcription_request(parts, language=None)
            if len(inputs.pop("audio_chunk_index")) != len(parts):
                raise ValueError("Cohere 输入被重复切片")
            attention_mask = inputs["attention_mask"]
            generated = self.model.generate(
                **inputs.to(self.config["device"], dtype=self.model.dtype),
                return_alignment_logits=True,
            )
            texts = processor.decode(generated.sequences, skip_special_tokens=True)
            logits = generated.alignment_logits
            cpu_logits = type(logits)(**{k: v.cpu() for k, v in logits.items()})
            return processor.align_word_timestamps(
                texts, cpu_logits, attention_mask, language=None
            )

    def split(self, samples: Any) -> list[Any]:
        import torch

        parts = [
            t.numpy()
            for t in self.processor.feature_extractor._split_audio_chunks_energy(
                torch.from_numpy(samples)
            )
        ]
        if (
            not parts
            or sum(map(len, parts)) != len(samples)
            or any(not len(p) for p in parts)
        ):
            raise ValueError("Cohere 原生切片未覆盖全部采样")
        return parts

    def transcribe(
        self, samples: Any, *, diagnostic_trace: TranscriptionTrace | None = None
    ) -> AlignedTranscript:
        import torch

        torch.manual_seed(self.config["seed"])
        parts = self.split(samples)
        trace = diagnostic_trace
        if trace is not None:
            trace.split_at = perf_counter()
        size = self.config["batch_size"]
        texts = []
        items = []
        offset = 0
        for start in range(0, len(parts), size):
            if trace is not None:
                trace.batch_count += 1
            batch = parts[start : start + size]
            for part, row in zip(batch, self.infer(batch), strict=True):
                if trace is not None:
                    trace.alignment_errors += int(bool(row["alignment_error"]))
                    trace.unaligned_words += len(row["unaligned_words"])
                elif row["alignment_error"] or row["unaligned_words"]:
                    raise AlignmentContractError(
                        f"Cohere 第 {len(texts) + 1} 片有未对齐文字"
                    )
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
                if trace is not None:
                    trace.chunk_end_samples.append(offset)
                    trace.chunk_end_items.append(len(items))

        compact = self._compact_script("".join(texts))
        return AlignedTranscript(
            ("" if compact else " ").join(filter(None, texts)), tuple(items)
        )
