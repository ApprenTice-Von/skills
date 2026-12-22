"""Cohere 原生切片、批量生成与逐词时间戳。"""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from importlib.metadata import distribution
from pathlib import Path
from time import perf_counter
from typing import Any

from scripts.asr.alignment import (
    AlignedTranscript,
    AlignmentContractError,
    AlignmentItem,
    source_character_owners,
)
from scripts.asr.decode import SAMPLE_RATE
from scripts.process_logging import get_logger

logger = get_logger(__name__)
_LOOP = re.compile(r"(.{1,8}?)\1{7,}")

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
        "chunk_retry": {
            "mode": "bisect_once_min_energy",
            "center_percent": [40, 60],
            "window_samples": 1280,
            "step_samples": 160,
            "triggers": [
                "replacement_character",
                "alignment",
                "coverage",
                "no_eos_loop",
            ],
            "loop_pattern": _LOOP.pattern,
        },
    }


def _chunk_error(row: dict[str, Any]) -> str | None:
    if "\ufffd" in row["text"]:
        return "转写含替换字符 U+FFFD"
    if error := row["alignment_error"]:
        logger.debug("Cohere 对齐诊断：%s", error)
        if "frames are too few for" in str(error):
            return "音频帧数不足，无法为生成的文字分配时间戳"
        if str(error).startswith("Infeasible word boundary"):
            return "无法按原文顺序确定词的时间边界"
        return "模型未能完成时间戳对齐"
    if row["unaligned_words"]:
        return f"有 {len(row['unaligned_words'])} 个文字项未对齐"
    if row.get("no_eos") and _LOOP.search(row["text"]):
        return "生成未正常结束且出现连续重复"
    try:
        source_character_owners(
            AlignedTranscript(
                row["text"],
                tuple(AlignmentItem(w["text"], *w["timestamp"]) for w in row["chunks"]),
            )
        )
    except AlignmentContractError as exc:
        logger.debug("Cohere 分片字符覆盖校验失败：%s", exc)
        return "转写文字与时间戳不匹配"
    return None


def _bisect(part: Any, policy: dict[str, Any]) -> list[Any]:
    import numpy as np

    low, high = policy["center_percent"]
    half = policy["window_samples"] // 2
    centers = range(
        max(half, len(part) * low // 100),
        min(len(part) - half + 1, len(part) * high // 100),
        policy["step_samples"],
    )
    if not centers:
        return []
    cut = min(centers, key=lambda i: float(np.mean(part[i - half : i + half] ** 2)))
    return [part[:cut], part[cut:]]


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
            rows = processor.align_word_timestamps(
                texts, cpu_logits, attention_mask, language=None
            )
            eos = self.model.generation_config.eos_token_id
            for row, ids in zip(rows, generated.sequences.tolist(), strict=True):
                row["no_eos"] = eos not in ids
            return rows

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

    def _batches(
        self, parts: list[Any], trace: TranscriptionTrace | None
    ) -> Iterator[tuple[Any, dict[str, Any]]]:
        size = self.config["batch_size"]
        for start in range(0, len(parts), size):
            if trace is not None:
                trace.batch_count += 1
            batch = parts[start : start + size]
            yield from zip(batch, self.infer(batch), strict=True)

    def _resolve_chunk(
        self,
        part: Any,
        row: dict[str, Any],
        number: int,
        offset: int,
        trace: TranscriptionTrace | None,
    ) -> list[tuple[Any, dict[str, Any]]]:
        reason = _chunk_error(row)
        if not reason:
            return [(part, row)]

        detail = (
            f"Cohere 第 {number} 片（{offset / SAMPLE_RATE:.2f}–"
            f"{(offset + len(part)) / SAMPLE_RATE:.2f} 秒）：{reason}"
        )
        result = [(part, row)]
        children = _bisect(part, self.config["chunk_retry"])
        if children:
            logger.info(
                "%s，拆分重试一次，切点 %.3f 秒",
                detail,
                (offset + len(children[0])) / SAMPLE_RATE,
            )
            result = list(self._batches(children, trace))
            for index, (_, child) in enumerate(result, 1):
                failure = _chunk_error(child)
                if failure:
                    detail += f"。拆分重试后第 {index} 个子片仍异常：{failure}"
                    break
            else:
                if any(child["chunks"] for _, child in result):
                    return result
                detail += "。拆分重试后没有可用的时间戳"
        else:
            detail += "。片段过短，无法拆分重试"
        if trace is None:
            raise AlignmentContractError(detail)
        # benchmark 保留失败候选用于诊断，但不能将其计为通过。
        trace.alignment_errors += 1
        logger.warning("%s", detail)
        return result

    def transcribe(
        self, samples: Any, *, diagnostic_trace: TranscriptionTrace | None = None
    ) -> AlignedTranscript:
        import torch

        torch.manual_seed(self.config["seed"])
        parts = self.split(samples)
        trace = diagnostic_trace
        if trace is not None:
            trace.split_at = perf_counter()
        texts = []
        items = []
        offset = 0
        for number, (original, first) in enumerate(self._batches(parts, trace), 1):
            for part, row in self._resolve_chunk(
                original, first, number, offset, trace
            ):
                if trace is not None:
                    trace.unaligned_words += len(row["unaligned_words"])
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
