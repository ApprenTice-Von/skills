from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.chunking.types import SAMPLE_RATE, NormalizedAudio


def decode_normalized_audio(audio_path: Path) -> NormalizedAudio:
    from scripts.asr.decode import decode_audio

    samples = decode_audio(audio_path)
    return NormalizedAudio(np.asarray(samples, dtype=np.float32), SAMPLE_RATE)


def detect_speech_samples(
    audio: NormalizedAudio,
    vad_parameters: Any,
) -> list[tuple[int, int]]:
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise RuntimeError(
            "请在当前 CPU 或 CUDA 环境额外同步 --group benchmark 以使用 Silero VAD。"
        ) from exc

    options = VadOptions(
        threshold=vad_parameters.threshold,
        neg_threshold=vad_parameters.neg_threshold,
        min_speech_duration_ms=vad_parameters.min_speech_duration_ms,
        min_silence_duration_ms=vad_parameters.min_silence_duration_ms,
        max_speech_duration_s=(
            math.inf
            if vad_parameters.max_speech_duration_s is None
            else vad_parameters.max_speech_duration_s
        ),
        speech_pad_ms=vad_parameters.speech_pad_ms,
    )
    timestamps = get_speech_timestamps(
        audio.samples,
        options,
        sampling_rate=audio.sample_rate,
    )
    return [(int(item["start"]), int(item["end"])) for item in timestamps]
