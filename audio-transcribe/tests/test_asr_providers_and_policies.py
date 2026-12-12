from __future__ import annotations

import argparse
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from scripts.asr.alignment import (
    AlignedTranscript,
    CleanupReport,
    TranscriptWord,
    accept_provider_transcript,
)
from scripts.asr.chunking import SAMPLE_RATE, ChunkLayout, NormalizedAudio
from scripts.asr.execution import Qwen3AsrCudaPolicy, WhisperCpuPolicy
from scripts.asr.pipeline_types import ChunkTranscript
from scripts.asr.providers import Qwen3AsrProvider, WhisperProvider
from scripts.asr.providers.qwen3_asr import QWEN3_ASR_END_TIME_TOLERANCE_SECONDS
from scripts.config import QWEN3_ASR_DEVICE_MAP, QWEN3_ASR_DTYPE
from scripts.process_logging import LoggingSession, get_logger
from scripts.runtime_options import TranscribeOptions

pytestmark = pytest.mark.usefixtures("installed_models")


@contextmanager
def isolated_logging_session(log_path):
    root_logger = get_logger()
    handlers = list(root_logger.handlers)
    level = root_logger.level
    propagate = root_logger.propagate
    try:
        with LoggingSession(log_path):
            yield
    finally:
        root_logger.handlers[:] = handlers
        root_logger.setLevel(level)
        root_logger.propagate = propagate


def test_whisper_provider_forces_word_timestamps_and_preserves_probability() -> None:
    calls = []
    model = SimpleNamespace(
        transcribe=lambda samples, **kwargs: (
            iter(
                [
                    SimpleNamespace(
                        text=" hello",
                        words=[
                            SimpleNamespace(
                                word=" hello", start=0.0, end=0.5, probability=0.8
                            )
                        ],
                    )
                ]
            ),
            SimpleNamespace(
                language="en",
                language_probability=1.0,
                duration=1.0,
                duration_after_vad=0.5,
            ),
        )
    )
    original = model.transcribe

    def capture(samples, **kwargs):
        calls.append(kwargs)
        return original(samples, **kwargs)

    model.transcribe = capture
    provider = WhisperProvider(TranscribeOptions(language="en", model_path="model"))
    transcript = provider.transcribe_one(
        model,
        np.zeros(16_000, dtype=np.float32),
        ChunkLayout(0, 0, 16_000, "audio_end", 1),
    )

    assert calls[0]["word_timestamps"] is True
    assert transcript.words[0].probability == 0.8


def test_whisper_provider_preserves_raw_timestamps_without_early_validation() -> None:
    model = SimpleNamespace(
        transcribe=lambda samples, **kwargs: (
            iter(
                [
                    SimpleNamespace(
                        text="hello world",
                        words=[
                            SimpleNamespace(
                                word="hello",
                                start=0.0004,
                                end=0.5004,
                                probability=0.8,
                            ),
                            SimpleNamespace(
                                word="world",
                                start=0.4,
                                end=1.2,
                                probability=0.7,
                            ),
                        ],
                    )
                ]
            ),
            SimpleNamespace(language="en"),
        )
    )
    provider = WhisperProvider(TranscribeOptions(language="en", model_path="model"))

    transcript = provider.transcribe_one(
        model,
        np.zeros(16_000, dtype=np.float32),
        ChunkLayout(0, 0, 16_000, "audio_end", 1),
    )

    assert transcript.words[0].start == 0.0004
    assert transcript.words[0].end == 0.5004
    assert transcript.words[1].start == 0.4
    accepted, report = accept_provider_transcript(
        transcript.alignment, duration=1.0, chunk_index=0, language="en"
    )
    assert accepted.items[1] == TranscriptWord("world", 0.5004, 1.0, 0.7)
    assert report.clamped_items == 1


def test_qwen_provider_parses_probability_as_none() -> None:
    provider = Qwen3AsrProvider("zh")
    result = SimpleNamespace(
        text="你好",
        time_stamps=SimpleNamespace(
            items=[SimpleNamespace(text="你好", start_time=0.0004, end_time=0.5004)]
        ),
    )

    transcript = provider.parse_result(
        result, ChunkLayout(0, 0, 16_000, "audio_end", 1), 0.2
    )

    assert transcript.words[0].probability is None
    assert transcript.words[0].start == 0.0004
    assert transcript.words[0].end == 0.5004
    identity = provider.request_identity()
    assert identity["provider"] == "qwen3-asr"
    assert identity["max_new_tokens"] > 0
    assert identity["return_time_stamps"] is True


def test_providers_normalize_numpy_scalars_without_coercing_invalid_types() -> None:
    qwen = Qwen3AsrProvider("zh")
    qwen_result = SimpleNamespace(
        text="你好",
        time_stamps=SimpleNamespace(
            items=[
                SimpleNamespace(
                    text="你好",
                    start_time=np.float32(0.25),
                    end_time=np.float64(0.75),
                )
            ]
        ),
    )
    qwen_transcript = qwen.parse_result(
        qwen_result, ChunkLayout(0, 0, 16_000, "audio_end", 1), 0.1
    )
    assert type(qwen_transcript.words[0].start) is float
    assert type(qwen_transcript.words[0].end) is float
    accepted_qwen, _ = accept_provider_transcript(
        qwen_transcript.alignment, duration=1.0, chunk_index=0, language="zh"
    )
    assert accepted_qwen.items == (TranscriptWord("你好", 0.25, 0.75, None),)

    whisper_model = SimpleNamespace(
        transcribe=lambda *_args, **_kwargs: (
            iter(
                [
                    SimpleNamespace(
                        text="hi",
                        words=[
                            SimpleNamespace(
                                word="hi",
                                start=np.float32(0.0),
                                end=np.float32(0.5),
                                probability=np.float32(0.75),
                            )
                        ],
                    )
                ]
            ),
            SimpleNamespace(language="en"),
        )
    )
    whisper = WhisperProvider(TranscribeOptions(language="en", model_path="model"))
    whisper_transcript = whisper.transcribe_one(
        whisper_model,
        np.zeros(16_000, dtype=np.float32),
        ChunkLayout(0, 0, 16_000, "audio_end", 1),
    )
    assert type(whisper_transcript.words[0].start) is float
    assert type(whisper_transcript.words[0].end) is float
    assert type(whisper_transcript.words[0].probability) is float
    accepted_whisper, _ = accept_provider_transcript(
        whisper_transcript.alignment, duration=1.0, chunk_index=0, language="en"
    )
    assert accepted_whisper.items == (TranscriptWord("hi", 0.0, 0.5, 0.75),)

    bad_qwen = qwen.parse_result(
        SimpleNamespace(
            text="好",
            time_stamps=SimpleNamespace(
                items=[SimpleNamespace(text="好", start_time=False, end_time="0.5")]
            ),
        ),
        ChunkLayout(0, 0, 16_000, "audio_end", 1),
        0.1,
    )
    assert bad_qwen.words[0].start is False
    assert bad_qwen.words[0].end == "0.5"


def test_whisper_prepare_logs_only_safe_model_configuration(
    workspace_tmp_path: Path, monkeypatch, installed_models
) -> None:
    faster_whisper = ModuleType("faster_whisper")
    faster_whisper.WhisperModel = lambda *_args, **_kwargs: object()
    monkeypatch.setitem(sys.modules, "faster_whisper", faster_whisper)
    provider = WhisperProvider(
        TranscribeOptions(
            language="en",
            model_path=str(installed_models / "faster-whisper-small"),
            device="cpu",
            compute_type="int8",
        )
    )
    log_path = workspace_tmp_path / "whisper-prepare.log"

    with isolated_logging_session(log_path):
        provider.prepare(
            {
                "policy": "whisper-cpu",
                "num_workers": 2,
                "cpu_threads": 3,
            }
        )

    log_text = log_path.read_text(encoding="utf-8")
    assert (
        f"provider=faster-whisper model={installed_models / 'faster-whisper-small'} device=cpu compute_type=int8 "
        "policy=whisper-cpu num_workers=2 cpu_threads=3"
    ) in log_text


def test_qwen_prepare_logs_only_safe_model_configuration(
    workspace_tmp_path: Path, monkeypatch, installed_models
) -> None:
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: True)
    setattr(torch, QWEN3_ASR_DTYPE, object())
    qwen_asr = ModuleType("qwen_asr")
    qwen_asr.Qwen3ASRModel = SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: object()
    )
    transformers = ModuleType("transformers")
    transformers.GenerationConfig = SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: object()
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "qwen_asr", qwen_asr)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    provider = Qwen3AsrProvider("zh")
    log_path = workspace_tmp_path / "qwen-prepare.log"

    with isolated_logging_session(log_path):
        provider.prepare({"policy": "qwen3-asr-cuda", "batch_size": 4})

    log_text = log_path.read_text(encoding="utf-8")
    assert "provider=qwen3-asr" in log_text
    assert f"device={QWEN3_ASR_DEVICE_MAP} compute_type={QWEN3_ASR_DTYPE}" in log_text
    assert "policy=qwen3-asr-cuda batch_size=4" in log_text


def test_qwen_acceptance_clamps_small_last_word_end_overrun() -> None:
    provider = Qwen3AsrProvider("en")
    result = SimpleNamespace(
        text="hello later",
        time_stamps=SimpleNamespace(
            items=[
                SimpleNamespace(text="hello", start_time=0.0, end_time=0.5),
                SimpleNamespace(text="later", start_time=0.5, end_time=1.1),
            ]
        ),
    )

    transcript = provider.parse_result(
        result, ChunkLayout(0, 0, 16_000, "audio_end", 1), 0.2
    )

    assert transcript.words[-1].end == 1.1
    accepted, report = accept_provider_transcript(
        transcript.alignment,
        duration=1.0,
        chunk_index=0,
        language="en",
        max_end_overrun_seconds=QWEN3_ASR_END_TIME_TOLERANCE_SECONDS,
    )
    assert accepted.items[-1].end == 1.0
    assert report == CleanupReport(clamped_items=1, first_start=0.5, last_end=1.1)


def test_qwen_sample_precision_end_survives_acceptance_and_segmentation() -> None:
    from scripts.asr.segmentation import build_sentence_segments

    duration = 102377 / 16000
    result = SimpleNamespace(
        text="么",
        time_stamps=SimpleNamespace(
            items=[SimpleNamespace(text="么", start_time=6.08, end_time=6.4)]
        ),
    )
    transcript = Qwen3AsrProvider("zh").parse_result(
        result, ChunkLayout(0, 0, 102377, "audio_end", 1), 0.2
    )
    accepted, report = accept_provider_transcript(
        transcript.alignment, duration=duration, chunk_index=0, language="zh"
    )
    assert accepted.items[0].end == duration
    assert report == CleanupReport(clamped_items=1, first_start=6.08, last_end=6.4)
    assert build_sentence_segments(accepted)[0]["end"] == duration


def test_qwen_provider_preserves_large_last_word_end_overrun_for_acceptance() -> None:
    provider = Qwen3AsrProvider("en")
    result = SimpleNamespace(
        text="hello",
        time_stamps=SimpleNamespace(
            items=[SimpleNamespace(text="hello", start_time=0.0, end_time=1.101)]
        ),
    )

    transcript = provider.parse_result(
        result, ChunkLayout(0, 0, 16_000, "audio_end", 1), 0.2
    )

    assert transcript.words[-1].end == 1.101


def test_transcribe_options_from_args_reads_model_path() -> None:
    options = TranscribeOptions.from_args(
        argparse.Namespace(language="en", model_path="custom-whisper")
    )

    assert options.model_path == "custom-whisper"


def test_whisper_policy_logs_retry_traceback_then_succeeds(
    workspace_tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr("scripts.asr.execution.whisper_cpu.os.cpu_count", lambda: 4)
    policy = WhisperCpuPolicy(TranscribeOptions(num_workers=1, cpu_threads=1))
    layout = ChunkLayout(0, 0, 16_000, "audio_end", 1)
    audio = NormalizedAudio(np.zeros(16_000, dtype=np.float32))
    provider = SimpleNamespace(name="whisper", prepare=lambda identity: object())
    calls = []

    def transcribe_one(*_args):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("once")
        return "ok"

    provider.transcribe_one = transcribe_one
    cached = []
    log_path = workspace_tmp_path / "whisper-retry.log"
    with isolated_logging_session(log_path):
        failures = policy.execute(
            provider,
            audio,
            [layout],
            {"num_workers": 1, "cpu_threads": 1},
            cached.append,
        )

    assert failures == {}
    assert calls == [1, 1]
    assert cached == ["ok"]
    log_text = log_path.read_text(encoding="utf-8")
    assert (
        "provider=whisper policy=whisper-cpu chunk=chunk_000 attempt=1/2 action=retry"
    ) in log_text
    assert "Traceback (most recent call last)" in log_text
    assert "RuntimeError: once" in log_text


def test_whisper_policy_shares_one_prepared_model_across_workers(monkeypatch) -> None:
    monkeypatch.setattr("scripts.asr.execution.whisper_cpu.os.cpu_count", lambda: 4)
    policy = WhisperCpuPolicy(TranscribeOptions(num_workers=2, cpu_threads=1))
    audio = NormalizedAudio(np.zeros(32_000, dtype=np.float32))
    layouts = [
        ChunkLayout(0, 0, 16_000, "audio", 1),
        ChunkLayout(1, 16_000, 32_000, "audio_end", 1),
    ]
    model = object()
    provider = SimpleNamespace(name="whisper", prepare=lambda _identity: model)
    barrier = threading.Barrier(2)
    seen_models = []

    def transcribe_one(prepared, _samples, _layout):
        seen_models.append(prepared)
        barrier.wait(timeout=2)
        return "ok"

    provider.transcribe_one = transcribe_one
    cached = []
    failures = policy.execute(
        provider,
        audio,
        layouts,
        {"num_workers": 2, "cpu_threads": 1},
        cached.append,
    )

    assert failures == {}
    assert seen_models == [model, model]
    assert cached == ["ok", "ok"]


def test_execution_policies_accept_caller_prepared_models() -> None:
    audio = NormalizedAudio(np.zeros(16_000, dtype=np.float32))
    layout = ChunkLayout(0, 0, 16_000, "audio_end", 1)
    prepared = object()
    seen: list[object] = []
    provider = SimpleNamespace(
        name="test",
        prepare=lambda _identity: pytest.fail("prepare must not be called"),
        transcribe_one=lambda model, *_args: seen.append(model) or "one",
        transcribe_batch=lambda model, _items: seen.append(model) or ["batch"],
    )

    whisper_failures = WhisperCpuPolicy(
        TranscribeOptions(num_workers=1, cpu_threads=1)
    ).execute(
        provider,
        audio,
        [layout],
        {"num_workers": 1, "cpu_threads": 1},
        lambda _result: None,
        prepared_model=prepared,
    )
    qwen_failures = Qwen3AsrCudaPolicy().execute(
        provider,
        audio,
        [layout],
        {"batch_size": 1},
        lambda _result: None,
        prepared_model=prepared,
    )

    assert whisper_failures == {}
    assert qwen_failures == {}
    assert seen == [prepared, prepared]


def test_whisper_policy_returns_final_exception_and_logs_second_traceback(
    workspace_tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr("scripts.asr.execution.whisper_cpu.os.cpu_count", lambda: 4)
    policy = WhisperCpuPolicy(TranscribeOptions(num_workers=1, cpu_threads=1))
    layout = ChunkLayout(0, 0, 16_000, "audio_end", 1)
    audio = NormalizedAudio(np.zeros(16_000, dtype=np.float32))
    provider = SimpleNamespace(
        name="whisper",
        prepare=lambda identity: object(),
        transcribe_one=lambda *_args: (_ for _ in ()).throw(RuntimeError("permanent")),
    )
    log_path = workspace_tmp_path / "whisper-failure.log"

    with isolated_logging_session(log_path):
        failures = policy.execute(
            provider,
            audio,
            [layout],
            {"num_workers": 1, "cpu_threads": 1},
            lambda _transcript: None,
        )

    failure = failures["chunk_000"]
    assert isinstance(failure, RuntimeError)
    assert str(failure) == "permanent"
    log_text = log_path.read_text(encoding="utf-8")
    assert "attempt=1/2 action=retry" in log_text
    assert "attempt=2/2 action=fail" in log_text
    assert log_text.count("Traceback (most recent call last)") == 2


def test_qwen_policy_logs_batch_and_isolated_failure_tracebacks(
    workspace_tmp_path,
) -> None:
    policy = Qwen3AsrCudaPolicy()
    layouts = [
        ChunkLayout(0, 0, 1, "silence", 0),
        ChunkLayout(1, 1, 2, "audio_end", 0),
    ]
    audio = NormalizedAudio(np.zeros(2, dtype=np.float32))
    provider = SimpleNamespace(name="qwen3-asr", prepare=lambda identity: object())
    provider.transcribe_batch = lambda *_args: (_ for _ in ()).throw(
        RuntimeError("batch")
    )

    def one(_model, _samples, layout):
        if layout.index == 1:
            raise RuntimeError("bad")
        return SimpleNamespace(chunk_index=layout.index)

    provider.transcribe_one = one
    cached = []
    log_path = workspace_tmp_path / "qwen-failure.log"
    with isolated_logging_session(log_path):
        failures = policy.execute(
            provider,
            audio,
            layouts,
            {"batch_size": 2},
            cached.append,
        )

    assert [item.chunk_index for item in cached] == [0]
    assert isinstance(failures["chunk_001"], RuntimeError)
    assert str(failures["chunk_001"]) == "bad"
    log_text = log_path.read_text(encoding="utf-8")
    assert (
        "provider=qwen3-asr policy=qwen3-asr-cuda batch=1 "
        "chunks=chunk_000..chunk_001 attempt=batch action=isolate"
    ) in log_text
    assert (
        "provider=qwen3-asr policy=qwen3-asr-cuda batch=1 "
        "chunk=chunk_001 attempt=isolation action=fail"
    ) in log_text
    assert "RuntimeError: batch" in log_text
    assert "RuntimeError: bad" in log_text
    assert log_text.count("Traceback (most recent call last)") == 2


@pytest.mark.parametrize(
    ("duration", "outcome"),
    [
        (86.24, "recovered"),
        (86.24, "subchunk_overrun"),
        (86.24, "bad_subchunk"),
        (86.24, "empty_subchunks"),
        (35.75, "no_split"),
        (29.0, "too_short"),
        (35.75, "zero_only_overrun"),
    ],
)
def test_qwen_retries_boundary_failure_using_local_silence_splits(
    monkeypatch, caplog, duration, outcome
):
    start = SAMPLE_RATE
    end = start + round(duration * SAMPLE_RATE)
    parent = ChunkLayout(7, start, end, "audio_end", end - start)
    audio = NormalizedAudio(np.zeros(end, dtype=np.float32))
    policy = Qwen3AsrCudaPolicy()
    identity = policy.execution_identity(audio.sample_count)
    retry_settings = identity["silence_split_retry"]
    assert retry_settings["overrun_trigger_seconds"] == 0.1
    assert retry_settings["fallback_to_reconcile"] is True
    checked_thresholds = []
    midpoint = parent.sample_count // 2
    isolated_layouts = []

    def detect_speech(clip, parameters):
        assert clip.sample_count == parent.sample_count
        threshold = parameters.min_silence_duration_ms
        checked_thresholds.append(threshold)
        if outcome != "no_split" and threshold <= 120:
            return [
                (0, midpoint - SAMPLE_RATE),
                (midpoint + SAMPLE_RATE, clip.sample_count),
            ]
        return [(0, clip.sample_count)]

    monkeypatch.setattr(
        "scripts.asr.execution.qwen3_asr_cuda.detect_speech_samples", detect_speech
    )

    def transcribe(_model, samples, layout):
        assert samples.size == layout.sample_count
        if layout == parent:
            words = [TranscriptWord("词", 0, 1.0)]
            if outcome != "zero_only_overrun":
                words.append(TranscriptWord("可", 87.88, 90.95))
            words.append(TranscriptWord("hearts", 101.36, 101.36))
        else:
            sub_duration = layout.sample_count / SAMPLE_RATE
            bounds = (0.0, 1.0)
            if outcome == "empty_subchunks":
                bounds = (sub_duration + 1, sub_duration + 2)
            elif layout.index == 1:
                if outcome == "bad_subchunk":
                    bounds = (0.0, float("nan"))
                elif outcome == "subchunk_overrun":
                    bounds = (0.0, sub_duration + 1)
            words = [TranscriptWord("重", *bounds)]
        return ChunkTranscript(
            layout.index,
            layout.start_sample,
            layout.end_sample,
            "".join(word.text for word in words),
            tuple(words),
            {},
            0.1,
        )

    def cache(transcript):
        accepted, report = accept_provider_transcript(
            transcript.alignment,
            duration=duration,
            chunk_index=parent.index,
            language="zh",
            max_end_overrun_seconds=retry_settings["overrun_trigger_seconds"],
        )
        cached.append((transcript, accepted, transcript.cleanup_report.combine(report)))

    def isolate(model, samples, layout):
        isolated_layouts.append(layout)
        return transcribe(model, samples, layout)

    model = object()
    provider = SimpleNamespace(
        name="qwen3-asr",
        language="zh",
        transcribe_one=isolate,
        transcribe_batch=lambda model, pairs: [
            transcribe(model, *pair) for pair in pairs
        ],
    )
    cached = []
    with caplog.at_level("INFO"):
        failures = policy.execute(
            provider, audio, [parent], identity, cache, prepared_model=model
        )

    assert not failures
    [(transcript, accepted, report)] = cached
    assert (transcript.chunk_index, transcript.start_sample, transcript.end_sample) == (
        7,
        start,
        end,
    )
    if outcome == "zero_only_overrun":
        assert not isolated_layouts
        assert "action=silence_split" not in caplog.text
        assert accepted.text == "词"
        assert report.dropped_out_of_bounds_items == 1
    elif outcome in {"no_split", "too_short", "bad_subchunk"}:
        assert "action=silence_split" in caplog.text
        assert "action=fallback_reconcile" in caplog.text
        assert accepted.text == "词"
        assert report == CleanupReport(
            dropped_out_of_bounds_items=2, first_start=87.88, last_end=101.36
        )
        if outcome == "no_split":
            assert checked_thresholds == [300, 240, 180, 120, 60]
        elif outcome == "too_short":
            assert not checked_thresholds
        else:
            assert "invalid provider timestamp item" in caplog.text
    else:
        assert checked_thresholds == [300, 240, 180, 120]
        assert "status=succeeded" in caplog.text
        assert "action=fallback_reconcile" not in caplog.text
        if outcome == "empty_subchunks":
            assert accepted == AlignedTranscript("", ())
            assert report.dropped_out_of_bounds_items == 2
        else:
            split = midpoint / SAMPLE_RATE
            assert accepted.text == "重 重"
            assert [(word.start, word.end) for word in accepted.items] == [
                (0, 1),
                (split, duration if outcome == "subchunk_overrun" else split + 1),
            ]
            if outcome == "subchunk_overrun":
                assert report == CleanupReport(
                    clamped_items=1,
                    first_start=split,
                    last_end=pytest.approx(duration + 1),
                )
            else:
                assert report == CleanupReport()
