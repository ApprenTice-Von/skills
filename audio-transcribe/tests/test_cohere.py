import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.asr.alignment import AlignmentContractError, validate_alignment
from scripts.asr.cohere import CohereRuntime, execution_policy
from scripts.asr.decode import decode_audio


def test_decode_preserves_samples(tmp_path):
    path = tmp_path / "输入.wav"
    pcm = np.arange(-32000, 32001, dtype=np.int16)
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", ""))
        output.writeframes(pcm.tobytes())
    np.testing.assert_array_equal(decode_audio(path), pcm.astype(np.float32) / 32768.0)


@pytest.mark.parametrize(
    ("compact", "word", "expected"),
    [(True, "你好", "你好你好"), (False, "hello", "hello hello")],
)
def test_native_batch_offsets_and_silence(monkeypatch, compact, word, expected):
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(manual_seed=lambda _: None)
    )
    model = object.__new__(CohereRuntime)
    model.config = execution_policy("cohere-nano", batch_size=2)
    model._compact_script = lambda _: compact
    model.split = lambda _: [range(16001), range(16002), range(16000)]
    row = dict(
        text=word,
        alignment_error=None,
        unaligned_words=[],
        chunks=[dict(text=word, timestamp=(0.0, 0.5))],
    )
    empty = dict(text="", chunks=[], alignment_error=None, unaligned_words=[])
    batches = iter([[row, empty], [row]])
    model.infer = lambda _: next(batches)
    result = model.transcribe(None)
    assert result.text == expected
    assert result.items[-1].start == 32003 / 16000
    validate_alignment(result, 3.1)


def test_revision_guard_rejects_unrelated_source(monkeypatch):
    import json

    from scripts.asr import cohere

    for url, expected in [
        (
            f"https://github.com/huggingface/transformers/archive/{cohere.COMMIT}.zip",
            True,
        ),
        (f"https://example.org/{cohere.COMMIT}.zip", False),
    ]:
        package = SimpleNamespace(read_text=lambda _, url=url: json.dumps({"url": url}))
        monkeypatch.setattr(cohere, "distribution", lambda _, package=package: package)
        assert cohere.pinned_transformers() is expected


@pytest.mark.parametrize("key", ["batch_size", "cpu_threads"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_execution_policy(key, value):
    with pytest.raises(ValueError, match=key):
        execution_policy("cohere", **{key: value})


def _row(text, **changes):
    row = dict(
        text=text,
        alignment_error=None,
        unaligned_words=[],
        chunks=[dict(text=text, timestamp=(0.0, 0.1))] if text else [],
    )
    row.update(changes)
    return row


@pytest.fixture(params=["cohere", "cohere-nano"])
def retry_runtime(monkeypatch, request):
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(manual_seed=lambda _: None)
    )
    model = object.__new__(CohereRuntime)
    model.config = execution_policy(request.param)
    model._compact_script = lambda _: True
    model.split = lambda samples: [samples]
    return model


@pytest.mark.parametrize(
    "bad",
    [
        _row("坏\ufffd"),
        _row("甲", alignment_error="CTC"),
        _row("甲", unaligned_words=["甲"]),
        _row("甲", chunks=[]),
        _row("空姐," * 10, no_eos=True),
        _row("," * 80, no_eos=True),
    ],
)
def test_retry_only_bad_chunk_with_sample_offsets(retry_runtime, bad):
    from scripts.asr.cohere import TranscriptionTrace

    model = retry_runtime
    audio = np.ones(48001, dtype=np.float32)
    audio[16000 + 8000 - 640 : 16000 + 8000 + 640] = 0
    model.split = lambda a: [a[:16000], a[16000:32000], a[32000:]]
    calls = []

    def infer(parts):
        calls.append(parts)
        return (
            [_row("前"), bad, _row("后")]
            if len(calls) == 1
            else [_row("甲"), _row("乙")]
        )

    model.infer = infer
    trace = TranscriptionTrace()
    result = model.transcribe(audio, diagnostic_trace=trace)
    assert [len(batch) for batch in calls] == [3, 2]
    np.testing.assert_array_equal(np.concatenate(calls[1]), audio[16000:32000])
    assert result.text == "前甲乙后"
    assert [w.start for w in result.items] == [0, 1, 1.5, 2]
    assert trace.chunk_end_samples == [16000, 24000, 32000, 48001]
    assert trace.batch_count == 2 and trace.alignment_errors == 0
    validate_alignment(result, len(audio) / 16000)


@pytest.mark.parametrize(
    "retry,expected",
    [
        ([_row("甲"), _row("坏\ufffd")], "第 2 个子片"),
        ([_row(""), _row("")], "没有可用的时间戳"),
        ([_row("甲", chunks=[]), _row("乙")], "文字与时间戳不匹配"),
        (
            [
                _row("甲", alignment_error="18 frames are too few for 68 CTC labels"),
                _row("乙"),
            ],
            "音频帧数不足",
        ),
        (
            [
                _row("甲", alignment_error="Infeasible word boundary placement"),
                _row("乙"),
            ],
            "时间边界",
        ),
    ],
)
def test_retry_exhausted_is_not_silence(retry_runtime, retry, expected):
    model = retry_runtime
    model.config["batch_size"] = 1
    model.split = lambda a: [a[:16000], a[16000:]]
    responses = iter([_row("前"), _row("坏\ufffd"), *retry])

    def infer(parts):
        assert len(parts) == 1
        return [next(responses)]

    model.infer = infer
    with pytest.raises(
        AlignmentContractError,
        match=rf"第 2 片.*1\.00.*2\.00.*U\+FFFD.*拆分重试后.*{expected}",
    ):
        model.transcribe(np.ones(32000))
    assert next(responses, None) is None


def test_short_failure_and_unrelated_errors(retry_runtime):
    model = retry_runtime
    model.infer = lambda parts: [_row("坏\ufffd")]
    with pytest.raises(AlignmentContractError, match="过短"):
        model.transcribe(np.ones(500))

    def infer(parts):
        if len(parts) == 2:
            raise RuntimeError("CUDA error: device-side assert triggered")
        return [_row("坏\ufffd")]

    model.infer = infer
    with pytest.raises(RuntimeError, match="^CUDA error"):
        model.transcribe(np.ones(16000))


def test_retry_requires_both_loop_and_missing_eos(retry_runtime):
    model = retry_runtime
    model.split = lambda a: [a[:16000], a[16000:]]
    model.infer = lambda parts: [
        _row("哈哈" * 10, no_eos=False),
        _row("普通文字", no_eos=True),
    ]
    assert model.transcribe(np.ones(32000)).text == "哈哈" * 10 + "普通文字"


@pytest.mark.parametrize("provider", ["cohere", "cohere-nano"])
def test_retry_policy_matches_benchmark_and_changes_result_identity(provider):
    from benchmark.cohere import Cohere
    from scripts.pipeline import _canonical_request, canonical_sha256

    request = _canonical_request(provider, 4, {}, batch_size=16)
    before = canonical_sha256(request)
    policy = request["execution_policy"].pop("chunk_retry")
    assert before != canonical_sha256(request)
    assert policy == Cohere(provider).config["chunk_retry"]
    assert policy == execution_policy("cohere")["chunk_retry"]


def test_benchmark_records_unresolved_retry(retry_runtime):
    from scripts.asr.cohere import TranscriptionTrace

    model = retry_runtime
    model.infer = lambda parts: [_row("坏\ufffd") for _ in parts]
    trace = TranscriptionTrace()
    model.transcribe(np.ones(16000), diagnostic_trace=trace)
    assert trace.batch_count == 2
    assert trace.chunk_end_samples[-1] == 16000
    assert trace.alignment_errors == 1


def test_infer_checks_each_sequence_for_eos(retry_runtime, monkeypatch):
    from contextlib import nullcontext

    class Inputs(dict):
        def to(self, *args, **kwargs):
            return self

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext)
    )
    model = retry_runtime
    ids = np.array([[1, 2, 3, 0], [1, 2, 2, 2]])
    model.processor = SimpleNamespace(
        apply_transcription_request=lambda *a, **kw: Inputs(
            audio_chunk_index=[0, 1], attention_mask=None
        ),
        decode=lambda *a, **kw: ["哈" * 10] * 2,
        align_word_timestamps=lambda texts, *a, **kw: [_row(s) for s in texts],
    )
    model.model = SimpleNamespace(
        dtype=None,
        generation_config=SimpleNamespace(eos_token_id=3),
        generate=lambda **kw: SimpleNamespace(sequences=ids, alignment_logits={}),
    )
    rows = model.infer([np.ones(16000)] * 2)
    assert [row["no_eos"] for row in rows] == [False, True]
