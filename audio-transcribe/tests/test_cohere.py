import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.asr.alignment import AlignmentContractError, validate_alignment
from scripts.asr.cohere import CohereRuntime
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
    model.config = {"batch_size": 2, "seed": 0}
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
    model.infer = lambda _: [dict(row, unaligned_words=[word]), row]
    with pytest.raises(AlignmentContractError):
        model.transcribe(None)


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
    from scripts.asr.cohere import execution_policy

    with pytest.raises(ValueError, match=key):
        execution_policy("cohere", **{key: value})
