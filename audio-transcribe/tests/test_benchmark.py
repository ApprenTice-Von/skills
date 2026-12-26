from __future__ import annotations

import argparse
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark import runner as benchmark
from benchmark.metrics import (
    COMPARISON_POLICY,
    compare_reference,
    edit_distance,
    normalize_text,
    punctuation_count,
)
from benchmark.prepare_audio import safe_cut
from benchmark.report import summarize
from benchmark.runner import build_matrix

pytestmark = pytest.mark.usefixtures("installed_models")


def test_metrics_apply_nfkc_before_tokenization_and_punctuation_count() -> None:
    assert normalize_text("㍿，", "zh") == list("株式会社")
    assert normalize_text("ＡＢＣ", "en") == ["abc"]
    assert punctuation_count("…") == 3


@pytest.mark.parametrize("module", ["benchmark", "benchmark.prepare_audio"])
def test_benchmark_module_help(module: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_detect_speech_samples_reads_faster_whisper_timestamps(monkeypatch) -> None:
    from benchmark.prepare_audio import detect_speech_samples

    vad = SimpleNamespace(
        VadOptions=SimpleNamespace,
        get_speech_timestamps=lambda *_args, **_kwargs: [{"start": 10, "end": 20}],
    )
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", vad)
    monkeypatch.setattr("benchmark.prepare_audio.decode_audio", lambda _: [0] * 32)
    assert detect_speech_samples(Path("sample.wav")) == [(10, 20)]


def test_safe_cut_uses_target_in_silence_and_speech_end_in_speech() -> None:
    intervals = [(100, 200), (300, 400)]

    assert safe_cut(250, intervals, 500) == 250
    assert safe_cut(150, intervals, 500) == 200
    assert safe_cut(200, intervals, 500) == 200
    with pytest.raises(ValueError, match="lookahead"):
        safe_cut(350, intervals, 375)


def test_default_matrix_and_explicit_lengths() -> None:
    defaults = benchmark.resolve_config(benchmark.parse_args([]))
    assert defaults == {
        "providers": ["cohere", "cohere-nano"],
        "languages": ["zh", "en"],
        "minutes": [4, 16, 64],
        "repetitions": 1,
    }
    assert build_matrix(**defaults) == build_matrix()
    matrix = build_matrix()
    assert len(matrix) == 12
    for unsupported in ("8", "32", "5"):
        with pytest.raises(SystemExit):
            benchmark.parse_args(["--minutes", unsupported])
        with pytest.raises(ValueError, match="minutes"):
            build_matrix(minutes=[int(unsupported)])
    custom = benchmark.resolve_config(
        benchmark.parse_args(
            ["--minutes", "16", "--minutes", "64", "--repetitions", "3"]
        )
    )
    assert custom["minutes"] == [16, 64]
    assert custom["repetitions"] == 3
    assert benchmark.resolve_config(benchmark.parse_args([]), custom) == custom


def test_matrix_keeps_repetitions() -> None:
    matrix = build_matrix(["cohere"], ["zh"], [4], repetitions=3)
    assert [item["repetition"] for item in matrix] == [1, 2, 3]


def test_each_provider_warms_in_process_and_records_wall_time_and_rtf(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[tuple[str, str]] = []
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    wav_path = data_dir / "zh-4min.wav"
    with wave.open(str(wav_path), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * 32_000)  # 2.0 seconds

    class FakeCohere:
        def __init__(self, provider: str, **_options: object) -> None:
            self.provider = provider
            self.gpu = False
            self.config = {"batch_size": 8, "cpu_threads": 4}

        def prepare(self) -> None:
            events.append((self.provider, "prepare"))

        def transcribe(self, path: Path) -> dict[str, object]:
            events.append((self.provider, "transcribe"))
            return {
                "status": "succeeded",
                "text": "参考",
                "transcript_acceptance": "accepted",
                "provider_stage_seconds": 0.4,
            }

    ticks = iter([10.0, 10.5, 20.0, 21.0, 30.0, 30.2, 40.0, 40.5])
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(benchmark, "Cohere", FakeCohere)
    monkeypatch.setattr(
        benchmark,
        "load_reference_manifest",
        lambda _path: {"manifest_sha256": "0" * 64},
    )
    monkeypatch.setattr(
        benchmark,
        "load_reference_samples",
        lambda *_args, **_kwargs: {
            ("zh", 4): {
                "language": "zh",
                "minutes": 4,
                "text": "参考",
                "units": ["参", "考"],
                "audio_sha256": "1" * 64,
                "reference_sha256": benchmark.unit_digest(["参", "考"]),
            }
        },
    )
    monkeypatch.setattr(
        benchmark,
        "environment",
        lambda: {"platform": "test", "python": "3.12", "commit": None},
    )
    monkeypatch.setattr(benchmark, "DATA_DIR", data_dir)
    args = argparse.Namespace(
        report=tmp_path / "report.json",
        provider=["cohere", "cohere-nano"],
        language=["zh"],
        minutes=[4],
        repetitions=1,
    )

    report = benchmark.run_benchmark(args)
    output = capsys.readouterr().out
    assert "[1/2] cohere" in output and "[2/2] cohere-nano" in output
    assert "RTF 0.500" in output and "CER" in output
    assert events == [
        ("cohere", "prepare"),
        ("cohere", "transcribe"),
        ("cohere", "transcribe"),
        ("cohere-nano", "prepare"),
        ("cohere-nano", "transcribe"),
        ("cohere-nano", "transcribe"),
    ]
    assert report["runs"][0]["audio_seconds"] == 2.0
    assert report["runs"][0]["wall_seconds"] == pytest.approx(1.0)
    assert report["runs"][0]["rtf"] == pytest.approx(0.5)
    assert report["runs"][1]["wall_seconds"] == pytest.approx(0.5)
    assert report["runs"][1]["rtf"] == pytest.approx(0.25)


def test_linear_memory_distance_and_language_normalization() -> None:
    assert edit_distance(list("kitten"), list("sitting")) == 3
    assert compare_reference("你 好", "你好", "zh")["error_rate"] == 0
    assert compare_reference("Hello, WORLD!", "hello world", "en")["error_rate"] == 0
    comparison = compare_reference("Ａ，臺灣！", "A 臺灣", "zh")
    assert comparison["error_rate"] == 0
    assert comparison["hypothesis_punctuation"] == 2
    assert comparison["reference_punctuation"] == 0


def test_edit_distance_matches_naive_dp_across_edge_and_long_sequences() -> None:
    import random

    def naive_dp(left: list[object], right: list[object]) -> int:
        previous = list(range(len(right) + 1))
        for row, left_item in enumerate(left, 1):
            current = [row]
            for col, right_item in enumerate(right, 1):
                current.append(
                    min(
                        current[-1] + 1,
                        previous[col] + 1,
                        previous[col - 1] + (left_item != right_item),
                    )
                )
            previous = current
        return previous[-1]

    cases: list[tuple[list[object], list[object]]] = [
        ([], []),
        ([], ["a", "b", "c"]),
        (["a", "b", "c"], []),
        (["a"], ["a"]),
        (["a"], ["b"]),
        (["a"] * 10, ["a"] * 4),
        (["a", "b"] * 5, ["b", "a"] * 5),
        (["hello", "world", "hello"], ["world", "hello", "there"]),
        ([1, 2, 3, 2, 1], [2, 3, 4, 1]),
        (["甲", "乙", "丙", "丁"] * 20, ["甲", "丙", "丁", "戊"] * 18),
    ]
    rng = random.Random(20261204)
    alphabet = ["a", "b", "c", "d", "甲", "乙"]
    for _ in range(80):
        left = [rng.choice(alphabet) for _ in range(rng.randint(0, 75))]
        right = [rng.choice(alphabet) for _ in range(rng.randint(0, 75))]
        cases.append((left, right))

    for left, right in cases:
        expected = naive_dp(left, right)
        assert edit_distance(left, right) == expected
        assert edit_distance(right, left) == expected

    long_left = [f"w{i % 13}" for i in range(180)]
    long_right = [f"w{(i + (1 if i % 7 == 0 else 0)) % 13}" for i in range(172)]
    assert edit_distance(long_left, long_right) == naive_dp(long_left, long_right)


def test_reference_comparison_uses_reference_denominator_and_symmetric_t2s() -> None:
    comparison = compare_reference("甲乙丙", "甲乙", "zh")

    assert comparison["edit_distance"] == 1
    assert comparison["reference_units"] == 2
    assert comparison["error_rate"] == 0.5
    assert compare_reference("臺灣", "台湾", "zh")["error_rate"] == 1
    assert compare_reference("台湾", "臺灣", "zh")["error_rate"] == 1
    english = compare_reference("It's O’Brien", "IT'S O’Brien", "en")
    assert english["error_rate"] == 0
    assert english["reference_units"] == 2
    with pytest.raises(ValueError, match="empty"):
        compare_reference("anything", "...", "en")


@pytest.mark.parametrize("count", [1, 3])
def test_summary_reports_success_count_and_median_for_repeats(count: int) -> None:
    runs = []
    for repetition, text in enumerate(["甲", "乙", "丙。"][:count], 1):
        runs.append(
            {
                "status": "succeeded",
                "provider": "cohere",
                "language": "zh",
                "minutes": 4,
                "repetition": repetition,
                "text": text,
                "wall_seconds": float(repetition),
                "rtf": 0.1,
                "provider_stage_seconds": 0.5,
                "reference_comparison": compare_reference(text, "甲", "zh"),
            }
        )

    markdown = summarize(
        {
            "comparison_policy": COMPARISON_POLICY,
            "reference_set": {"manifest_sha256": "0" * 64, "samples": []},
            "environment": {"platform": "Windows", "python": "3.12", "commit": "abc"},
            "runs": runs,
        }
    )

    if count == 1:
        assert "median" not in markdown.lower()
        assert "| zh | 4 | 1 | 1.000s |" in markdown
        assert "0.000%" in markdown
    else:
        assert "| zh | 4 | 3 (median) | 2.000s |" in markdown
        assert "100.000%" in markdown
    assert "Reference CER/WER" in markdown
    assert "Punctuation (hypothesis/reference)" in markdown
    assert "## Environment" in markdown


def test_summary_rejects_success_without_reference_comparison() -> None:
    report = {
        "reference_set": {"manifest_sha256": "0" * 64, "samples": []},
        "runs": [
            {
                "status": "succeeded",
                "provider": "cohere",
                "language": "en",
                "minutes": 4,
            }
        ],
    }
    with pytest.raises(ValueError, match="reference comparison"):
        summarize(report)


@pytest.mark.parametrize("cores", [2, 6, 32])
def test_cohere_matrix_and_configuration(monkeypatch, cores):
    monkeypatch.setattr("os.cpu_count", lambda: cores)
    from benchmark.cohere import Cohere

    config = benchmark.resolve_config(
        benchmark.parse_args(["--provider", "cohere", "--provider", "cohere-nano"])
    )
    assert len(build_matrix(**config)) == 12
    for provider in config["providers"]:
        loading = Cohere(provider).config
        assert loading["cpu_threads"] == min(cores, 4 if provider == "cohere" else 24)
        assert loading["batch_size"] == (16 if provider == "cohere" else 8)
        assert loading["seed"] == 0
        assert loading["language"] == "auto"


def test_cohere_batches_and_offsets(monkeypatch, tmp_path):
    import numpy as np

    from benchmark.cohere import Cohere
    from scripts.asr.cohere import CohereRuntime

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(manual_seed=lambda _: None, __version__="test"),
    )
    audio = np.zeros(64001, dtype=np.float32)
    monkeypatch.setattr("benchmark.cohere.decode_audio", lambda _: audio)
    parts = np.array_split(audio, 5)
    model = Cohere("cohere-nano", batch_size=4)
    model.runtime = object.__new__(CohereRuntime)
    model.runtime.config = model.config
    model.runtime.split = lambda samples: parts
    model.runtime._compact_script = lambda text: False
    sizes = []

    def infer(batch):
        sizes.append(len(batch))
        return [
            dict(
                text="one",
                alignment_error=None,
                unaligned_words=[],
                chunks=[dict(text="one", timestamp=[0.1, 0.3])],
            )
            for _ in batch
        ]

    monkeypatch.setattr(model.runtime, "infer", infer)
    result = model.transcribe(tmp_path / "sample.wav")
    assert sizes == [4, 1]
    assert result["batch_count"] == 2
    assert result["transcript_acceptance"] == "accepted"
    assert result["text"] == "one one one one one"
    assert result["invalid_timestamps"] == 0
    assert result["chunk_end_samples"][-1] == len(audio)
    assert result["chunk_speech_bounds_seconds"][1][0] == pytest.approx(
        len(parts[0]) / 16000 + 0.1
    )

    model.runtime._compact_script = lambda text: True
    row = dict(
        text="你好",
        alignment_error=None,
        unaligned_words=[],
        chunks=[dict(text="你好", timestamp=(0.1, 0.3))],
    )
    empty = dict(text="", alignment_error=None, unaligned_words=[], chunks=[])
    model.runtime.split = lambda samples: [
        audio[:16000],
        audio[16000:32000],
        audio[32000:],
    ]
    model.runtime.infer = lambda batch: [row, empty, row]
    result = model.transcribe(tmp_path / "sample.wav")
    assert result["text"] == model.runtime.transcribe(audio).text == "你好你好"
    assert result["chunk_speech_bounds_seconds"][1] == [None, None]
    assert result["transcript_acceptance"] == "accepted"

    for failure in (
        dict(alignment_error=True),
        dict(unaligned_words=["你"]),
        dict(chunks=[]),
    ):
        model.runtime.infer = lambda batch, failure=failure: [
            dict(row, **failure),
            empty,
            row,
        ][: len(batch)]
        result = model.transcribe(tmp_path / "sample.wav")
        assert result["status"] == "succeeded"
        assert result["batch_count"] == 2
        assert result["chunk_end_samples"] == [6400, 16000, 32000, 64001]
        assert result["alignment_errors"] == 1
        assert result["text"] == "你好你好"
        assert result["transcript_acceptance"] == "alignment_error"
    model.runtime.infer = lambda batch: [empty] * len(batch)
    assert (
        model.transcribe(tmp_path / "sample.wav")["transcript_acceptance"]
        == "no_speech"
    )
