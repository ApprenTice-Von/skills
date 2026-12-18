from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark import runner as benchmark
from benchmark import worker as benchmark_worker
from benchmark.metrics import (
    COMPARISON_POLICY,
    compare_reference,
    compare_text,
    edit_distance,
)
from benchmark.prepare_audio import safe_cut
from benchmark.report import summarize
from benchmark.runner import build_matrix
from benchmark.worker import worker

pytestmark = pytest.mark.usefixtures("installed_models")


def test_prepare_audio_module_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "benchmark.prepare_audio", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module", ["benchmark", "benchmark.worker"])
def test_benchmark_module_help(module: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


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
        "providers": ["faster-whisper", "qwen3-asr"],
        "languages": ["zh", "en"],
        "minutes": [4, 16, 64],
        "modes": ["project-slicing", "provider-native"],
        "repetitions": 1,
    }
    assert build_matrix(**defaults) == build_matrix()
    assert len(build_matrix()) == 24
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


def test_matrix_alternates_modes_and_keeps_repetitions() -> None:
    matrix = build_matrix(["faster-whisper"], ["zh"], [4], repetitions=3)

    assert [(item["repetition"], item["mode"]) for item in matrix] == [
        (1, "project-slicing"),
        (1, "provider-native"),
        (2, "provider-native"),
        (2, "project-slicing"),
        (3, "project-slicing"),
        (3, "provider-native"),
    ]


def test_worker_directories_do_not_reuse_prior_workspaces(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(benchmark_worker, "TMP_DIR", tmp_path)

    first = benchmark_worker.fresh_worker_directory("same-run")
    second = benchmark_worker.fresh_worker_directory("same-run")

    assert first.parent == tmp_path
    assert second.parent == tmp_path
    assert first != second


def test_native_whisper_uses_one_worker_and_entire_cpu_budget_for_long_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.asr.execution import WhisperCpuPolicy
    from scripts.runtime_options import TranscribeOptions

    monkeypatch.setattr("scripts.asr.execution.whisper_cpu.os.cpu_count", lambda: 8)
    sample_count = 16_000 * 8 * 60
    expected_project = WhisperCpuPolicy(
        TranscribeOptions(language="zh")
    ).execution_identity(sample_count)

    _adapter, _policy, project, project_configuration = (
        benchmark_worker.provider_runtime(
            "faster-whisper", "zh", sample_count, "project-slicing"
        )
    )
    _adapter, _policy, native, native_configuration = benchmark_worker.provider_runtime(
        "faster-whisper", "zh", sample_count, "provider-native"
    )

    assert project == expected_project
    assert project_configuration["num_workers"] == project["num_workers"]
    assert project_configuration["cpu_threads"] == project["cpu_threads"]
    assert native["cpu_budget"] == project["cpu_budget"] == 6
    assert native["num_workers"] == native_configuration["num_workers"] == 1
    assert native["cpu_threads"] == native_configuration["cpu_threads"] == 6


def test_gpu_identity_is_sorted_and_uses_total_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        benchmark.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            stdout="1, GPU B, 24576\n0, GPU A, 8192"
        ),
    )

    assert benchmark._gpus() == [
        {"index": 0, "name": "GPU A", "memory_total_bytes": 8192 * 1024**2},
        {"index": 1, "name": "GPU B", "memory_total_bytes": 24576 * 1024**2},
    ]


def test_gpu_identity_is_empty_without_nvidia_smi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(*_args, **_kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(benchmark.subprocess, "run", missing)

    assert benchmark._gpus() == []


def test_worker_round_trips_unicode_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(benchmark_worker, "wav_duration", lambda _path: 1.0)
    session = benchmark_worker.WorkerSession("faster-whisper")
    try:
        missing = tmp_path / "缺失的音频🎧.wav"
        result = session.run(build_matrix()[0], missing, tmp_path / "worker")
        assert result["status"] == "failed"
        assert missing.name in result["error"]
    finally:
        session.close()


def test_worker_request_timeout_marks_protocol_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session = benchmark_worker.WorkerSession.__new__(benchmark_worker.WorkerSession)
    session.process = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO())
    session.session_id = "0" * 32
    session._protocol_failed = False
    observed: list[float] = []

    def timeout(seconds: float) -> dict[str, object]:
        observed.append(seconds)
        raise TimeoutError("test timeout")

    session._read_protocol_message = timeout
    monkeypatch.setattr(benchmark_worker, "wav_duration", lambda _path: 120.0)

    result = session._request(
        "run",
        {
            "provider": "faster-whisper",
            "language": "en",
            "minutes": 4,
            "mode": "project-slicing",
            "repetition": 1,
        },
        tmp_path / "sample.wav",
        tmp_path / "worker",
    )

    assert observed == [600.0]
    assert result["status"] == "failed"
    assert result["error"] == "TimeoutError: test timeout"
    assert session._protocol_failed


def test_persistent_worker_reuses_model_by_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prepared_models: list[object] = []
    used_models: list[object] = []

    class Adapter:
        def prepare(self, _identity):
            model = object()
            prepared_models.append(model)
            return model

    for name, frames in (("short.wav", 1), ("long.wav", 2)):
        with wave.open(str(tmp_path / name), "wb") as stream:
            stream.setparams((1, 2, 16000, frames, "NONE", "not compressed"))
            stream.writeframes(b"\0\0" * frames)
    monkeypatch.setattr(
        "scripts.asr.chunking.decode_normalized_audio",
        lambda path: pytest.fail("Configuration lookup must not decode audio"),
    )
    monkeypatch.setattr(
        benchmark_worker,
        "provider_runtime",
        lambda _provider, _language, sample_count, mode: (
            Adapter(),
            object(),
            {"policy": "test"},
            {"model": "test", "workers": sample_count, "mode": mode},
        ),
    )

    def fake_worker(*_args, prepared_model=None, **_kwargs):
        used_models.append(prepared_model)
        return {
            "status": "succeeded",
            "text": "text",
            "execution_identity": {"policy": "test"},
            "provider_identity": {"provider": "faster-whisper"},
            "provider_stage_seconds": 0.1,
        }

    monkeypatch.setattr(benchmark_worker, "worker", fake_worker)
    requests = [
        {
            "action": action,
            "run": {
                "provider": "faster-whisper",
                "language": language,
                "minutes": 4,
                "mode": mode,
                "repetition": repetition,
            },
            "audio": str(tmp_path / audio),
            "results_dir": str(tmp_path / f"results-{index}"),
        }
        for index, (action, language, repetition, audio, mode) in enumerate(
            [
                ("warmup", "zh", 0, "short.wav", "project-slicing"),
                ("warmup", "en", 0, "short.wav", "project-slicing"),
                ("run", "en", 1, "short.wav", "project-slicing"),
                ("warmup", "en", 0, "short.wav", "provider-native"),
                ("run", "en", 1, "short.wav", "provider-native"),
                ("warmup", "en", 0, "long.wav", "project-slicing"),
                ("run", "en", 1, "long.wav", "project-slicing"),
            ]
        )
    ]
    input_stream = io.StringIO(
        "".join(json.dumps(item) + "\n" for item in requests)
        + json.dumps({"action": "shutdown"})
        + "\n"
    )
    output_stream = io.StringIO()

    assert (
        benchmark_worker.persistent_worker(
            "faster-whisper", input_stream, output_stream
        )
        == 0
    )

    responses = [
        json.loads(line.removeprefix(benchmark_worker.PROTOCOL_PREFIX))
        for line in output_stream.getvalue().splitlines()
    ]
    assert len(prepared_models) == 3
    assert used_models == [
        prepared_models[0],
        prepared_models[0],
        prepared_models[1],
        prepared_models[1],
        prepared_models[2],
        prepared_models[2],
    ]
    assert responses[2]["already_prepared"] is True
    assert all(item["session_id"] == responses[0]["session_id"] for item in responses)


def test_project_slicing_worker_uses_in_memory_pipeline_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path = tmp_path / "manifest.json"
    transcript_path = tmp_path / "transcript.json"
    transcript_path.write_text(
        json.dumps({"segments": [{"text": "transcribed"}]}), encoding="utf-8"
    )
    manifest_path.write_text(
        json.dumps(
            {
                "request": {
                    "execution_policy": {"policy": "test"},
                    "provider_identity": {"provider": "test"},
                },
                "artifacts": {"transcript": transcript_path.name},
            }
        ),
        encoding="utf-8",
    )
    metrics = SimpleNamespace(
        provider_stage_seconds=1.25,
        chunk_count=2,
        batch_count=1,
        hard_cut_count=0,
        max_estimated_speech_duration=3.5,
        speech_load_msre=0.125,
    )
    monkeypatch.setattr(
        "scripts.transcribe.run_transcribe",
        lambda *_args, **_kwargs: SimpleNamespace(
            manifest_path=manifest_path,
            pipeline_outcome=SimpleNamespace(metrics=metrics),
        ),
    )

    result = worker(
        tmp_path / "audio.wav",
        "faster-whisper",
        "zh",
        "project-slicing",
        tmp_path,
    )

    assert result["text"] == "transcribed"
    assert result["provider_stage_seconds"] == 1.25
    assert result["chunk_count"] == 2
    assert result["speech_load_msre"] == 0.125


def test_project_slicing_worker_rejects_missing_pipeline_diagnostics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "scripts.transcribe.run_transcribe",
        lambda *_args, **_kwargs: SimpleNamespace(
            manifest_path=tmp_path / "manifest.json",
            pipeline_outcome=None,
        ),
    )

    with pytest.raises(RuntimeError, match="no pipeline diagnostics"):
        worker(
            tmp_path / "audio.wav",
            "faster-whisper",
            "zh",
            "project-slicing",
            tmp_path,
        )


def test_each_provider_warms_immediately_before_its_runs(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[str, int]] = []

    class FakeSession:
        count = 0

        def __init__(self, provider: str) -> None:
            type(self).count += 1
            self.provider = provider
            self.session_id = f"{self.count:032x}"
            self.alive = True

        def _result(self, run: dict[str, object]) -> dict[str, object]:
            calls.append((str(run["provider"]), int(run["repetition"])))
            model = {
                "repo": "test/repo",
                "revision": "revision",
                "logical_id": "model",
            }
            configuration = (
                {
                    "model": model,
                    "device": "cpu",
                    "compute_type": "float32",
                    "cpu_threads": 1,
                    "num_workers": 1,
                }
                if self.provider == "faster-whisper"
                else {
                    "model": model,
                    "aligner": {
                        "repo": "test/aligner",
                        "revision": "revision",
                        "logical_id": "aligner",
                    },
                    "device": "cuda:0",
                    "dtype": "bfloat16",
                    "batch_size": 1,
                    "max_new_tokens": 1024,
                }
            )
            return {
                **run,
                "status": "succeeded",
                "text": "",
                "execution_identity": {"policy": "test"},
                "provider_identity": {"provider": run["provider"]},
                "model_configuration": configuration,
                "run_id": benchmark.run_id(run),
                "session_id": self.session_id,
                "wall_seconds": 1.0,
                "rtf": 0.1,
                "provider_stage_seconds": 0.5,
            }

        def ensure_warmup(self, run, _sample, _directory):
            return {
                **self._result({**run, "repetition": 0}),
                "already_prepared": False,
            }

        def run(self, run, _sample, _directory):
            return self._result(run)

        def close(self) -> None:
            self.alive = False

    monkeypatch.setattr(benchmark, "WorkerSession", FakeSession)
    monkeypatch.setattr(
        benchmark,
        "load_reference_manifest",
        lambda _path: {
            "manifest_sha256": "0" * 64,
        },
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
        lambda: {
            "hardware": {
                "cpu_model": "test",
                "logical_cpu_count": 1,
                "physical_memory_bytes": 1,
                "gpus": [],
            },
            "audit": {
                "platform": "test",
                "python": "test",
                "commit": None,
                "dependencies": None,
                "model_revisions": {},
            },
        },
    )
    monkeypatch.setattr(benchmark, "DATA_DIR", tmp_path / "data")
    args = argparse.Namespace(
        report=tmp_path / "report.json",
        provider=["faster-whisper", "qwen3-asr"],
        language=["zh"],
        minutes=[4],
        mode=["project-slicing"],
        repetitions=1,
    )

    benchmark.run_benchmark(args)
    output = capsys.readouterr().out
    assert "[1/2] faster-whisper" in output and "[2/2] qwen3-asr" in output
    assert "项目切片" in output and "RTF 0.100" in output and "CER" in output

    assert calls == [
        ("faster-whisper", 0),
        ("faster-whisper", 1),
        ("qwen3-asr", 0),
        ("qwen3-asr", 1),
    ]


def test_linear_memory_distance_and_language_normalization() -> None:
    assert edit_distance(list("kitten"), list("sitting")) == 3
    assert compare_text("你 好", "你好", "zh")["difference_rate"] == 0
    assert compare_text("Hello, WORLD!", "hello world", "en")["difference_rate"] == 0
    assert compare_text("", "", "en")["difference_rate"] is None
    comparison = compare_text("Ａ，臺灣！", "A 台湾", "zh")
    assert comparison["difference_rate"] == 0
    assert comparison["project_punctuation"] == 2
    assert comparison["native_punctuation"] == 0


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

    # Multi-word bit-vector path (> 128 tokens) with word tokens and duplicates.
    long_left = [f"w{i % 13}" for i in range(180)]
    long_right = [f"w{(i + (1 if i % 7 == 0 else 0)) % 13}" for i in range(172)]
    assert edit_distance(long_left, long_right) == naive_dp(long_left, long_right)


def test_reference_comparison_uses_reference_denominator_and_symmetric_t2s() -> None:
    comparison = compare_reference("甲乙丙", "甲乙", "zh")

    assert comparison["edit_distance"] == 1
    assert comparison["reference_units"] == 2
    assert comparison["error_rate"] == 0.5
    assert compare_reference("臺灣", "台湾", "zh")["error_rate"] == 0
    assert compare_reference("台湾", "臺灣", "zh")["error_rate"] == 0
    english = compare_reference("It's O’Brien", "IT'S O’Brien", "en")
    assert english["error_rate"] == 0
    assert english["reference_units"] == 2
    with pytest.raises(ValueError, match="empty"):
        compare_reference("anything", "...", "en")


def test_summary_pairs_repetitions_and_uses_comparison_median() -> None:
    runs = []
    for repetition, project, native in [
        (1, "甲", "甲"),
        (2, "乙", "甲"),
        (3, "丙。", "甲!"),
    ]:
        comparison = compare_text(project, native, "zh")
        for mode, text in [("project-slicing", project), ("provider-native", native)]:
            run = {
                "status": "succeeded",
                "provider": "faster-whisper",
                "language": "zh",
                "minutes": 4,
                "mode": mode,
                "repetition": repetition,
                "text": text,
                "wall_seconds": 1.0,
                "rtf": 0.1,
                "provider_stage_seconds": 0.5,
                "reference_comparison": compare_reference(text, "甲", "zh"),
            }
            if mode == "project-slicing":
                run["output_comparison"] = comparison
            runs.append(run)

    markdown = summarize(
        {
            "comparison_policy": COMPARISON_POLICY,
            "reference_set": {
                "manifest_sha256": "0" * 64,
                "samples": [
                    {
                        "language": "zh",
                        "minutes": 4,
                        "audio_sha256": "1" * 64,
                        "reference_sha256": compare_reference("甲", "甲", "zh")[
                            "reference_sha256"
                        ],
                    }
                ],
            },
            "environment": {
                "hardware": {
                    "cpu_model": "test cpu",
                    "logical_cpu_count": 8,
                    "physical_memory_bytes": 16 * 1024**3,
                    "gpus": [
                        {
                            "index": 0,
                            "name": "test gpu",
                            "memory_total_bytes": 8 * 1024**3,
                        }
                    ],
                },
                "audit": {
                    "platform": "test",
                    "python": "test",
                    "commit": None,
                    "dependencies": None,
                    "model_revisions": {},
                },
            },
            "runs": runs,
        }
    )

    assert "| zh | 4 | project-slicing" in markdown
    assert "Reference CER/WER" in markdown
    assert "Mode difference" in markdown
    assert "Punctuation (hypothesis/reference)" in markdown
    assert "## Test device" in markdown
    assert "test cpu (8 logical cores)" in markdown
    assert "GPU 0: test gpu (8.00 GiB total)" in markdown
    assert "Memory and GPU-memory usage are not measured or compared" in markdown
    assert "cannot be attributed to the chunk optimizer alone" in markdown
    assert "not an absolute accuracy measure" not in markdown
    assert "100.000%" in markdown
    assert "| zh | 4 | provider-native" in markdown
    assert markdown.count("100.000%") == 2


def test_summary_rejects_success_without_reference_comparison() -> None:
    report = {
        "reference_set": {
            "manifest_sha256": "0" * 64,
            "samples": [
                {
                    "language": "en",
                    "minutes": 4,
                    "audio_sha256": "1" * 64,
                    "reference_sha256": "2" * 64,
                }
            ],
        },
        "runs": [
            {
                "status": "succeeded",
                "provider": "faster-whisper",
                "language": "en",
                "minutes": 4,
                "mode": "provider-native",
            }
        ],
    }

    with pytest.raises(ValueError, match="reference comparison"):
        summarize(report)


def test_cohere_matrix_and_configuration():
    from benchmark.cohere import Cohere
    from benchmark.report import _validate_model_configuration

    config = benchmark.resolve_config(
        benchmark.parse_args(["--provider", "cohere", "--provider", "cohere-nano"])
    )
    assert len(build_matrix(**config)) == 24
    for provider in config["providers"]:
        adapter, _, identity, loading = benchmark_worker.provider_runtime(
            provider, "zh", 64000, "project-slicing"
        )
        assert isinstance(adapter, Cohere)
        assert identity["language"] == "auto"
        assert (
            loading
            == benchmark_worker.provider_runtime(
                provider, "en", 128000, "provider-native"
            )[3]
        )
        _validate_model_configuration(provider, loading)
        with pytest.raises(ValueError, match="configuration"):
            _validate_model_configuration(provider, {**loading, "batch_size": 0})


def test_cohere_batches_and_offsets(monkeypatch, tmp_path):
    import numpy as np

    from benchmark.cohere import Cohere
    from scripts.asr import chunking

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(manual_seed=lambda _: None, __version__="test"),
    )
    audio = chunking.NormalizedAudio(np.zeros(64001, dtype=np.float32))
    monkeypatch.setattr(chunking, "decode_normalized_audio", lambda _: audio)
    parts = np.array_split(audio.samples, 5)
    monkeypatch.setattr("benchmark.cohere.project_chunks", lambda _: (parts, 0, 0.0))
    model = Cohere("cohere-nano")
    sizes = []

    def infer(batch):
        sizes.append(len(batch))
        return [
            dict(
                text="one",
                alignment_error=None,
                unaligned_words=[],
                chunks=[dict(timestamp=[0.1, 0.3])],
            )
            for _ in batch
        ]

    monkeypatch.setattr(model, "infer", infer)
    result = model.transcribe(tmp_path / "sample.wav", "project-slicing")
    assert sizes == [4, 1]
    assert result["text"] == "one one one one one"
    assert result["invalid_timestamps"] == 0
    assert result["chunk_end_samples"][-1] == audio.sample_count
    assert result["chunk_speech_bounds_seconds"][1][0] == pytest.approx(
        len(parts[0]) / 16000 + 0.1
    )
