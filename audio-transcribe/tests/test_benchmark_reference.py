from __future__ import annotations

import argparse
import hashlib
import json
import wave
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from benchmark import runner as benchmark
from benchmark.reference import (
    freeze_reference_set,
    load_reference_manifest,
    load_reference_samples,
)
from benchmark.report import write_report
from scripts.io_utils import sha256_file, write_json_atomic


def _write_wav(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * 160)
    return sha256_file(path)


def _reference_tree(
    root: Path, *, actual_samples: set[tuple[str, int]] | None = None
) -> tuple[Path, Path, Path, dict[str, Any]]:
    reference_root = root / "references"
    data = root / "data"
    reference_root.mkdir(parents=True)
    data.mkdir(parents=True)
    all_samples = {
        (language, minute)
        for language in benchmark.LANGUAGES
        for minute in benchmark.MINUTES
    }
    actual_samples = all_samples if actual_samples is None else actual_samples
    digests: dict[tuple[str, int], str] = {}
    template = data / "template.wav"
    template_digest = _write_wav(template)
    for key in all_samples:
        language, minute = key
        digests[key] = template_digest
        if key in actual_samples:
            (data / f"{language}-{minute}min.wav").write_bytes(template.read_bytes())
    template.unlink()
    samples_json = {
        "sample_rate": 16_000,
        "channels": 1,
        "lookahead_seconds": 300,
        "sources": [
            {
                "language": language,
                "cuts": [
                    {"minutes": minute, "sha256": digests[(language, minute)]}
                    for minute in benchmark.MINUTES
                ],
            }
            for language in benchmark.LANGUAGES
        ],
    }
    write_json_atomic(data / "samples.json", samples_json)

    languages: dict[str, Any] = {}
    previous = 0
    for language in benchmark.LANGUAGES:
        parts = []
        previous = 0
        for minute in benchmark.MINUTES:
            relative = f"{language}/{previous:03d}-{minute:03d}.txt"
            part = reference_root / relative
            part.parent.mkdir(exist_ok=True)
            text = f"{language} reference through {minute}.\n"
            part.write_text(text, encoding="utf-8", newline="\n")
            parts.append(
                {
                    "through_minutes": minute,
                    "path": relative,
                    "sha256": sha256_file(part),
                    "sample_audio_sha256": digests[(language, minute)],
                }
            )
            previous = minute
        languages[language] = {
            "source": {
                "work": f"{language} work",
                "author": "author",
                "reader": "reader",
                "audio_url": "https://example.test/audio",
                "text_url": "https://example.test/text",
            },
            "parts": parts,
        }
    manifest = {"languages": languages}
    manifest_path = reference_root / "manifest.json"
    write_json_atomic(manifest_path, manifest)
    return manifest_path, data, data / "samples.json", manifest


def _load(
    manifest_path: Path,
    data: Path,
    samples_path: Path,
    selection: set[tuple[str, int]],
) -> tuple[dict[str, Any], dict[tuple[str, int], dict[str, Any]]]:
    manifest = load_reference_manifest(manifest_path)
    samples = load_reference_samples(
        manifest,
        selection,
        data_dir=data,
        samples_manifest_path=samples_path,
        normalize_units=benchmark.normalize_text,
        unit_digest=benchmark.unit_digest,
    )
    return manifest, samples


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda value: value.update({"unknown": True}), "unknown fields"),
        (
            lambda value: value["languages"]["zh"]["source"].pop("author"),
            "missing fields",
        ),
        (
            lambda value: value["languages"]["en"]["parts"][0].update(
                {"unknown": True}
            ),
            "unknown fields",
        ),
        (lambda value: value.update({"schema_version": 1}), "unknown fields"),
        (
            lambda value: value["languages"].update({"fr": value["languages"]["en"]}),
            "unknown fields",
        ),
        (
            lambda value: value["languages"]["zh"]["parts"][0].update(
                {"sha256": "A" * 64}
            ),
            "lowercase SHA256",
        ),
        (
            lambda value: value["languages"]["zh"]["parts"][0].update(
                {"through_minutes": 7}
            ),
            "through_minutes",
        ),
        (
            lambda value: value["languages"]["en"]["parts"][0].update(
                {"path": value["languages"]["zh"]["parts"][0]["path"]}
            ),
            "duplicated",
        ),
        (
            lambda value: value["languages"]["zh"]["parts"][0].update(
                {"path": "../escape.txt"}
            ),
            "safe relative",
        ),
    ],
)
def test_reference_manifest_rejects_invalid_metadata(
    tmp_path: Path, mutation: Any, message: str
) -> None:
    manifest_path, _data, _samples, value = _reference_tree(tmp_path)
    changed = deepcopy(value)
    mutation(changed)
    write_json_atomic(manifest_path, changed)

    with pytest.raises(ValueError, match=message):
        load_reference_manifest(manifest_path)


@pytest.mark.parametrize(
    ("raw", "message", "update_digest"),
    [
        (b"\xef\xbb\xbftext", "BOM", True),
        (b"line\r\n", "LF line endings", True),
        (b"\xff", "valid UTF-8", True),
        (b"a\0b", "NUL", True),
        (b"changed\n", "SHA256 mismatch", False),
        (b"...\n", "empty after normalization", True),
    ],
)
def test_reference_parts_reject_invalid_content(
    tmp_path: Path, raw: bytes, message: str, update_digest: bool
) -> None:
    manifest_path, data, samples_path, value = _reference_tree(tmp_path)
    relative = value["languages"]["en"]["parts"][0]["path"]
    part = manifest_path.parent / relative
    part.write_bytes(raw)
    if update_digest:
        value["languages"]["en"]["parts"][0]["sha256"] = hashlib.sha256(raw).hexdigest()
        write_json_atomic(manifest_path, value)

    manifest = load_reference_manifest(manifest_path)
    with pytest.raises(ValueError, match=message):
        load_reference_samples(
            manifest,
            {("en", 4)},
            data_dir=data,
            samples_manifest_path=samples_path,
            normalize_units=benchmark.normalize_text,
            unit_digest=benchmark.unit_digest,
        )


def test_reference_loader_rejects_missing_selected_part(tmp_path: Path) -> None:
    manifest_path, data, samples_path, value = _reference_tree(tmp_path)
    relative = value["languages"]["zh"]["parts"][0]["path"]
    (manifest_path.parent / relative).unlink()

    with pytest.raises(ValueError, match="regular file"):
        _load(manifest_path, data, samples_path, {("zh", 4)})


def test_reference_loader_rejects_audio_identity_mismatch(tmp_path: Path) -> None:
    manifest_path, data, samples_path, value = _reference_tree(tmp_path)
    value["languages"]["zh"]["parts"][0]["sample_audio_sha256"] = "f" * 64
    write_json_atomic(manifest_path, value)

    with pytest.raises(ValueError, match="samples.json"):
        _load(manifest_path, data, samples_path, {("zh", 4)})

    _write_wav(data / "zh-4min.wav")
    (data / "zh-4min.wav").write_bytes(b"different")
    value["languages"]["zh"]["parts"][0]["sample_audio_sha256"] = json.loads(
        samples_path.read_text(encoding="utf-8")
    )["sources"][0]["cuts"][0]["sha256"]
    write_json_atomic(manifest_path, value)
    with pytest.raises(ValueError, match="sample SHA256 mismatch"):
        _load(manifest_path, data, samples_path, {("zh", 4)})


def test_reference_loader_rejects_invalid_wav_before_worker(tmp_path: Path) -> None:
    manifest_path, data, samples_path, value = _reference_tree(tmp_path)
    audio = data / "zh-4min.wav"
    audio.write_bytes(b"not a wave file")
    digest = sha256_file(audio)
    value["languages"]["zh"]["parts"][0]["sample_audio_sha256"] = digest
    write_json_atomic(manifest_path, value)
    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    samples["sources"][0]["cuts"][0]["sha256"] = digest
    write_json_atomic(samples_path, samples)

    with pytest.raises(ValueError, match="readable PCM WAV"):
        _load(manifest_path, data, samples_path, {("zh", 4)})


def test_fixed_references_match_all_samples_and_are_cumulative_prefixes() -> None:
    required_audio = [
        benchmark.DATA_DIR / f"{language}-{minute}min.wav"
        for language in benchmark.LANGUAGES
        for minute in benchmark.MINUTES
    ]
    if not (benchmark.DATA_DIR / "samples.json").is_file() or not all(
        path.is_file() for path in required_audio
    ):
        pytest.skip("ignored local benchmark audio is not prepared")
    manifest = load_reference_manifest(benchmark.REFERENCE_MANIFEST)
    selection = {
        (language, minute)
        for language in benchmark.LANGUAGES
        for minute in benchmark.MINUTES
    }
    samples = load_reference_samples(
        manifest,
        selection,
        data_dir=benchmark.DATA_DIR,
        samples_manifest_path=benchmark.DATA_DIR / "samples.json",
        normalize_units=benchmark.normalize_text,
        unit_digest=benchmark.unit_digest,
    )

    assert len(samples) == 6
    for language in benchmark.LANGUAGES:
        prior: list[str] = []
        for minute in benchmark.MINUTES:
            units = samples[(language, minute)]["units"]
            assert units
            assert units[: len(prior)] == prior
            prior = units


def _args(
    report: Path, *, language: str = "en", minutes: int = 16
) -> argparse.Namespace:
    return argparse.Namespace(
        report=report,
        provider=["faster-whisper"],
        language=[language],
        minutes=[minutes],
        mode=["project-slicing"],
        repetitions=1,
    )


def _resume_args(report: Path) -> argparse.Namespace:
    return argparse.Namespace(
        report=report,
        provider=None,
        language=None,
        minutes=None,
        mode=None,
        repetitions=None,
    )


def _fake_worker(calls: list[dict[str, Any]], fail_first: bool = False):
    def run(run: dict[str, Any], sample: Path, _directory: Path) -> dict[str, Any]:
        calls.append({**run, "sample": sample})
        failed = (
            fail_first
            and run["repetition"] == 1
            and len([item for item in calls if item["repetition"] == 1]) == 1
        )
        return {
            **run,
            "status": "failed" if failed else "succeeded",
            **({"error": "expected"} if failed else {"text": "reference"}),
            "execution_identity": {"policy": "test"},
            "provider_identity": {"provider": run["provider"]},
            "run_id": benchmark.run_id(run),
            "wall_seconds": 1.0,
            "rtf": 0.1,
            "provider_stage_seconds": 0.5,
        }

    return run


def _test_environment() -> dict[str, Any]:
    return {
        "hardware": {
            "cpu_model": "test cpu",
            "logical_cpu_count": 8,
            "physical_memory_bytes": 16 * 1024**3,
            "gpus": [],
        },
        "audit": {
            "platform": "test",
            "python": "test",
            "commit": None,
            "dependencies": None,
            "model_revisions": {},
        },
    }


def _test_model_configuration(provider: str) -> dict[str, Any]:
    model = {"repo": "test/repo", "revision": "revision", "logical_id": "model"}
    if provider == "faster-whisper":
        return {
            "model": model,
            "device": "cpu",
            "compute_type": "float32",
            "cpu_threads": 1,
            "num_workers": 1,
        }
    return {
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


def _fake_session_factory(
    calls: list[dict[str, Any]], fail_first: bool = False
) -> type:
    invoke = _fake_worker(calls, fail_first)
    counter = 0

    class FakeSession:
        def __init__(self, provider: str) -> None:
            nonlocal counter
            counter += 1
            self.provider = provider
            self.session_id = f"{counter:032x}"
            self.alive = True
            self.warmed = False

        def ensure_warmup(
            self, run: dict[str, Any], sample: Path, directory: Path
        ) -> dict[str, Any]:
            if self.warmed:
                return {
                    **run,
                    "repetition": 0,
                    "status": "succeeded",
                    "already_prepared": True,
                    "session_id": self.session_id,
                }
            self.warmed = True
            result = invoke({**run, "repetition": 0}, sample, directory)
            return {
                **result,
                "already_prepared": False,
                "session_id": self.session_id,
                "model_configuration": _test_model_configuration(self.provider),
            }

        def run(
            self, run: dict[str, Any], sample: Path, directory: Path
        ) -> dict[str, Any]:
            return {
                **invoke(run, sample, directory),
                "session_id": self.session_id,
                "model_configuration": _test_model_configuration(self.provider),
            }

        def close(self) -> None:
            self.alive = False

    return FakeSession


def _patch_runtime(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[dict[str, Any]],
    *,
    fail_first: bool = False,
) -> None:
    environment = _test_environment()
    monkeypatch.setattr(benchmark, "environment", lambda: environment)
    monkeypatch.setattr(benchmark, "hardware_identity", lambda: environment["hardware"])
    monkeypatch.setattr(
        benchmark, "WorkerSession", _fake_session_factory(calls, fail_first)
    )


def test_orchestration_freezes_config_and_requires_exact_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path, data, _samples_path, _value = _reference_tree(
        tmp_path, actual_samples={("en", 4), ("en", 16)}
    )
    (manifest_path.parent / "en" / "016-064.txt").unlink()
    (manifest_path.parent / "zh" / "000-004.txt").unlink()
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(benchmark, "REFERENCE_MANIFEST", manifest_path)
    monkeypatch.setattr(benchmark, "DATA_DIR", data)
    _patch_runtime(monkeypatch, calls)
    report_path = tmp_path / "report.json"
    initial_args = _args(report_path, minutes=4)
    initial_args.minutes = [4, 16]

    report = benchmark.run_benchmark(initial_args)

    assert [
        (item["language"], item["minutes"])
        for item in report["reference_set"]["samples"]
    ] == [("en", 4), ("en", 16)]
    assert calls[0]["repetition"] == 0
    assert calls[0]["sample"] == data / "en-4min.wav"
    assert "reference_comparison" not in report["warmups"][0]
    assert report["runs"][0]["reference_comparison"]["metric"] == "wer"

    calls.clear()
    resumed = benchmark.run_benchmark(_resume_args(report_path))
    assert resumed["runs"] == report["runs"]
    assert calls == []

    with pytest.raises(ValueError, match="config differs"):
        benchmark.run_benchmark(_args(report_path, minutes=4))
    assert calls == []


def test_orchestration_preserves_failure_and_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path, data, _samples_path, _value = _reference_tree(
        tmp_path, actual_samples={("zh", 4)}
    )
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(benchmark, "REFERENCE_MANIFEST", manifest_path)
    monkeypatch.setattr(benchmark, "DATA_DIR", data)
    _patch_runtime(monkeypatch, calls, fail_first=True)
    args = _args(tmp_path / "report.json", language="zh", minutes=4)

    monkeypatch.setattr(benchmark, "parse_args", lambda argv: args)
    assert benchmark.main([]) == 1
    first = json.loads(args.report.read_text(encoding="utf-8"))
    assert first["runs"][0]["status"] == "failed"
    assert benchmark.main([]) == 0
    second = json.loads(args.report.read_text(encoding="utf-8"))
    assert [item["attempt"] for item in second["runs"]] == [1, 2]
    assert second["runs"][1]["status"] == "succeeded"


@pytest.mark.parametrize(
    "changed_hardware",
    [
        {"cpu_model": "different cpu"},
        {"logical_cpu_count": 16},
        {"physical_memory_bytes": 32 * 1024**3},
        {
            "gpus": [
                {
                    "index": 0,
                    "name": "different gpu",
                    "memory_total_bytes": 8 * 1024**3,
                }
            ]
        },
    ],
)
def test_resume_rejects_hardware_change_before_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    changed_hardware: dict[str, Any],
) -> None:
    manifest_path, data, _samples_path, _value = _reference_tree(
        tmp_path, actual_samples={("zh", 4)}
    )
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(benchmark, "REFERENCE_MANIFEST", manifest_path)
    monkeypatch.setattr(benchmark, "DATA_DIR", data)
    _patch_runtime(monkeypatch, calls)
    args = _args(tmp_path / "report.json", language="zh", minutes=4)
    benchmark.run_benchmark(args)
    calls.clear()
    changed = {**_test_environment()["hardware"], **changed_hardware}
    monkeypatch.setattr(benchmark, "hardware_identity", lambda: changed)

    with pytest.raises(ValueError, match="hardware differs"):
        benchmark.run_benchmark(_resume_args(args.report))

    assert calls == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("wall_time", None),
        (
            "mode_pairing",
            "pair project-slicing and provider-native by repetition; "
            "project-slicing is the denominator",
        ),
        (
            "text_normalization",
            {
                "schema_version": 0,
                "unicode_normalization": "NFKC",
                "zh_conversion": "OpenCC t2s",
            },
        ),
    ],
)
def test_resume_rejects_changed_comparison_policy_before_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    field: str,
    value: Any,
) -> None:
    manifest_path, data, _samples_path, _value = _reference_tree(
        tmp_path, actual_samples={("en", 4)}
    )
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(benchmark, "REFERENCE_MANIFEST", manifest_path)
    monkeypatch.setattr(benchmark, "DATA_DIR", data)
    _patch_runtime(monkeypatch, calls)
    args = _args(tmp_path / "report.json", language="en", minutes=4)
    benchmark.run_benchmark(args)
    calls.clear()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if value is None:
        del report["comparison_policy"][field]
    else:
        report["comparison_policy"][field] = value
    write_json_atomic(args.report, report)

    with pytest.raises(ValueError, match="comparison policy differs"):
        benchmark.run_benchmark(_resume_args(args.report))

    assert calls == []


def test_worker_exit_restarts_session_and_rewarms(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path, data, _samples_path, _value = _reference_tree(
        tmp_path, actual_samples={("zh", 4)}
    )
    events: list[tuple[str, int, str]] = []

    class CrashingSession:
        count = 0

        def __init__(self, provider: str) -> None:
            type(self).count += 1
            self.provider = provider
            self.session_id = f"{self.count:032x}"
            self.alive = True

        def _success(self, run: dict[str, Any]) -> dict[str, Any]:
            return {
                **run,
                "status": "succeeded",
                "text": "reference",
                "execution_identity": {"policy": "test"},
                "provider_identity": {"provider": self.provider},
                "model_configuration": _test_model_configuration(self.provider),
                "run_id": benchmark.run_id(run),
                "session_id": self.session_id,
                "wall_seconds": 1.0,
                "rtf": 0.1,
                "provider_stage_seconds": 0.5,
            }

        def ensure_warmup(self, run, _sample, _directory):
            events.append(("warmup", run["repetition"], self.session_id))
            return {
                **self._success({**run, "repetition": 0}),
                "already_prepared": False,
            }

        def run(self, run, _sample, _directory):
            events.append(("run", run["repetition"], self.session_id))
            if self.count == 1:
                self.alive = False
                return {
                    **run,
                    "status": "failed",
                    "error": "worker exited",
                    "run_id": benchmark.run_id(run),
                    "session_id": self.session_id,
                }
            return self._success(run)

        def close(self) -> None:
            self.alive = False

    monkeypatch.setattr(benchmark, "REFERENCE_MANIFEST", manifest_path)
    monkeypatch.setattr(benchmark, "DATA_DIR", data)
    environment = _test_environment()
    monkeypatch.setattr(benchmark, "environment", lambda: environment)
    monkeypatch.setattr(benchmark, "WorkerSession", CrashingSession)
    args = _args(tmp_path / "report.json", language="zh", minutes=4)
    args.repetitions = 2

    report = benchmark.run_benchmark(args)

    assert [item["status"] for item in report["runs"]] == ["failed", "succeeded"]
    assert len(report["warmups"]) == 2
    assert events == [
        ("warmup", 1, "00000000000000000000000000000001"),
        ("run", 1, "00000000000000000000000000000001"),
        ("warmup", 2, "00000000000000000000000000000002"),
        ("run", 2, "00000000000000000000000000000002"),
    ]


def test_worker_result_does_not_consume_attempt_before_report_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path, data, _samples_path, _value = _reference_tree(
        tmp_path, actual_samples={("zh", 4)}
    )
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(benchmark, "REFERENCE_MANIFEST", manifest_path)
    monkeypatch.setattr(benchmark, "DATA_DIR", data)
    _patch_runtime(monkeypatch, calls)
    writes = 0

    def interrupt_second_write(path: Path, report: dict[str, Any]) -> None:
        nonlocal writes
        writes += 1
        if writes == 2:
            raise RuntimeError("interrupted before report commit")
        write_report(path, report)

    monkeypatch.setattr(benchmark, "write_report", interrupt_second_write)
    args = _args(tmp_path / "report.json", language="zh", minutes=4)

    with pytest.raises(RuntimeError, match="before report commit"):
        benchmark.run_benchmark(args)

    persisted = json.loads(args.report.read_text(encoding="utf-8"))
    assert persisted["runs"] == []
    monkeypatch.setattr(benchmark, "write_report", write_report)
    resumed = benchmark.run_benchmark(_resume_args(args.report))
    assert [item["attempt"] for item in resumed["runs"]] == [1]


def test_report_rejects_config_outsiders_and_missing_pair_comparison(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path, data, _samples_path, _value = _reference_tree(
        tmp_path, actual_samples={("en", 4)}
    )
    monkeypatch.setattr(benchmark, "REFERENCE_MANIFEST", manifest_path)
    monkeypatch.setattr(benchmark, "DATA_DIR", data)
    _patch_runtime(monkeypatch, [])
    args = _args(tmp_path / "report.json", language="en", minutes=4)
    args.mode = ["project-slicing", "provider-native"]
    benchmark.run_benchmark(args)
    pristine = json.loads(args.report.read_text(encoding="utf-8"))

    mutations = [
        lambda report: report["runs"][0].update({"repetition": 2}),
        lambda report: report["warmups"][0].update({"provider": "qwen3-asr"}),
        lambda report: report["warmups"][0].pop("session_id"),
        lambda report: report["environment"]["hardware"].pop("cpu_model"),
        lambda report: report["runs"][0].update({"peak_rss_bytes": 1}),
        lambda report: report["runs"][0].pop("output_comparison"),
        lambda report: report["runs"][0]["output_comparison"].update(
            {"project_sha256": "f" * 64}
        ),
    ]
    for mutation in mutations:
        changed = deepcopy(pristine)
        mutation(changed)
        write_json_atomic(args.report, changed)
        with pytest.raises(ValueError):
            benchmark.run_benchmark(_resume_args(args.report))


def test_resume_does_not_recompute_existing_success_comparison(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path, data, _samples_path, _value = _reference_tree(
        tmp_path, actual_samples={("en", 4)}
    )
    monkeypatch.setattr(benchmark, "REFERENCE_MANIFEST", manifest_path)
    monkeypatch.setattr(benchmark, "DATA_DIR", data)
    _patch_runtime(monkeypatch, [])
    args = _args(tmp_path / "report.json", language="en", minutes=4)
    benchmark.run_benchmark(args)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    report["runs"][0]["text"] = "not rescored on resume"
    write_json_atomic(args.report, report)

    resumed = benchmark.run_benchmark(_resume_args(args.report))

    assert resumed["runs"][0]["text"] == "not rescored on resume"


def test_orchestration_rejects_invalid_report_and_reference_before_worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path, data, _samples_path, value = _reference_tree(
        tmp_path, actual_samples={("zh", 4)}
    )
    calls: list[str] = []
    monkeypatch.setattr(benchmark, "REFERENCE_MANIFEST", manifest_path)
    monkeypatch.setattr(benchmark, "DATA_DIR", data)
    monkeypatch.setattr(benchmark, "environment", lambda: calls.append("environment"))
    monkeypatch.setattr(
        benchmark, "WorkerSession", lambda *_args: calls.append("worker")
    )
    args = _args(tmp_path / "report.json", language="zh", minutes=4)

    part = manifest_path.parent / value["languages"]["zh"]["parts"][0]["path"]
    part.write_text("damaged", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        benchmark.run_benchmark(args)
    assert calls == []

    write_json_atomic(args.report, {"schema_version": 2})
    with pytest.raises(ValueError, match="structure is invalid"):
        benchmark.run_benchmark(args)
    assert calls == []


def test_report_rejects_identity_and_invalid_comparison_shape(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path, data, _samples_path, _value = _reference_tree(
        tmp_path, actual_samples={("en", 4)}
    )
    monkeypatch.setattr(benchmark, "REFERENCE_MANIFEST", manifest_path)
    monkeypatch.setattr(benchmark, "DATA_DIR", data)
    _patch_runtime(monkeypatch, [])
    args = _args(tmp_path / "report.json", language="en", minutes=4)
    benchmark.run_benchmark(args)
    pristine = json.loads(args.report.read_text(encoding="utf-8"))

    for mutation, message in [
        (lambda r: r["warmups"].append(r["warmups"][0]), "duplicates"),
        (lambda r: r["warmups"].clear(), "matching session warmup"),
        (lambda r: r["runs"][0].update(attempt=2), "attempt sequence"),
        (lambda r: r["runs"][0].update(attempt=True), "attempt sequence"),
        (
            lambda r: r["runs"].append({**r["runs"][0], "attempt": 2}),
            "after success",
        ),
        (
            lambda r: r["environment"]["hardware"].update(logical_cpu_count=True),
            "hardware identity",
        ),
        (
            lambda r: r["environment"]["hardware"].update(
                gpus=[{"index": 0, "name": "gpu", "memory_total_bytes": 1}] * 2
            ),
            "GPU identity",
        ),
        (
            lambda report: report["runs"][0].update({"run_id": "changed"}),
            "run_id",
        ),
        (
            lambda report: report["runs"][0]["reference_comparison"].update(
                {"edit_distance": 99}
            ),
            "error rate",
        ),
        (
            lambda report: report["warmups"][0].update(
                {
                    "repetition": False,
                    "run_id": "faster-whisper-en-4-project-slicing-False",
                }
            ),
            "warmup identity",
        ),
        (
            lambda report: report["runs"][0].pop("wall_seconds"),
            "runtime metrics",
        ),
        (
            lambda report: report["runs"][0].update({"rtf": False}),
            "runtime metrics",
        ),
        (
            lambda report: report["runs"][0].update(
                {"provider_stage_seconds": "invalid"}
            ),
            "runtime metrics",
        ),
    ]:
        changed = deepcopy(pristine)
        mutation(changed)
        write_json_atomic(args.report, changed)
        with pytest.raises(ValueError, match=message):
            benchmark.run_benchmark(args)

    changed = deepcopy(pristine)
    changed["reference_set"]["manifest_sha256"] = "f" * 64
    write_json_atomic(args.report, changed)
    with pytest.raises(ValueError, match="reference identity"):
        benchmark.run_benchmark(args)


def test_freeze_reference_set_is_stably_sorted(tmp_path: Path) -> None:
    manifest_path, data, samples_path, _value = _reference_tree(tmp_path)
    manifest, samples = _load(
        manifest_path,
        data,
        samples_path,
        {("zh", 4), ("en", 16)},
    )

    frozen = freeze_reference_set(manifest, samples)

    assert [(item["language"], item["minutes"]) for item in frozen["samples"]] == [
        ("en", 16),
        ("zh", 4),
    ]
