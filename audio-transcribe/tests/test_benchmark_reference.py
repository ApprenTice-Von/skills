from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from typing import Any

import pytest

from benchmark import runner as benchmark
from benchmark.reference import (
    freeze_reference_set,
    load_reference_manifest,
    load_reference_samples,
)
from scripts.io_utils import sha256_file, write_json_atomic


def _write_wav(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * 160)
    return sha256_file(path)


def _reference_tree(
    root: Path, *, actual_samples: set[tuple[str, int]] | None = None
) -> tuple[Path, Path]:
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
    for key in all_samples:
        language, minute = key
        if key in actual_samples:
            digests[key] = _write_wav(data / f"{language}-{minute}min.wav")
        else:
            digests[key] = "0" * 64

    languages: dict[str, Any] = {}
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
    manifest_path = reference_root / "manifest.json"
    write_json_atomic(manifest_path, {"languages": languages})
    return manifest_path, data


def test_cumulative_references_load_and_validate_missing_or_empty(
    tmp_path: Path,
) -> None:
    manifest_path, data = _reference_tree(tmp_path)
    manifest = load_reference_manifest(manifest_path)
    samples = load_reference_samples(
        manifest,
        {("en", 4), ("en", 16)},
        data_dir=data,
        normalize_units=benchmark.normalize_text,
        unit_digest=benchmark.unit_digest,
    )
    assert samples[("en", 16)]["text"].startswith(samples[("en", 4)]["text"])
    assert (
        samples[("en", 16)]["units"][: len(samples[("en", 4)]["units"])]
        == samples[("en", 4)]["units"]
    )

    (manifest_path.parent / "zh" / "000-004.txt").unlink()
    with pytest.raises(ValueError, match="missing"):
        load_reference_samples(
            manifest,
            {("zh", 4)},
            data_dir=data,
            normalize_units=benchmark.normalize_text,
            unit_digest=benchmark.unit_digest,
        )

    (manifest_path.parent / "en" / "000-004.txt").write_text("...\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty after normalization"):
        load_reference_samples(
            manifest,
            {("en", 4)},
            data_dir=data,
            normalize_units=benchmark.normalize_text,
            unit_digest=benchmark.unit_digest,
        )


def test_fixed_references_match_all_samples_and_are_cumulative_prefixes() -> None:
    required_audio = [
        benchmark.DATA_DIR / f"{language}-{minute}min.wav"
        for language in benchmark.LANGUAGES
        for minute in benchmark.MINUTES
    ]
    if not all(path.is_file() for path in required_audio):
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


def test_orchestration_freezes_config_resumes_and_retries_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path, data = _reference_tree(tmp_path, actual_samples={("zh", 4)})
    monkeypatch.setattr(benchmark, "REFERENCE_MANIFEST", manifest_path)
    monkeypatch.setattr(benchmark, "DATA_DIR", data)
    monkeypatch.setattr(
        benchmark,
        "environment",
        lambda: {"platform": "test", "python": "3.12", "commit": None},
    )

    run_calls = 0

    class FakeCohere:
        def __init__(self, provider: str, **_options: object) -> None:
            self.provider = provider
            self.gpu = False
            self.config = {"batch_size": 8, "cpu_threads": 4}

        def prepare(self) -> None:
            pass

        def transcribe(self, _path: Path) -> dict[str, Any]:
            nonlocal run_calls
            run_calls += 1
            if run_calls == 2:
                raise RuntimeError("transient error")
            return {
                "status": "succeeded",
                "text": "zh reference through 4",
                "transcript_acceptance": "accepted",
                "provider_stage_seconds": 0.2,
            }

    monkeypatch.setattr(benchmark, "Cohere", FakeCohere)
    report_path = tmp_path / "report.json"
    args = argparse.Namespace(
        report=report_path,
        provider=["cohere"],
        language=["zh"],
        minutes=[4],
        repetitions=1,
    )
    monkeypatch.setattr(benchmark, "parse_args", lambda _argv: args)

    assert benchmark.main([]) == 1
    first = json.loads(report_path.read_text(encoding="utf-8"))
    assert first["runs"][0]["status"] == "failed"

    assert benchmark.main([]) == 0
    second = json.loads(report_path.read_text(encoding="utf-8"))
    assert [item["attempt"] for item in second["runs"]] == [1, 2]
    assert second["runs"][1]["status"] == "succeeded"

    calls_before_resume = run_calls
    resume_args = argparse.Namespace(
        report=report_path,
        provider=None,
        language=None,
        minutes=None,
        repetitions=None,
    )
    resumed = benchmark.run_benchmark(resume_args)
    assert resumed["runs"] == second["runs"]
    assert run_calls == calls_before_resume

    with pytest.raises(ValueError, match="config differs"):
        benchmark.run_benchmark(
            argparse.Namespace(
                report=report_path,
                provider=["cohere"],
                language=["en"],
                minutes=[4],
                repetitions=1,
            )
        )


def test_freeze_reference_set_is_stably_sorted(tmp_path: Path) -> None:
    manifest_path, data = _reference_tree(tmp_path)
    manifest = load_reference_manifest(manifest_path)
    samples = load_reference_samples(
        manifest,
        {("zh", 4), ("en", 16)},
        data_dir=data,
        normalize_units=benchmark.normalize_text,
        unit_digest=benchmark.unit_digest,
    )
    frozen = freeze_reference_set(manifest, samples)
    assert [(item["language"], item["minutes"]) for item in frozen["samples"]] == [
        ("en", 16),
        ("zh", 4),
    ]
