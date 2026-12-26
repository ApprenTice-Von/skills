from __future__ import annotations

import argparse
import gc
import platform
import subprocess
import sys
import time
import wave
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from benchmark import (
    DATA_DIR,
    DEFAULT_PROVIDERS,
    DEFAULT_REPETITIONS,
    EXECUTION_KEYS,
    LANGUAGES,
    MINUTES,
    PROVIDERS,
    REFERENCE_MANIFEST,
    ROOT,
    execution_overrides,
)
from benchmark.cohere import Cohere
from benchmark.metrics import (
    COMPARISON_POLICY,
    compare_reference,
    normalize_text,
    unit_digest,
)
from benchmark.reference import (
    freeze_reference_set,
    load_reference_manifest,
    load_reference_samples,
)
from benchmark.report import run_id, validate_config, write_report
from scripts.asr.cohere import add_execution_arguments
from scripts.io_utils import read_json
from scripts.model_identity import MODEL_REVISIONS


def wav_sample_count(path: Path) -> int:
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getframerate() != 16_000:
            raise ValueError(f"Benchmark sample must be mono 16 kHz PCM WAV: {path}")
        return stream.getnframes()


def wav_duration(path: Path) -> float:
    return wav_sample_count(path) / 16_000


def build_matrix(
    providers: Iterable[str] = DEFAULT_PROVIDERS,
    languages: Iterable[str] = LANGUAGES,
    minutes: Iterable[int] = MINUTES,
    repetitions: int = DEFAULT_REPETITIONS,
    *,
    batch_size: int | None = None,
    cpu_threads: int | None = None,
) -> list[dict[str, Any]]:
    options = {
        k: v
        for k, v in dict(batch_size=batch_size, cpu_threads=cpu_threads).items()
        if v is not None
    }
    runs: list[dict[str, Any]] = []
    selected_minutes = tuple(minutes)
    if any(minute not in MINUTES for minute in selected_minutes):
        raise ValueError("Invalid benchmark minutes")
    for provider in providers:
        for language in languages:
            for minute in selected_minutes:
                for repetition in range(1, repetitions + 1):
                    runs.append(
                        {
                            **options,
                            "provider": provider,
                            "language": language,
                            "minutes": minute,
                            "repetition": repetition,
                        }
                    )
    return runs


def environment() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "commit": commit,
        "model_revisions": MODEL_REVISIONS,
    }


def _canonical(items: list[Any], allowed: tuple[Any, ...], name: str) -> list[Any]:
    if any(item not in allowed for item in items):
        raise ValueError(f"Invalid benchmark {name}")
    return [item for item in allowed if item in items]


def resolve_config(
    args: argparse.Namespace, saved: dict[str, Any] | None = None
) -> dict[str, Any]:
    if saved is not None:
        saved = validate_config(saved)
    values: dict[str, Any] = {}
    for argument, field, allowed in (
        ("provider", "providers", PROVIDERS),
        ("language", "languages", LANGUAGES),
        ("minutes", "minutes", MINUTES),
    ):
        supplied = getattr(args, argument, None)
        if supplied is None:
            default = DEFAULT_PROVIDERS if field == "providers" else allowed
            values[field] = list(saved[field] if saved is not None else default)
        else:
            values[field] = _canonical(supplied, allowed, argument)
    repetitions = getattr(args, "repetitions", None)
    values["repetitions"] = (
        saved["repetitions"]
        if repetitions is None and saved is not None
        else DEFAULT_REPETITIONS
        if repetitions is None
        else repetitions
    )
    for key in EXECUTION_KEYS:
        value = getattr(args, key, None)
        if value is not None:
            values[key] = value
        elif saved is not None and key in saved:
            values[key] = saved[key]
    config = validate_config(values)
    if saved is not None and config != saved:
        raise ValueError(
            "Benchmark config differs from the existing report; use a new report path."
        )
    return config


def _load_references(
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[tuple[str, int], dict[str, Any]]]:
    manifest = load_reference_manifest(REFERENCE_MANIFEST)
    keys = {
        (language, minute)
        for language in config["languages"]
        for minute in config["minutes"]
    }
    references = load_reference_samples(
        manifest,
        keys,
        data_dir=DATA_DIR,
        normalize_units=normalize_text,
        unit_digest=unit_digest,
    )
    return manifest, references


def _measure_transcribe(
    model: Cohere, run: dict[str, Any], sample: Path
) -> dict[str, Any]:
    started = time.perf_counter()
    duration = wav_duration(sample)
    try:
        response = model.transcribe(sample)
    except Exception as exc:
        response = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    wall_seconds = time.perf_counter() - started
    return {
        **run,
        **response,
        "run_id": run_id(run),
        "model_configuration": model.config,
        "wall_seconds": wall_seconds,
        "audio_seconds": duration,
        "rtf": wall_seconds / duration,
    }


def _release_model(model: Cohere | None) -> None:
    if model is None:
        return
    gpu = model.gpu
    del model
    gc.collect()
    if gpu and "torch" in sys.modules:
        torch = sys.modules["torch"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    report_path: Path = args.report
    saved = read_json(report_path) if report_path.exists() else None
    if saved is not None and not isinstance(saved, dict):
        raise ValueError("Benchmark report must be a JSON object.")
    config = resolve_config(args, saved.get("config") if saved is not None else None)
    manifest, references = _load_references(config)
    reference_set = freeze_reference_set(manifest, references)
    if saved is not None:
        report = saved
        report.setdefault("warmups", [])
        report.setdefault("runs", [])
    else:
        report = {
            "config": config,
            "comparison_policy": COMPARISON_POLICY,
            "reference_set": reference_set,
            "environment": environment(),
            "warmups": [],
            "runs": [],
        }

    matrix = build_matrix(**config)
    succeeded = {
        item["run_id"] for item in report["runs"] if item.get("status") == "succeeded"
    }
    total = len(matrix)
    position = len(succeeded)
    print(f"共 {total} 项，已完成 {position} 项  |  {report_path}", flush=True)
    for provider in config["providers"]:
        provider_runs = [
            item
            for item in matrix
            if item["provider"] == provider and run_id(item) not in succeeded
        ]
        if not provider_runs:
            continue
        model: Cohere | None = None
        try:
            model = Cohere(provider, **execution_overrides(config))
            first = provider_runs[0]
            first_sample = DATA_DIR / f"{first['language']}-{first['minutes']}min.wav"
            warmup_run = {**first, "repetition": 0}
            print(f"预热 {provider}…", end="  ", file=sys.stderr, flush=True)
            try:
                model.prepare()
                warmup = _measure_transcribe(model, warmup_run, first_sample)
            except Exception as exc:
                warmup = {
                    **warmup_run,
                    "run_id": run_id(warmup_run),
                    "model_configuration": model.config,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            report["warmups"].append(warmup)
            write_report(report_path, report)
            if warmup.get("status") == "succeeded":
                print("预热完成", file=sys.stderr, flush=True)
            else:
                print(
                    f"预热失败  {warmup.get('error', '未知错误')}",
                    file=sys.stderr,
                    flush=True,
                )

            for run in provider_runs:
                position += 1
                print(
                    f"[{position}/{total}] {provider}  {run['language']} {run['minutes']} 分钟",
                    end="  ",
                    flush=True,
                )
                identifier = run_id(run)
                attempt = 1 + sum(
                    item["run_id"] == identifier for item in report["runs"]
                )
                reference = references[(run["language"], run["minutes"])]
                sample = DATA_DIR / f"{run['language']}-{run['minutes']}min.wav"
                if warmup.get("status") == "succeeded":
                    result = _measure_transcribe(model, run, sample)
                else:
                    result = {
                        **run,
                        "run_id": identifier,
                        "model_configuration": model.config,
                        "status": "failed",
                        "error": f"warmup failed: {warmup.get('error', 'unknown error')}",
                    }
                result["attempt"] = attempt
                result["audio_sha256"] = reference["audio_sha256"]
                if result.get("status") == "succeeded":
                    result["reference_comparison"] = compare_reference(
                        result["text"], reference["text"], run["language"]
                    )
                    succeeded.add(identifier)
                report["runs"].append(result)
                write_report(report_path, report)
                if result["status"] == "succeeded":
                    score = result["reference_comparison"]
                    peak = result.get("cuda_peak_reserved_mib")
                    suffix = f"  显存预留 {peak} MiB" if peak else ""
                    print(
                        f"{result['wall_seconds']:.1f}s  RTF {result['rtf']:.3f}  {score['metric'].upper()} {score['error_rate']:.2%}{suffix}",
                        flush=True,
                    )
                else:
                    print(f"失败  {result.get('error', '未知错误')}", flush=True)
        finally:
            _release_model(model)
            model = None
    write_report(report_path, report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Cohere transcription against fixed references."
    )
    parser.add_argument("--provider", action="append", choices=PROVIDERS)
    parser.add_argument("--language", action="append", choices=LANGUAGES)
    parser.add_argument("--minutes", action="append", type=int, choices=MINUTES)
    parser.add_argument("--repetitions", type=int)
    add_execution_arguments(parser)
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "benchmark" / "reports" / f"{date.today().isoformat()}.json",
    )
    args = parser.parse_args(argv)
    if args.repetitions is not None and args.repetitions < 1:
        parser.error("--repetitions must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_benchmark(args)
    pending = {run_id(item) for item in build_matrix(**report["config"])}
    pending.difference_update(
        item["run_id"] for item in report["runs"] if item["status"] == "succeeded"
    )
    if pending:
        print(f"Incomplete benchmark: {', '.join(sorted(pending))}", file=sys.stderr)
        return 1
    print(f"完成  |  {args.report.with_suffix('.md')}")
    return 0
