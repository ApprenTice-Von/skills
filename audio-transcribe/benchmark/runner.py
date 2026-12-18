from __future__ import annotations

import argparse
import ctypes
import os
import platform
import subprocess
import sys
from datetime import date
from importlib.metadata import distributions
from pathlib import Path
from typing import Any, Iterable

from benchmark import (
    DATA_DIR,
    DEFAULT_PROVIDERS,
    DEFAULT_REPETITIONS,
    LANGUAGES,
    MINUTES,
    MODES,
    PROVIDERS,
    REFERENCE_MANIFEST,
    ROOT,
)
from benchmark.metrics import (
    COMPARISON_POLICY,
    compare_reference,
    compare_text,
    normalize_text,
    unit_digest,
)
from benchmark.reference import (
    freeze_reference_set,
    load_reference_manifest,
    load_reference_samples,
)
from benchmark.report import (
    run_id,
    validate_config,
    validate_hardware,
    validate_report_header,
    validate_results,
    write_report,
)
from benchmark.worker import WorkerSession, fresh_worker_directory
from scripts.io_utils import read_json
from scripts.model_identity import MODEL_REVISIONS


def build_matrix(
    providers: Iterable[str] = DEFAULT_PROVIDERS,
    languages: Iterable[str] = LANGUAGES,
    minutes: Iterable[int] = MINUTES,
    modes: Iterable[str] = MODES,
    repetitions: int = DEFAULT_REPETITIONS,
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    selected_minutes = tuple(minutes)
    if any(minute not in MINUTES for minute in selected_minutes):
        raise ValueError("Invalid benchmark minutes")
    selected_modes = tuple(modes)
    for provider in providers:
        for language in languages:
            for minute in selected_minutes:
                for repetition in range(1, repetitions + 1):
                    order = MODES if repetition % 2 else tuple(reversed(MODES))
                    runs.extend(
                        {
                            "provider": provider,
                            "language": language,
                            "minutes": minute,
                            "mode": mode,
                            "repetition": repetition,
                        }
                        for mode in order
                        if mode in selected_modes
                    )
    return runs


def _command(*args: str) -> str:
    return subprocess.run(
        args, cwd=ROOT, capture_output=True, text=True, timeout=5, check=True
    ).stdout.strip()


def _cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                value, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
                if str(value).strip():
                    return str(value).strip()
        except OSError:
            pass
    return (platform.processor() or platform.machine()).strip()


def _physical_memory_bytes() -> int:
    if sys.platform == "win32":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return int(status.total_physical)
    page_size = os.sysconf("SC_PAGE_SIZE")
    page_count = os.sysconf("SC_PHYS_PAGES")
    return int(page_size * page_count)


def _gpus() -> list[dict[str, Any]]:
    try:
        output = _command(
            "nvidia-smi",
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader,nounits",
        )
    except FileNotFoundError:
        return []
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Could not collect NVIDIA GPU identity") from exc
    devices = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",", 2)]
        if len(fields) != 3:
            raise RuntimeError("nvidia-smi returned an invalid GPU identity")
        index, name, memory_mib = fields
        devices.append(
            {
                "index": int(index),
                "name": name,
                "memory_total_bytes": int(memory_mib) * 1024 * 1024,
            }
        )
    return sorted(devices, key=lambda item: item["index"])


def hardware_identity() -> dict[str, Any]:
    return validate_hardware(
        {
            "cpu_model": _cpu_model(),
            "logical_cpu_count": os.cpu_count(),
            "physical_memory_bytes": _physical_memory_bytes(),
            "gpus": _gpus(),
        }
    )


def environment() -> dict[str, Any]:
    try:
        commit = _command("git", "rev-parse", "HEAD")
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {
        "hardware": hardware_identity(),
        "audit": {
            "platform": platform.platform(),
            "python": sys.version,
            "commit": commit,
            "dependencies": "\n".join(
                sorted(f"{dist.name}=={dist.version}" for dist in distributions())
            ),
            "model_revisions": MODEL_REVISIONS,
        },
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
        ("mode", "modes", MODES),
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
        samples_manifest_path=DATA_DIR / "samples.json",
        normalize_units=normalize_text,
        unit_digest=unit_digest,
    )
    return manifest, references


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    report_path: Path = args.report
    saved = (
        validate_report_header(read_json(report_path)) if report_path.exists() else None
    )
    config = resolve_config(args, saved["config"] if saved is not None else None)
    manifest, references = _load_references(config)
    reference_set = freeze_reference_set(manifest, references)
    if saved is not None:
        report = saved
        if report["reference_set"] != reference_set:
            raise ValueError(
                "Benchmark reference identity changed; use a new report path."
            )
        validate_results(report, references)
        if report["environment"]["hardware"] != hardware_identity():
            raise ValueError(
                "Benchmark hardware differs from the existing report; "
                "use a new report path."
            )
        print(
            "Benchmark hardware matches. Use a new report path if code, dependencies, "
            "or models changed.",
            file=sys.stderr,
        )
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
        session: WorkerSession | None = None
        try:
            for run in provider_runs:
                if session is None or not session.alive:
                    if session is not None:
                        session.close()
                    session = WorkerSession(provider)
                position += 1
                mode_label = (
                    "项目切片" if run["mode"] == "project-slicing" else "原生切片"
                )
                print(
                    f"[{position}/{total}] {provider}  {run['language']} {run['minutes']} 分钟  {mode_label}",
                    end="  ",
                    flush=True,
                )
                identifier = run_id(run)
                attempt = 1 + sum(
                    item["run_id"] == identifier for item in report["runs"]
                )
                reference = references[(run["language"], run["minutes"])]
                sample = DATA_DIR / f"{run['language']}-{run['minutes']}min.wav"
                warmup = session.ensure_warmup(
                    run,
                    sample,
                    fresh_worker_directory(
                        f"warmup-{provider}-{len(report['warmups']) + 1}"
                    ),
                )
                if not warmup.pop("already_prepared", False):
                    report["warmups"].append(warmup)
                    write_report(report_path, report)
                if warmup.get("status") == "succeeded":
                    result = session.run(
                        run,
                        sample,
                        fresh_worker_directory(f"{identifier}-attempt-{attempt}"),
                    )
                else:
                    result = {
                        **run,
                        "run_id": identifier,
                        "session_id": session.session_id,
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
                counterpart = next(
                    (
                        item
                        for item in report["runs"]
                        if item.get("status") == "succeeded"
                        and item["provider"] == run["provider"]
                        and item["language"] == run["language"]
                        and item["minutes"] == run["minutes"]
                        and item["repetition"] == run["repetition"]
                        and item["mode"] != run["mode"]
                    ),
                    None,
                )
                if result.get("status") == "succeeded" and counterpart is not None:
                    project = (
                        result if result["mode"] == "project-slicing" else counterpart
                    )
                    native = (
                        result if result["mode"] == "provider-native" else counterpart
                    )
                    project["output_comparison"] = compare_text(
                        project["text"], native["text"], run["language"]
                    )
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
                if not session.alive:
                    session.close()
                    session = None
        finally:
            if session is not None:
                session.close()
    write_report(report_path, report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare project slicing with provider-native transcription."
    )
    parser.add_argument("--provider", action="append", choices=PROVIDERS)
    parser.add_argument("--language", action="append", choices=LANGUAGES)
    parser.add_argument("--minutes", action="append", type=int, choices=MINUTES)
    parser.add_argument("--mode", action="append", choices=MODES)
    parser.add_argument("--repetitions", type=int)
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
