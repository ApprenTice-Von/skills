from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

from benchmark import EXECUTION_KEYS, LANGUAGES, MINUTES, PROVIDERS, execution_overrides
from benchmark.metrics import COMPARISON_POLICY
from scripts.io_utils import write_bytes_atomic, write_json_atomic

_REFERENCE_COMPARISON_FIELDS = {
    "metric",
    "hypothesis_units",
    "reference_units",
    "hypothesis_sha256",
    "reference_sha256",
    "hypothesis_punctuation",
    "reference_punctuation",
    "edit_distance",
    "error_rate",
}


def configuration_key(configuration: dict[str, Any]) -> str:
    return json.dumps(
        configuration, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def run_id(run: dict[str, Any]) -> str:
    return "-".join(
        str(run[key]) for key in ("provider", "language", "minutes", "repetition")
    )


def _valid_digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _valid_session_id(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def _valid_elapsed_seconds(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def validate_hardware(hardware: Any) -> dict[str, Any]:
    if (
        not isinstance(hardware, dict)
        or set(hardware)
        != {"cpu_model", "logical_cpu_count", "physical_memory_bytes", "gpus"}
        or not isinstance(hardware["cpu_model"], str)
        or not hardware["cpu_model"].strip()
        or not _positive_int(hardware["logical_cpu_count"])
        or not _positive_int(hardware["physical_memory_bytes"])
        or not isinstance(hardware["gpus"], list)
    ):
        raise ValueError("Benchmark hardware identity is invalid")
    previous = -1
    for gpu in hardware["gpus"]:
        if (
            not isinstance(gpu, dict)
            or set(gpu) != {"index", "name", "memory_total_bytes"}
            or type(gpu["index"]) is not int
            or gpu["index"] <= previous
            or not isinstance(gpu["name"], str)
            or not gpu["name"].strip()
            or not _positive_int(gpu["memory_total_bytes"])
        ):
            raise ValueError("Benchmark GPU identity is invalid or out of order")
        previous = gpu["index"]
    return hardware


def _validate_environment(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"hardware", "audit"}:
        raise ValueError(
            "Benchmark report environment is invalid; use a new report path."
        )
    validate_hardware(value["hardware"])
    audit = value["audit"]
    if (
        not isinstance(audit, dict)
        or set(audit)
        != {"platform", "python", "commit", "dependencies", "model_revisions"}
        or not isinstance(audit["platform"], str)
        or not isinstance(audit["python"], str)
        or not isinstance(audit["commit"], str | None)
        or not isinstance(audit["dependencies"], str | None)
        or not isinstance(audit["model_revisions"], dict)
    ):
        raise ValueError("Benchmark report audit information is invalid")
    return value


def _validate_model_configuration(
    provider: str, value: Any, **overrides: int
) -> dict[str, Any]:
    from benchmark.cohere import Cohere

    if (
        not isinstance(value, dict)
        or any(not _positive_int(value.get(k)) for k in EXECUTION_KEYS)
        or value != Cohere(provider, **overrides).config
    ):
        raise ValueError("Cohere configuration changed; use a new report path.")
    return value


def validate_config(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value).difference(EXECUTION_KEYS) != {
        "providers",
        "languages",
        "minutes",
        "repetitions",
    }:
        raise ValueError("Benchmark report config is invalid; use a new report path.")
    for field, allowed in (
        ("providers", PROVIDERS),
        ("languages", LANGUAGES),
        ("minutes", MINUTES),
    ):
        selected = value[field]
        if (
            not isinstance(selected, list)
            or not selected
            or selected != [item for item in allowed if item in selected]
            or len(selected) != len(set(selected))
        ):
            raise ValueError(
                f"Benchmark report config.{field} is not canonical; use a new report path."
            )
    if not all(_positive_int(v) for v in execution_overrides(value).values()):
        raise ValueError("Invalid benchmark execution parameters")
    if not _positive_int(value["repetitions"]):
        raise ValueError(
            "Benchmark report config.repetitions is invalid; use a new report path."
        )
    return value


def frozen_sample_keys(reference_set: Any) -> set[tuple[str, int]]:
    if not isinstance(reference_set, dict) or set(reference_set) != {
        "manifest_sha256",
        "samples",
    }:
        raise ValueError("Benchmark report reference_set is invalid")
    if not _valid_digest(reference_set["manifest_sha256"]):
        raise ValueError("Benchmark report reference manifest digest is invalid")
    samples = reference_set["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("Benchmark report reference_set samples are invalid")
    keys: list[tuple[str, int]] = []
    for sample in samples:
        if not isinstance(sample, dict) or set(sample) != {
            "language",
            "minutes",
            "audio_sha256",
            "reference_sha256",
        }:
            raise ValueError("Benchmark report reference sample is invalid")
        key = (sample["language"], sample["minutes"])
        if (
            sample["language"] not in LANGUAGES
            or not isinstance(sample["minutes"], int)
            or isinstance(sample["minutes"], bool)
            or sample["minutes"] not in MINUTES
            or not _valid_digest(sample["audio_sha256"])
            or not _valid_digest(sample["reference_sha256"])
        ):
            raise ValueError("Benchmark report reference sample identity is invalid")
        keys.append(key)
    if keys != sorted(set(keys)):
        raise ValueError("Benchmark report reference samples must be unique and sorted")
    return set(keys)


def _validate_comparison(value: Any, language: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _REFERENCE_COMPARISON_FIELDS:
        raise ValueError("Successful benchmark run has an invalid reference comparison")
    if value["metric"] != ("cer" if language == "zh" else "wer"):
        raise ValueError("Benchmark comparison metric does not match the language")
    count_fields = (
        "hypothesis_units",
        "reference_units",
        "hypothesis_punctuation",
        "reference_punctuation",
        "edit_distance",
    )
    if any(
        not isinstance(value[field], int)
        or isinstance(value[field], bool)
        or value[field] < 0
        for field in count_fields
    ):
        raise ValueError("Benchmark comparison counts must be non-negative integers")
    denominator = value["reference_units"]
    if not denominator:
        raise ValueError("Reference comparison has an empty reference")
    rate = value["error_rate"]
    if isinstance(rate, bool) or rate != value["edit_distance"] / denominator:
        raise ValueError("Benchmark comparison error rate is invalid")
    digest_fields = ("hypothesis_sha256", "reference_sha256")
    if any(not _valid_digest(value[field]) for field in digest_fields):
        raise ValueError("Benchmark comparison contains an invalid digest")
    return value


def _validate_entry(item: Any, config: dict[str, Any], *, warmup: bool) -> None:
    kind = "warmup" if warmup else "run"
    repetitions = range(1) if warmup else range(1, config["repetitions"] + 1)
    if (
        not isinstance(item, dict)
        or any(not _positive_int(v) for v in execution_overrides(item).values())
        or execution_overrides(item) != execution_overrides(config)
        or item.get("provider") not in config["providers"]
        or item.get("language") not in config["languages"]
        or type(item.get("minutes")) is not int
        or item["minutes"] not in config["minutes"]
        or "mode" in item
        or "output_comparison" in item
        or type(item.get("repetition")) is not int
        or item["repetition"] not in repetitions
        or item.get("status") not in ("succeeded", "failed")
        or not _valid_session_id(item.get("session_id"))
    ):
        raise ValueError(f"Benchmark {kind} identity is invalid")
    if item.get("run_id") != run_id(item):
        raise ValueError("Benchmark run_id does not match its identity")
    if {
        "peak_rss_bytes",
        "peak_gpu_memory_mb",
        "gpu_metric_unavailable_reason",
    }.intersection(item):
        raise ValueError(f"Benchmark {kind} contains removed resource metrics")
    if warmup or item["status"] == "failed":
        if "reference_comparison" in item:
            raise ValueError(f"Benchmark {kind} must not have a comparison")
    if item["status"] == "succeeded":
        if not isinstance(item.get("execution_identity"), dict) or not isinstance(
            item.get("provider_identity"), dict
        ):
            raise ValueError(f"Successful benchmark {kind} is missing audit identity")
        if item.get("transcript_acceptance") not in (
            "accepted",
            "alignment_error",
            "no_speech",
        ):
            raise ValueError(
                f"Successful benchmark {kind} has invalid transcript acceptance"
            )
        _validate_model_configuration(
            item["provider"],
            item.get("model_configuration"),
            **execution_overrides(config),
        )


def _session_key(item: dict[str, Any]) -> tuple[str, str, str]:
    return (
        item["provider"],
        item["session_id"],
        configuration_key(item["model_configuration"]),
    )


def validate_report_header(report: Any) -> dict[str, Any]:
    if not isinstance(report, dict) or set(report) != {
        "config",
        "comparison_policy",
        "reference_set",
        "environment",
        "warmups",
        "runs",
    }:
        raise ValueError(
            "Benchmark report structure is invalid; use a new report path."
        )
    if report["config"] is None:
        raise ValueError("Benchmark report config is invalid")
    if report["comparison_policy"] != COMPARISON_POLICY:
        raise ValueError(
            "Benchmark comparison policy differs from the current policy; "
            "use a new report path."
        )
    _validate_environment(report["environment"])
    if not isinstance(report["warmups"], list) or not isinstance(report["runs"], list):
        raise ValueError("Benchmark report runs are invalid")
    return report


def validate_results(
    report: dict[str, Any], references: dict[tuple[str, int], dict[str, Any]]
) -> None:
    config = report["config"]
    frozen = frozen_sample_keys(report["reference_set"])
    expected_samples = {
        (language, minute)
        for language in config["languages"]
        for minute in config["minutes"]
    }
    if frozen != expected_samples or set(references) != expected_samples:
        raise ValueError("Benchmark report reference_set does not match config")

    prepared = set()
    for item in report["warmups"]:
        _validate_entry(item, config, warmup=True)
        if item["status"] == "succeeded":
            session = _session_key(item)
            if session in prepared:
                raise ValueError(
                    "Benchmark warmup duplicates a prepared session configuration"
                )
            prepared.add(session)

    attempts: dict[str, int] = {}
    successful: set[str] = set()
    for item in report["runs"]:
        _validate_entry(item, config, warmup=False)
        language, minute, identifier = item["language"], item["minutes"], item["run_id"]
        if identifier in successful:
            raise ValueError("Benchmark run contains attempts after success")
        attempt = item.get("attempt")
        if not _positive_int(attempt) or attempt != attempts.get(identifier, 0) + 1:
            raise ValueError("Benchmark run attempt sequence is invalid")
        attempts[identifier] = item["attempt"]
        reference_item = references[(language, minute)]
        if item.get("audio_sha256") != reference_item["audio_sha256"]:
            raise ValueError(
                "Benchmark run audio identity does not match reference_set"
            )
        if item["status"] == "succeeded":
            if not isinstance(item.get("text"), str):
                raise ValueError("Successful benchmark run is missing text")
            if any(
                not _valid_elapsed_seconds(item.get(field))
                for field in ("wall_seconds", "rtf", "provider_stage_seconds")
            ):
                raise ValueError("Successful benchmark run has invalid runtime metrics")
            if _session_key(item) not in prepared:
                raise ValueError(
                    "Successful benchmark run has no matching session warmup"
                )
            comparison = _validate_comparison(
                item.get("reference_comparison"), language
            )
            if comparison["reference_sha256"] != reference_item["reference_sha256"]:
                raise ValueError(
                    "Benchmark run reference comparison has the wrong identity"
                )
            successful.add(identifier)


def summarize(report: dict[str, Any]) -> str:
    reference_set = report.get("reference_set")
    frozen_sample_keys(reference_set)
    if not isinstance(reference_set, dict):
        raise ValueError("Benchmark report reference_set is invalid")
    identities = {
        (item["language"], item["minutes"]): item for item in reference_set["samples"]
    }
    successful = [item for item in report["runs"] if item.get("status") == "succeeded"]
    for item in successful:
        comparison = _validate_comparison(
            item.get("reference_comparison"), item["language"]
        )
        identity = identities.get((item["language"], item["minutes"]))
        if (
            identity is None
            or comparison["reference_sha256"] != identity["reference_sha256"]
        ):
            raise ValueError(
                "Successful benchmark run reference comparison has the wrong identity"
            )
    hardware = _validate_environment(report.get("environment"))["hardware"]
    memory_gib = hardware["physical_memory_bytes"] / 1024**3
    gpu_lines = [
        f"- GPU {gpu['index']}: {gpu['name']} "
        f"({gpu['memory_total_bytes'] / 1024**3:.2f} GiB total)"
        for gpu in hardware["gpus"]
    ] or ["- GPU: none detected"]
    lines = [
        "# Audio transcription benchmark",
        "",
        f"Reference manifest SHA256: `{reference_set['manifest_sha256']}`",
        "",
        "Only successful runs are summarized.",
        "",
        "## Method",
        "",
        "Both models use native Cohere chunking. Wall time excludes warmup and scoring.",
        "",
        "Each provider uses a persistent worker process. Every model configuration is warmed with the same sample immediately before its first measured run in that worker session, and the prepared model is then reused.",
        "",
        "GPU runs record PyTorch peak allocated and reserved memory in JSON. Device totals below describe hardware capacity.",
        "",
        "## Test device",
        "",
        f"- CPU: {hardware['cpu_model']} ({hardware['logical_cpu_count']} logical cores)",
        f"- Physical memory: {memory_gib:.2f} GiB total",
        *gpu_lines,
        "",
    ]
    for provider in PROVIDERS:
        rows = [item for item in successful if item["provider"] == provider]
        if not rows:
            continue
        lines += [f"## {provider}", ""]
        settings = rows[0].get("model_configuration")
        if settings:
            lines += [
                f"Batch size {settings['batch_size']} · CPU threads {settings['cpu_threads']}",
                "",
            ]
        lines += [
            "| Language | Minutes | Runs | Wall time | RTF | Provider stage | Reference CER/WER | Punctuation (hypothesis/reference) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for language in LANGUAGES:
            for minute in MINUTES:
                selected = [
                    item
                    for item in rows
                    if item["language"] == language and item["minutes"] == minute
                ]
                if not selected:
                    continue
                wall = statistics.median(item["wall_seconds"] for item in selected)
                rtf = statistics.median(item["rtf"] for item in selected)
                stage = statistics.median(
                    item["provider_stage_seconds"] for item in selected
                )
                comparisons = [item["reference_comparison"] for item in selected]
                rate = statistics.median(item["error_rate"] for item in comparisons)
                punctuation = statistics.median(
                    item["hypothesis_punctuation"] for item in comparisons
                )
                reference = comparisons[0]["reference_punctuation"]
                count = (
                    str(len(selected))
                    if len(selected) == 1
                    else f"{len(selected)} (median)"
                )
                lines.append(
                    f"| {language} | {minute} | {count} | {wall:.3f}s | {rtf:.4f} | "
                    f"{stage:.3f}s | {rate:.3%} | {punctuation:g}/{reference} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def write_report(path: Path, report: dict[str, Any]) -> None:
    write_json_atomic(path, report)
    write_bytes_atomic(path.with_suffix(".md"), summarize(report).encode("utf-8"))
