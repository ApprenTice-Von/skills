from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from benchmark import EXECUTION_KEYS, LANGUAGES, MINUTES, PROVIDERS, execution_overrides
from scripts.io_utils import write_bytes_atomic, write_json_atomic


def run_id(run: dict[str, Any]) -> str:
    return "-".join(
        str(run[key]) for key in ("provider", "language", "minutes", "repetition")
    )


def _positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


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


def summarize(report: dict[str, Any]) -> str:
    reference_set = report.get("reference_set") or {}
    successful = [item for item in report["runs"] if item.get("status") == "succeeded"]
    for item in successful:
        if not isinstance(item.get("reference_comparison"), dict):
            raise ValueError(
                "Successful benchmark run is missing a reference comparison"
            )
    env = report.get("environment") or {}
    lines = [
        "# Audio transcription benchmark",
        "",
    ]
    if "manifest_sha256" in reference_set:
        lines += [
            f"Reference manifest SHA256: `{reference_set['manifest_sha256']}`",
            "",
        ]
    lines += [
        "Only successful runs are summarized.",
        "",
        "## Method",
        "",
        "Both models use native Cohere chunking. Wall time excludes warmup and scoring.",
        "",
        "Each provider loads its model once in-process, warms up on the first sample, and reuses the prepared model across its runs before releasing it.",
        "",
        "GPU runs record PyTorch peak allocated and reserved memory in JSON.",
        "",
    ]
    if env:
        lines += [
            "## Environment",
            "",
            f"- Platform: {env.get('platform', 'unknown')}",
            f"- Python: {env.get('python', 'unknown')}",
        ]
        if env.get("commit"):
            lines.append(f"- Commit: `{env['commit']}`")
        lines.append("")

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
