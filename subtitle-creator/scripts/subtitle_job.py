from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, NoReturn

from scripts.process_logging import create_log_path, open_log, report_failure
from scripts.runtime_paths import RuntimePaths

from .subtitle_rendering import (
    subtitle_matches_normalized,
    validate_segment_timeline,
    validate_subtitle_options,
)
from .transcript_validation import SubtitleJobError, compare_normalized_correction

JOB_FILENAME = "subtitle_job.json"
NORMALIZED_FILENAME = "normalized_transcript.json"
BEFORE_CORRECTION_FILENAME = "normalized_transcript.before_correction.json"
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
JOB_KEYS = {
    "job_id",
    "status",
    "audio",
    "artifacts",
    "changed_segment_ids",
    "subtitle_options",
}


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise SubtitleJobError(message)


@dataclass(frozen=True)
class ValidatedArtifacts:
    normalized_path: Path
    baseline_path: Path
    baseline_digest: str
    subtitle_path: Path | None


@dataclass
class JobTranscripts:
    baseline: dict[str, Any]
    normalized: dict[str, Any]
    changed_segment_ids: list[int]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise SubtitleJobError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def parse_json_object(
    raw: bytes | str, path: Path, *, decimal_numbers: bool = False
) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_float=Decimal if decimal_numbers else float,
            parse_constant=lambda constant: (_ for _ in ()).throw(
                SubtitleJobError(f"invalid JSON constant: {constant}")
            ),
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise SubtitleJobError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(value, dict):
        raise SubtitleJobError(f"JSON root must be an object: {path}")
    return value


def read_json_object(path: Path, *, decimal_numbers: bool = False) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise SubtitleJobError(f"cannot read JSON object {path}: {error}") from error
    return parse_json_object(raw, path, decimal_numbers=decimal_numbers)


def read_verified_json_bytes(
    path: Path, expected_sha256: str, *, decimal_numbers: bool = True
) -> tuple[bytes, dict[str, Any]]:
    if not path.is_file():
        raise SubtitleJobError("before-correction artifact digest mismatch")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise SubtitleJobError(f"cannot read JSON object {path}: {error}") from error
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise SubtitleJobError("before-correction artifact digest mismatch")
    return raw, parse_json_object(raw, path, decimal_numbers=decimal_numbers)


def load_job(path: Path) -> dict[str, Any]:
    return read_json_object(path, decimal_numbers=True)


def transcript_json(value: Any) -> str:
    """序列化已验证的 JSON，保留 Decimal 的数值精度。"""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise SubtitleJobError("JSON numbers must be finite")
        return str(value)
    if isinstance(value, dict):
        return (
            "{"
            + ",".join(
                json.dumps(key, ensure_ascii=False) + ":" + transcript_json(item)
                for key, item in value.items()
            )
            + "}"
        )
    if isinstance(value, list):
        return "[" + ",".join(transcript_json(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def encode_json_bytes(value: Any) -> bytes:
    return (transcript_json(value) + "\n").encode("utf-8")


def atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    atomic_write_bytes(path, encode_json_bytes(value))


def require_sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise SubtitleJobError(f"{field} must be a lowercase SHA-256")
    return value


def require_absolute_path(value: object, field: str) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise SubtitleJobError(f"{field} must be an absolute path")
    return Path(value)


def require_job_artifact_path(value: object, field: str, job_dir: Path) -> Path:
    path = require_absolute_path(value, field)
    if not path.resolve().is_relative_to(job_dir.resolve()):
        raise SubtitleJobError(f"{field} escapes the job directory")
    return path


def validate_job_identity(
    job_path: Path,
    job: dict[str, Any],
    *,
    results_dir: Path | None = None,
) -> ValidatedArtifacts | None:
    if set(job) != JOB_KEYS:
        raise SubtitleJobError("subtitle job has an invalid top-level shape")
    if job["subtitle_options"] is not None:
        validate_subtitle_options(job["subtitle_options"])

    job_id = require_sha256(job.get("job_id"), "job_id")
    audio = job.get("audio")
    if not isinstance(audio, dict):
        raise SubtitleJobError("audio must be an object")
    if require_sha256(audio.get("id"), "audio.id") != job_id:
        raise SubtitleJobError("audio.id must match job_id")
    require_absolute_path(audio.get("path"), "audio.path")

    results_dir = results_dir or RuntimePaths.resolve().results_dir
    expected_path = (results_dir / job_id / JOB_FILENAME).resolve()
    if job_path.resolve() != expected_path:
        raise SubtitleJobError("job path does not match job_id")

    changed_ids = job.get("changed_segment_ids")
    if (
        not isinstance(changed_ids, list)
        or any(type(item) is not int or item < 0 for item in changed_ids)
        or len(changed_ids) != len(set(changed_ids))
    ):
        raise SubtitleJobError("changed_segment_ids must contain unique non-negative integers")

    status = job.get("status")
    if status == "transcription_unbound":
        if job.get("artifacts") is not None:
            raise SubtitleJobError("transcription_unbound job must not have artifacts")
        if changed_ids:
            raise SubtitleJobError("transcription_unbound job must not have changed segments")
        return None
    if status != "transcription_bound":
        raise SubtitleJobError(f"unsupported job status: {status}")

    artifacts = job.get("artifacts")
    if not isinstance(artifacts, dict):
        raise SubtitleJobError(f"{status} artifacts must be an object")
    if set(artifacts) != {
        "normalized_transcript",
        "before_correction",
        "before_correction_sha256",
        "subtitle",
    }:
        raise SubtitleJobError(f"{status} artifacts have invalid fields")
    normalized_path = require_job_artifact_path(
        artifacts["normalized_transcript"], "artifacts.normalized_transcript", job_path.parent
    )
    baseline_path = require_job_artifact_path(
        artifacts["before_correction"], "artifacts.before_correction", job_path.parent
    )
    baseline_digest = require_sha256(
        artifacts["before_correction_sha256"], "artifacts.before_correction_sha256"
    )
    subtitle_path: Path | None = None
    if artifacts["subtitle"] is not None:
        if job["subtitle_options"] is None:
            raise SubtitleJobError("subtitle artifact requires subtitle_options")
        subtitle_path = require_job_artifact_path(
            artifacts["subtitle"], "artifacts.subtitle", job_path.parent
        )
    return ValidatedArtifacts(normalized_path, baseline_path, baseline_digest, subtitle_path)


def validate_job(
    job_path: Path,
    job: dict[str, Any],
    *,
    results_dir: Path | None = None,
    allow_stale_derived: bool = False,
) -> JobTranscripts | None:
    artifacts = validate_job_identity(job_path, job, results_dir=results_dir)
    if artifacts is None:
        return None
    _, baseline = read_verified_json_bytes(artifacts.baseline_path, artifacts.baseline_digest)
    if not artifacts.normalized_path.is_file():
        raise SubtitleJobError("normalized transcript artifact is missing")
    normalized = read_json_object(artifacts.normalized_path, decimal_numbers=True)
    expected_changed_ids = compare_normalized_correction(baseline, normalized)
    validate_segment_timeline(normalized)
    transcripts = JobTranscripts(baseline, normalized, expected_changed_ids)
    if allow_stale_derived:
        return transcripts
    if job["changed_segment_ids"] != expected_changed_ids:
        raise SubtitleJobError("changed_segment_ids does not match normalized transcript")
    if artifacts.subtitle_path is None:
        return transcripts
    if not artifacts.subtitle_path.is_file():
        raise SubtitleJobError("subtitle artifact is missing")
    if not subtitle_matches_normalized(
        artifacts.subtitle_path,
        normalized,
        baseline,
        job["subtitle_options"],
        validated=True,
    ):
        raise SubtitleJobError(
            "subtitle artifact timeline or text does not match normalized transcript"
        )
    return transcripts


def publish_transcript(
    job_path: Path,
    job: dict[str, Any],
    *,
    baseline: dict[str, Any] | None = None,
    normalized_bytes: bytes | None = None,
    changed_segment_ids: list[int] | None = None,
    results_dir: Path | None = None,
) -> Path:
    job_dir = job_path.parent.resolve()
    normalized_path = job_dir / NORMALIZED_FILENAME
    if baseline is not None:
        validate_job_identity(job_path, job, results_dir=results_dir)
        compare_normalized_correction(baseline, baseline)
        validate_segment_timeline(baseline)
        baseline_bytes = encode_json_bytes(baseline)
        baseline_path = job_dir / BEFORE_CORRECTION_FILENAME
        atomic_write_bytes(baseline_path, baseline_bytes)
        atomic_write_bytes(normalized_path, baseline_bytes)
        new_job = {
            **job,
            "status": "transcription_bound",
            "changed_segment_ids": [],
            "artifacts": {
                "normalized_transcript": str(normalized_path),
                "before_correction": str(baseline_path),
                "before_correction_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
                "subtitle": None,
            },
        }
        atomic_write_json(job_path, new_job)
        return normalized_path

    if job["artifacts"] is None or normalized_bytes is None or changed_segment_ids is None:
        raise SubtitleJobError("editing requires a bound baseline and normalized transcript")
    atomic_write_bytes(normalized_path, normalized_bytes)
    new_job = {
        **job,
        "status": "transcription_bound",
        "changed_segment_ids": list(changed_segment_ids),
        "artifacts": {
            **job["artifacts"],
            "normalized_transcript": str(normalized_path),
            "subtitle": None,
        },
    }
    atomic_write_json(job_path, new_job)
    return normalized_path


def run_cli(
    prefix: str,
    parser: argparse.ArgumentParser,
    argv: list[str] | None,
    handler: Callable[[argparse.Namespace, RuntimePaths], int],
    *,
    validate_args: Callable[[argparse.Namespace], None] | None = None,
) -> int:
    try:
        arguments = parser.parse_args(argv)
        if validate_args is not None:
            validate_args(arguments)
    except SubtitleJobError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    paths = RuntimePaths.resolve(arguments.data_dir)
    log_path = create_log_path(paths.logs_dir, prefix)
    try:
        with open_log(log_path) as resolved_log:
            try:
                return handler(arguments, paths)
            except (OSError, SubtitleJobError, TypeError, ValueError) as error:
                report_failure(error, resolved_log)
                return 1
    except OSError as error:
        print(
            f"Error: start log (log not created): {type(error).__name__}: {error} "
            f"(path: {log_path.resolve()})",
            file=sys.stderr,
        )
        return 1
