from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from scripts.process_logging import get_logger, warning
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
SKILL_DIR = Path(__file__).resolve().parents[1]
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
JOB_KEYS = {
    "job_id",
    "status",
    "audio",
    "artifacts",
    "changed_segment_ids",
    "subtitle_options",
}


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


def read_json_object(path: Path, *, decimal_numbers: bool = False) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_float=Decimal if decimal_numbers else float,
            parse_constant=lambda constant: (_ for _ in ()).throw(
                SubtitleJobError(f"invalid JSON constant: {constant}")
            ),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SubtitleJobError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(value, dict):
        raise SubtitleJobError(f"JSON root must be an object: {path}")
    return value


def load_job(path: Path) -> dict[str, Any]:
    return read_json_object(path, decimal_numbers=True)


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=path.parent,
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(transcript_json(value))
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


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
) -> None:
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
        return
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
    for field in ("normalized_transcript", "before_correction"):
        require_job_artifact_path(artifacts[field], f"artifacts.{field}", job_path.parent)
    require_sha256(artifacts["before_correction_sha256"], "artifacts.before_correction_sha256")
    if artifacts["subtitle"] is not None:
        if job["subtitle_options"] is None:
            raise SubtitleJobError("subtitle artifact requires subtitle_options")
        require_job_artifact_path(artifacts["subtitle"], "artifacts.subtitle", job_path.parent)


def validate_job(
    job_path: Path,
    job: dict[str, Any],
    *,
    results_dir: Path | None = None,
    allow_stale_derived: bool = False,
) -> JobTranscripts | None:
    validate_job_identity(job_path, job, results_dir=results_dir)
    if job["status"] == "transcription_unbound":
        return
    artifacts = job["artifacts"]
    changed_ids = job["changed_segment_ids"]
    job_dir = job_path.parent
    normalized_path = require_job_artifact_path(
        artifacts.get("normalized_transcript"), "artifacts.normalized_transcript", job_dir
    )
    baseline_path = require_job_artifact_path(
        artifacts.get("before_correction"), "artifacts.before_correction", job_dir
    )
    baseline_digest = require_sha256(
        artifacts.get("before_correction_sha256"), "artifacts.before_correction_sha256"
    )
    if not baseline_path.is_file() or sha256_file(baseline_path) != baseline_digest:
        raise SubtitleJobError("before-correction artifact digest mismatch")
    if not normalized_path.is_file():
        raise SubtitleJobError("normalized transcript artifact is missing")
    baseline = read_json_object(baseline_path, decimal_numbers=True)
    normalized = read_json_object(normalized_path, decimal_numbers=True)
    expected_changed_ids = compare_normalized_correction(baseline, normalized)
    validate_segment_timeline(baseline)
    validate_segment_timeline(normalized)
    transcripts = JobTranscripts(baseline, normalized, expected_changed_ids)
    if allow_stale_derived:
        return transcripts
    if changed_ids != expected_changed_ids:
        raise SubtitleJobError("changed_segment_ids does not match normalized transcript")
    recorded_subtitle = artifacts.get("subtitle")
    if recorded_subtitle is None:
        return transcripts
    subtitle_path = require_job_artifact_path(recorded_subtitle, "artifacts.subtitle", job_dir)
    if not subtitle_path.is_file():
        raise SubtitleJobError("subtitle artifact is missing")
    if not subtitle_matches_normalized(
        subtitle_path, normalized, baseline, job["subtitle_options"]
    ):
        raise SubtitleJobError(
            "subtitle artifact timeline or text does not match normalized transcript"
        )
    return transcripts


def publish_transcript(
    job_path: Path,
    job: dict[str, Any],
    baseline_bytes: bytes | None = None,
    *,
    normalized_bytes: bytes | None = None,
    results_dir: Path | None = None,
) -> Path:
    validate_job_identity(job_path, job, results_dir=results_dir)
    old_artifacts = job["artifacts"]
    old_paths = (
        [Path(old_artifacts[field]) for field in ("before_correction", "normalized_transcript")]
        if old_artifacts is not None
        else []
    )
    if baseline_bytes is None:
        if old_artifacts is None or normalized_bytes is None:
            raise SubtitleJobError("editing requires a bound baseline and normalized transcript")
        # 编辑复用不可变基准；只有显式绑定才替换基准。
        baseline_path = Path(old_artifacts["before_correction"])
        baseline_digest = old_artifacts["before_correction_sha256"]
        old_paths = [path for path in old_paths if path != baseline_path]
    else:
        baseline_path = None
        baseline_digest = hashlib.sha256(baseline_bytes).hexdigest()
    # 新工作副本先写入独立目录，最后原子切换 job 引用。
    snapshot_dir = _create_snapshot_directory(job_path.parent)
    normalized_path = snapshot_dir / NORMALIZED_FILENAME
    files = [(normalized_path, baseline_bytes if normalized_bytes is None else normalized_bytes)]
    if baseline_bytes is not None:
        baseline_path = snapshot_dir / BEFORE_CORRECTION_FILENAME
        files.insert(0, (baseline_path, baseline_bytes))
    assert baseline_path is not None
    candidate_paths = [path for path, _ in files]
    try:
        for path, content in files:
            assert content is not None
            with path.open("wb") as target:
                target.write(content)
                target.flush()
                os.fsync(target.fileno())
        new_job = {
            **job,
            "status": "transcription_bound",
            "changed_segment_ids": [],
            "artifacts": {
                "normalized_transcript": str(normalized_path),
                "before_correction": str(baseline_path),
                "before_correction_sha256": baseline_digest,
                "subtitle": None,
            },
        }
        transcripts = validate_job(
            job_path, new_job, results_dir=results_dir, allow_stale_derived=True
        )
        assert transcripts is not None
        new_job["changed_segment_ids"] = transcripts.changed_segment_ids
    except BaseException:
        # 清理失败只记录警告，保留原始发布异常。
        _cleanup_transcript_files(job_path.parent, candidate_paths)
        raise
    try:
        atomic_write_json(job_path, new_job)
    except BaseException:
        # 原子替换后仍可能抛异常；以磁盘声明确认引用，不能凭异常判断未提交。
        try:
            persisted_job = load_job(job_path)
            validate_job_identity(job_path, persisted_job, results_dir=results_dir)
        except (OSError, ValueError, TypeError) as error:
            warning(
                get_logger(__name__),
                "cannot confirm transcript publication for %s; keeping both snapshots: %s",
                job_path,
                error,
            )
        else:
            if persisted_job == new_job:
                _cleanup_transcript_files(job_path.parent, old_paths)
            elif persisted_job == job:
                _cleanup_transcript_files(job_path.parent, candidate_paths)
            else:
                warning(
                    get_logger(__name__),
                    "cannot confirm transcript publication for %s; keeping both snapshots",
                    job_path,
                )
        raise
    # job 已提交；旧快照清理失败不能回滚或删除当前快照。
    _cleanup_transcript_files(job_path.parent, old_paths)
    return normalized_path


def _cleanup_transcript_files(job_dir: Path, paths: list[Path]) -> None:
    directories: set[Path] = set()
    for path in paths:
        try:
            directory = path.parent
            # 只删除本任务直接子目录内的受管文件，不递归删除用户附加内容。
            if (
                path.name not in {BEFORE_CORRECTION_FILENAME, NORMALIZED_FILENAME}
                or re.fullmatch(r"transcript-[0-9a-f]{32}", directory.name) is None
                or directory.parent != job_dir.resolve()
                or directory.is_symlink()
                or directory.is_junction()
                or directory.resolve().parent != job_dir.resolve()
                or path.is_symlink()
                or path.is_junction()
            ):
                continue
            path.unlink(missing_ok=True)
            directories.add(directory)
        except OSError as error:
            warning(get_logger(__name__), "cannot clean transcript artifact %s: %s", path, error)
    for directory in directories:
        try:
            # 基准或用户文件仍在使用这个目录时，无需尝试删除。
            if not any(directory.iterdir()):
                directory.rmdir()
        except FileNotFoundError:
            pass
        except OSError as error:
            warning(
                get_logger(__name__), "cannot clean transcript directory %s: %s", directory, error
            )


def _create_snapshot_directory(parent: Path) -> Path:
    for _ in range(10):
        path = parent / f"transcript-{uuid4().hex}"
        try:
            # Windows 继承父目录 ACL，避免 0o700 排除沙箱身份；POSIX 保持私有权限。
            path.mkdir(mode=0o777 if os.name == "nt" else 0o700)
        except FileExistsError:
            continue
        return path.resolve()
    raise FileExistsError(f"cannot create a unique transcript directory under {parent}")
