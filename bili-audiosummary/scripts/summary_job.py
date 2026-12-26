from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from scripts.utils import read_json, write_json_atomic

JOB_FILENAME = "summary_job.json"
VIDEO_ID_PATTERN = re.compile(r"BV[0-9A-Za-z]+(?:_p[1-9][0-9]*)?")
JOB_KEYS = {
    "status",
    "video",
    "resources",
    "transcript",
    "prompt",
    "error",
}
STABLE_STATUSES = {
    "preparing",
    "needs_transcription",
    "prompt_ready",
    "complete",
    "failed",
}


class JobValidationError(ValueError):
    pass


def relative_path(path: Path, base: Path) -> str:
    return path.resolve().relative_to(base.resolve()).as_posix()


def resolve_local_path(job_path: Path, value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise JobValidationError(f"{field} must be a non-empty relative path")
    raw_path = Path(value)
    if raw_path.is_absolute():
        raise JobValidationError(f"{field} must be relative to the job directory")
    job_dir = job_path.resolve().parent
    resolved = (job_dir / raw_path).resolve()
    if not resolved.is_relative_to(job_dir):
        raise JobValidationError(f"{field} escapes the job directory")
    return resolved


def _require_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise JobValidationError(f"{field} must be an object")
    return value


def validate_job(job_path: Path, payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != JOB_KEYS:
        raise JobValidationError("summary job has an invalid top-level shape")
    status = payload.get("status")
    if status not in STABLE_STATUSES:
        raise JobValidationError("summary job has an invalid status")

    video = _require_mapping(payload.get("video"), "video")
    for key in ("bvid", "title", "url"):
        if not isinstance(video.get(key), str) or not video[key]:
            raise JobValidationError(f"video.{key} must be a non-empty string")
    if VIDEO_ID_PATTERN.fullmatch(video["bvid"]) is None:
        raise JobValidationError("video.bvid must be a supported video directory name")

    resources = _require_mapping(payload.get("resources"), "resources")
    for key in ("fetch_manifest", "subtitle", "audio", "subtitle_skipped"):
        if key not in resources:
            raise JobValidationError(f"resources.{key} is missing")
    if not isinstance(resources["subtitle_skipped"], bool):
        raise JobValidationError("resources.subtitle_skipped must be boolean")
    resolve_local_path(
        job_path, resources["fetch_manifest"], "resources.fetch_manifest"
    )
    for key in ("subtitle", "audio"):
        value = resources[key]
        if value is not None:
            resolve_local_path(job_path, value, f"resources.{key}")

    transcript = payload.get("transcript")
    prompt = payload.get("prompt")
    error = payload.get("error")

    if status in {"preparing", "needs_transcription"}:
        if transcript is not None or prompt is not None:
            raise JobValidationError(
                f"{status} job must not contain transcript or prompt"
            )
        if error is not None:
            raise JobValidationError(f"{status} job must not contain an error")
        if status == "needs_transcription" and resources["audio"] is None:
            raise JobValidationError("needs_transcription job requires resources.audio")
    elif status in {"prompt_ready", "complete"}:
        transcript_payload = _require_mapping(transcript, "transcript")
        if set(transcript_payload) != {"source", "path"}:
            raise JobValidationError("transcript has an invalid shape")
        source = transcript_payload.get("source")
        if source in {"bilibili_subtitle", "audio_transcribe"}:
            resolve_local_path(
                job_path, transcript_payload.get("path"), "transcript.path"
            )
        else:
            raise JobValidationError("transcript.source is invalid")

        prompt_payload = _require_mapping(prompt, "prompt")
        if set(prompt_payload) != {"path", "summary_path"}:
            raise JobValidationError("prompt has an invalid shape")
        resolve_local_path(job_path, prompt_payload.get("path"), "prompt.path")
        resolve_local_path(
            job_path, prompt_payload.get("summary_path"), "prompt.summary_path"
        )
        if error is not None:
            raise JobValidationError(f"{status} job must not contain an error")
    else:
        if transcript is not None or prompt is not None:
            raise JobValidationError("failed job must not contain transcript or prompt")
        error_payload = _require_mapping(error, "error")
        if set(error_payload) != {"stage", "type", "message"}:
            raise JobValidationError("failed job error has an invalid shape")
        if not all(isinstance(error_payload[key], str) for key in error_payload):
            raise JobValidationError("failed job error fields must be strings")

    return payload


def load_job(job_path: Path) -> dict[str, Any]:
    job_path = job_path.resolve()
    if not job_path.is_file():
        raise JobValidationError(f"summary job does not exist: {job_path}")
    return validate_job(job_path, read_json(job_path))


def publish_job(job_path: Path, payload: dict[str, Any]) -> None:
    validate_job(job_path, payload)
    write_json_atomic(job_path, payload)


def require_configured_job_path(job_path: Path, results_dir: Path) -> None:
    if not job_path.is_absolute() or job_path.name != JOB_FILENAME:
        raise JobValidationError(
            "summary job must be an absolute summary_job.json path"
        )
    directory = job_path.parent
    if directory.is_symlink() or directory.is_junction():
        raise JobValidationError("summary job directory must not be a link or junction")
    resolved = directory.resolve()
    if (
        resolved.parent != results_dir.resolve()
        or VIDEO_ID_PATTERN.fullmatch(resolved.name) is None
    ):
        raise JobValidationError(
            "summary job is outside the currently configured results directory"
        )
