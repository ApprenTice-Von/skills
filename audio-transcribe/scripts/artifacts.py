from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from audio_transcribe_contract import (
    PUBLIC_SCHEMA_VERSION,
    ResultManifest,
    ResultValidationError,
    load_manifest,
    load_result,
)

from scripts.asr.alignment import AlignedTranscript
from scripts.asr.segmentation import build_sentence_segments
from scripts.io_utils import pretty_json_bytes, write_bytes_atomic
from scripts.process_logging import get_logger

logger = get_logger(__name__)


def matching_manifest(
    manifest_path: Path, *, audio: dict[str, Any], request: dict[str, Any]
) -> ResultManifest | None:
    """Reject manifests for another identity; return matching metadata if valid."""
    try:
        manifest = load_manifest(manifest_path)
    except ResultValidationError:
        return None
    if manifest["audio"] != audio or manifest["request"] != request:
        raise ResultValidationError(
            "Published result identity does not match current request."
        )
    return manifest


def publish_result(
    result_dir: Path,
    *,
    audio: dict[str, Any],
    request: dict[str, Any],
    alignment: AlignedTranscript,
    language: str,
    replace_existing: bool = False,
    existing_bundle_checked: bool = False,
) -> Path:
    """Publish transcript.json atomically, then manifest.json atomically."""
    manifest_path = result_dir / "manifest.json"
    if manifest_path.exists() and not replace_existing:
        raise ResultValidationError("A complete result manifest already exists.")
    if not existing_bundle_checked:
        previous = matching_manifest(manifest_path, audio=audio, request=request)
        if previous is not None:
            try:
                load_result(manifest_path, manifest=previous)
            except ResultValidationError:
                pass
            else:
                return manifest_path

    if not alignment.text.strip() or not alignment.items:
        raise ResultValidationError(
            "A complete transcription must contain text and timestamps."
        )
    if any(item.probability is not None for item in alignment.items):
        raise ResultValidationError(
            "Cohere timestamp items must have null probability."
        )

    segments = build_sentence_segments(alignment, language=language)
    if not segments:
        raise ResultValidationError(
            "A complete transcription must contain non-empty segments."
        )

    transcript = {
        "schema_version": PUBLIC_SCHEMA_VERSION,
        "audio_id": audio["id"],
        "config_digest": request["config_digest"],
        "provider": request["provider"],
        "language": language,
        "duration": audio["duration"],
        "segments": segments,
        "items": [
            {
                "text": item.text,
                "start": item.start,
                "end": item.end,
                "probability": item.probability,
            }
            for item in alignment.items
        ],
    }
    transcript_bytes = pretty_json_bytes(transcript) + b"\n"
    digest = hashlib.sha256(transcript_bytes).hexdigest()
    manifest_bytes = (
        pretty_json_bytes(
            {
                "schema_version": PUBLIC_SCHEMA_VERSION,
                "status": "complete",
                "audio": audio,
                "request": request,
                "artifacts": {"transcript": "transcript.json"},
                "artifact_sha256": {"transcript": digest},
            }
        )
        + b"\n"
    )
    transcript_path = result_dir / "transcript.json"
    write_bytes_atomic(transcript_path, transcript_bytes)
    write_bytes_atomic(manifest_path, manifest_bytes)
    logger.info(
        "Publication complete: audio_id=%s config_digest=%s digest=%s",
        audio["id"],
        request["config_digest"],
        digest,
    )
    return manifest_path
