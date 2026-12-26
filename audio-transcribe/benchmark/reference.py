from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable

from benchmark import LANGUAGES, MINUTES
from scripts.io_utils import sha256_file


def load_reference_manifest(path: Path) -> dict[str, Any]:
    """Load the repository reference manifest and resolve part paths."""
    raw = path.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    root = path.parent
    languages: dict[str, Any] = {}
    for language in LANGUAGES:
        entry = manifest["languages"][language]
        parts = [
            {
                **part,
                "resolved_path": root / part["path"],
            }
            for part in entry["parts"]
        ]
        languages[language] = {"source": entry["source"], "parts": parts}
    return {
        "languages": languages,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "root": root,
    }


def load_reference_samples(
    manifest: dict[str, Any],
    samples: Iterable[tuple[str, int]],
    *,
    data_dir: Path,
    normalize_units: Callable[[str, str], list[str]],
    unit_digest: Callable[[list[str]], str],
) -> dict[tuple[str, int], dict[str, Any]]:
    """Build cumulative reference texts for the requested (language, minutes) samples."""
    requested = set(samples)
    if not requested or any(
        language not in LANGUAGES or minute not in MINUTES
        for language, minute in requested
    ):
        raise ValueError("Reference sample selection is invalid")

    result: dict[tuple[str, int], dict[str, Any]] = {}
    for language in LANGUAGES:
        language_minutes = sorted(
            minute for item_language, minute in requested if item_language == language
        )
        if not language_minutes:
            continue
        maximum = max(language_minutes)
        cumulative = ""
        for part in manifest["languages"][language]["parts"]:
            minute = part["through_minutes"]
            if minute > maximum:
                break
            path = Path(part["resolved_path"])
            if not path.is_file():
                raise ValueError(f"Reference part is missing: {path}")
            cumulative += path.read_text(encoding="utf-8")
            if minute not in language_minutes:
                continue
            units = normalize_units(cumulative, language)
            if not units:
                raise ValueError(
                    f"Reference text is empty after normalization: {language}-{minute}"
                )
            audio = data_dir / f"{language}-{minute}min.wav"
            if not audio.is_file():
                raise ValueError(f"Benchmark sample is missing: {audio}")
            result[(language, minute)] = {
                "language": language,
                "minutes": minute,
                "text": cumulative,
                "units": units,
                "audio_sha256": sha256_file(audio),
                "reference_sha256": unit_digest(units),
            }
    if set(result) != requested:
        raise ValueError("Unable to load all requested reference samples")
    return result


def freeze_reference_set(
    manifest: dict[str, Any], samples: dict[tuple[str, int], dict[str, Any]]
) -> dict[str, Any]:
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "samples": [
            {
                "language": item["language"],
                "minutes": item["minutes"],
                "audio_sha256": item["audio_sha256"],
                "reference_sha256": item["reference_sha256"],
            }
            for _, item in sorted(samples.items())
        ],
    }
