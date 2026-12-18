"""缓存可重建的音频解析信息；不认证公共转写结果。"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from scripts.io_utils import canonical_sha256, read_json, write_json_atomic


def audio_preparation_identity() -> dict[str, Any]:
    return {
        "sample_rate": 16000,
        "channels": "mono",
        "sample_format": "float32",
        "dependencies": {name: version(name) for name in ("faster-whisper", "av")},
    }


def load_input(path: Path, identity: dict[str, Any]) -> tuple[int, str | None] | None:
    try:
        value = read_json(path)
        if not isinstance(value, dict) or set(value) != {
            "identity",
            "sample_count",
            "reported_language",
            "digest",
        }:
            return None
        payload = {key: item for key, item in value.items() if key != "digest"}
        if (
            value["identity"] != identity
            or canonical_sha256(payload) != value["digest"]
        ):
            return None
        count, reported_language = value["sample_count"], value["reported_language"]
        if type(count) is not int or count <= 0:
            return None
        if "automatic_request" in identity:
            if (
                not isinstance(reported_language, str)
                or not reported_language.isalpha()
            ):
                return None
        elif reported_language is not None:
            return None
        return count, reported_language
    except (OSError, ValueError, TypeError, UnicodeError, json.JSONDecodeError):
        return None


def save_input(
    path: Path,
    identity: dict[str, Any],
    count: int,
    reported_language: str | None,
) -> None:
    payload = {
        "identity": identity,
        "sample_count": count,
        "reported_language": reported_language,
    }
    write_json_atomic(path, {**payload, "digest": canonical_sha256(payload)})
