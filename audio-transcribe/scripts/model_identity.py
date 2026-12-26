from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from scripts.asr.cohere import MODELS

IDENTITY_MARKER = ".model_identity.json"


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def model_has_required_files(model_dir: Path, filenames: Sequence[str]) -> bool:
    return model_dir.is_dir() and all(
        _nonempty_file(model_dir / filename) for filename in filenames
    )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate model identity field.")
        result[key] = value
    return result


def installed_revision_matches(directory: Path, repo: str, revision: str) -> bool:
    try:
        marker = json.loads(
            (directory / IDENTITY_MARKER).read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
        )
        return marker == {"repo": repo, "revision": revision}
    except (OSError, UnicodeError, ValueError):
        return False


def validate_installation(
    directory: Path,
    repo: str,
    revision: str,
    required: tuple[str, ...],
) -> dict[str, str]:
    expected = f"{repo}@{revision}"
    if not installed_revision_matches(directory, repo, revision):
        raise RuntimeError(
            f"Model identity marker missing, invalid or mismatched: {directory}; expected {expected}. Reinstall the model."
        )
    if not model_has_required_files(directory, required):
        raise RuntimeError(
            f"Model files missing, empty or incomplete: {directory}; expected {expected}. Reinstall the model."
        )
    return {"repo": repo, "revision": revision}


MODEL_FILES = (
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "alignment_tokenizer/tokenizer.json",
    "alignment_tokenizer/tokenizer_config.json",
)
MODEL_REVISIONS = {
    provider: dict(repo=f"CohereLabs/{name}", revision=revision, logical_id=name)
    for provider, (name, revision, _) in MODELS.items()
}
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def validate_model(provider: str, directory: Path) -> dict[str, str]:
    identity = provider_model_identity(provider)
    validate_installation(
        directory, identity["repo"], identity["revision"], required=MODEL_FILES
    )
    return identity


def provider_model_identity(provider: str) -> dict[str, Any]:
    try:
        return dict(MODEL_REVISIONS[provider])
    except KeyError as exc:
        raise ValueError(f"Unsupported provider: {provider}") from exc
