from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmark" / "data"
REFERENCE_MANIFEST = ROOT / "benchmark" / "references" / "manifest.json"

PROVIDERS = DEFAULT_PROVIDERS = ("cohere", "cohere-nano")
EXECUTION_KEYS = ("batch_size", "cpu_threads")
LANGUAGES = ("zh", "en")
MINUTES = (4, 16, 64)
DEFAULT_REPETITIONS = 1


def execution_overrides(config: dict) -> dict[str, int]:
    return {key: config[key] for key in EXECUTION_KEYS if key in config}
