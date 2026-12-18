from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmark" / "data"
REFERENCE_MANIFEST = ROOT / "benchmark" / "references" / "manifest.json"

MODES = ("project-slicing", "provider-native")
PROVIDERS = DEFAULT_PROVIDERS = ("cohere", "cohere-nano")
LANGUAGES = ("zh", "en")
MINUTES = (4, 16, 64)
DEFAULT_REPETITIONS = 1
