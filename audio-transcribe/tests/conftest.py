import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

repo_root_text = str(REPO_ROOT)
if repo_root_text not in sys.path:
    sys.path.insert(0, repo_root_text)


@pytest.fixture
def installed_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Tiny marked installations for tests that mock inference, not validation."""
    from scripts.model_identity import MODEL_REVISIONS

    root = tmp_path / "models"
    for identity in MODEL_REVISIONS.values():
        directory = root / identity["logical_id"]
        directory.mkdir(parents=True)
        (directory / ".model_identity.json").write_text(
            json.dumps({key: identity[key] for key in ("repo", "revision")}),
            encoding="utf-8",
        )
        from scripts.model_identity import MODEL_FILES

        for filename in MODEL_FILES:
            (directory / filename).parent.mkdir(exist_ok=True)
            (directory / filename).write_bytes(b"fixture")
    monkeypatch.setattr("scripts.transcribe.MODELS_DIR", root)
    return root


@pytest.fixture
def workspace_tmp_path(tmp_path: Path) -> Path:
    return tmp_path
