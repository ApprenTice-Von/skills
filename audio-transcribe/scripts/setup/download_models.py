from __future__ import annotations

import shutil
from pathlib import Path
from typing import Mapping, Sequence

from scripts.io_utils import create_staging_directory, write_json_atomic
from scripts.model_artifacts import model_has_required_files
from scripts.model_identity import IDENTITY_MARKER, installed_revision_matches
from scripts.process_logging import ProcessLogger, SetupError

DOWNLOAD_SCRIPT = (
    "import sys; "
    "from huggingface_hub import snapshot_download; "
    "snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[-1], allow_patterns=sys.argv[3:-1])"
)


def download_model(
    python: Path,
    repo_id: str,
    revision: str,
    model_dir: Path,
    required_files: Sequence[str],
    logger: ProcessLogger,
    env: Mapping[str, str],
) -> bool:
    if model_has_required_files(
        model_dir, required_files
    ) and installed_revision_matches(model_dir, repo_id, revision):
        return False

    model_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = create_staging_directory(
        model_dir.parent, prefix=f".{model_dir.name}."
    )
    backup_dir = model_dir.with_name(f".{model_dir.name}.old")
    try:
        logger.run(
            [
                python,
                "-c",
                DOWNLOAD_SCRIPT,
                repo_id,
                revision,
                *required_files,
                temporary_dir,
            ],
            f"Download model {repo_id}@{revision}",
            env=env,
        )
        if not model_has_required_files(temporary_dir, required_files):
            raise SetupError(f"Downloaded model is missing required files: {model_dir}")
        write_json_atomic(
            temporary_dir / IDENTITY_MARKER,
            {"repo": repo_id, "revision": revision},
        )
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        if model_dir.exists():
            model_dir.replace(backup_dir)
        try:
            temporary_dir.replace(model_dir)
        except Exception:
            if backup_dir.exists() and not model_dir.exists():
                backup_dir.replace(model_dir)
            raise
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if backup_dir.exists() and not model_dir.exists():
            backup_dir.replace(model_dir)
        raise
    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
    return True
