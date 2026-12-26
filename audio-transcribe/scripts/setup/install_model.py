from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Callable, Sequence

from scripts.dependency_policy import COHERE_IMPORTS, TORCH_IMPORTS
from scripts.import_compat import probe_statement
from scripts.io_utils import create_staging_directory, write_json_atomic
from scripts.model_identity import (
    IDENTITY_MARKER,
    MODEL_FILES,
    MODEL_REVISIONS,
    installed_revision_matches,
    model_has_required_files,
)
from scripts.process_logging import (
    SetupError,
    configure_file_logging,
    create_timestamped_log_path,
    filesystem_cli,
    get_logger,
    run_logged,
)
from scripts.runtime_paths import add_data_dir_argument
from scripts.setup.bootstrap import (
    SetupPaths,
    _step,
    assert_python_312,
    configure_environment,
    read_python_version,
    verify_cuda_environment,
)

Downloader = Callable[..., object]


def _snapshot_download(
    *, repo_id: str, revision: str, local_dir: Path, allow_patterns: Sequence[str]
) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(local_dir),
        allow_patterns=list(allow_patterns),
    )


def download_model(
    repo_id: str,
    revision: str,
    model_dir: Path,
    required_files: Sequence[str],
    *,
    downloader: Downloader | None = None,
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
    download_fn = downloader or _snapshot_download
    try:
        download_fn(
            repo_id=repo_id,
            revision=revision,
            local_dir=temporary_dir,
            allow_patterns=list(required_files),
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


def run_model_setup(
    model: str, root: Path | None = None, *, data_dir: Path | None = None
) -> Path:
    root = root or Path(__file__).resolve().parents[2]
    paths = SetupPaths.from_root(root, data_dir)
    configure_environment(paths, os.environ)
    log_path = create_timestamped_log_path(paths.logs_dir, "setup")
    logger = get_logger("setup")
    python = Path(sys.executable).resolve()
    with configure_file_logging(log_path) as active_log:
        print(f"Full log: {active_log}")
        if python != paths.venv_python.resolve():
            raise SetupError(
                "Run model setup with "
                rf"uv run --no-sync python -m scripts.setup.install_model --model {model}"
            )
        if model not in MODEL_REVISIONS:
            raise SetupError(f"Unsupported model: {model}")
        identity = MODEL_REVISIONS[model]
        _step(logger, 1, 2, "Verify Cohere environment")
        assert_python_312(
            read_python_version(python, logger=logger, log_path=active_log),
            "Existing .venv",
        )
        if model == "cohere":
            verify_cuda_environment(python, logger=logger, log_path=active_log)
        else:
            run_logged(
                [python, "-c", probe_statement(TORCH_IMPORTS + COHERE_IMPORTS)],
                "Verify Cohere imports",
                logger=logger,
                log_path=active_log,
                env=os.environ,
            )
        _step(logger, 2, 2, f"Download and verify {model}")
        download_model(
            identity["repo"],
            identity["revision"],
            paths.models_dir / identity["logical_id"],
            MODEL_FILES,
        )
        print(f"{model} model setup completed.")
        return active_log


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download local ASR models.")
    parser.add_argument(
        "--model",
        required=True,
        choices=tuple(MODEL_REVISIONS),
        help="Model family to download.",
    )
    add_data_dir_argument(parser)
    return parser.parse_args(argv)


@filesystem_cli
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_model_setup(args.model, data_dir=args.data_dir)
    except SetupError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
