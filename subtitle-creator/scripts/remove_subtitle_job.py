from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from scripts.runtime_paths import RuntimePaths, add_data_dir_argument

from .process_logging import emit, get_logger
from .subtitle_job import (
    JOB_FILENAME,
    SHA256_PATTERN,
    ArgumentParser,
    SubtitleJobError,
    run_cli,
)


def remove_subtitle_job(job_path: Path, *, results_dir: Path | None = None) -> tuple[Path, bool]:
    if not job_path.is_absolute():
        raise SubtitleJobError("subtitle job path must be absolute")
    if job_path.name != JOB_FILENAME:
        raise SubtitleJobError(f"subtitle job path must end with {JOB_FILENAME}")

    job_dir = job_path.parent
    if job_dir.is_symlink() or job_dir.is_junction():
        raise SubtitleJobError("subtitle job directory must not be a link or junction")

    results_dir = (results_dir or RuntimePaths.resolve().results_dir).resolve()
    resolved_job_dir = job_dir.resolve()
    if (
        resolved_job_dir.parent != results_dir
        or SHA256_PATTERN.fullmatch(resolved_job_dir.name) is None
    ):
        raise SubtitleJobError(
            "subtitle job directory is outside the currently configured results directory"
        )

    if not resolved_job_dir.exists():
        return resolved_job_dir / JOB_FILENAME, False
    if not resolved_job_dir.is_dir():
        raise SubtitleJobError(f"subtitle job directory is not a directory: {resolved_job_dir}")

    shutil.rmtree(resolved_job_dir)
    return resolved_job_dir / JOB_FILENAME, True


def _handle(arguments: argparse.Namespace, paths: RuntimePaths) -> int:
    job_path, removed = remove_subtitle_job(
        Path(arguments.subtitle_job_path), results_dir=paths.results_dir
    )
    label = "removed_subtitle_job" if removed else "subtitle_job_absent"
    emit(get_logger(__name__), "%s: %s", label, job_path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Remove one subtitle job and all of its local artifacts.")
    parser.add_argument("subtitle_job_path", help="Absolute path to subtitle_job.json.")
    add_data_dir_argument(parser)
    return run_cli("remove-subtitle-job", parser, argv, _handle)


if __name__ == "__main__":
    raise SystemExit(main())
