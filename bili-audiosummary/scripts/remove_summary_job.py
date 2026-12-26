from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import NoReturn

from scripts.config import SKILL_ROOT
from scripts.process_logging import (
    create_timestamped_log_path,
    file_logging,
    filesystem_cli,
    get_logger,
    report_failure,
    result,
)
from scripts.runtime_paths import RuntimePaths, add_data_dir_argument
from scripts.summary_job import (
    JOB_FILENAME,
    JobValidationError,
    require_configured_job_path,
)

logger = get_logger(__name__)


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise JobValidationError(message)


def remove_summary_job(
    job_path: Path, *, results_dir: Path | None = None
) -> tuple[Path, bool]:
    resolved_results_dir = (results_dir or RuntimePaths.resolve().results_dir).resolve()
    require_configured_job_path(job_path, resolved_results_dir)

    resolved_job_dir = job_path.parent.resolve()
    if not resolved_job_dir.exists():
        return resolved_job_dir / JOB_FILENAME, False
    if not resolved_job_dir.is_dir():
        raise JobValidationError(
            f"summary job directory is not a directory: {resolved_job_dir}"
        )

    shutil.rmtree(resolved_job_dir)
    return resolved_job_dir / JOB_FILENAME, True


@filesystem_cli
def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(
        description="Remove one summary job and all of its local artifacts."
    )
    parser.add_argument("summary_job_path", help="Absolute path to summary_job.json.")
    add_data_dir_argument(parser)
    try:
        args = parser.parse_args(argv)
    except JobValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    paths = RuntimePaths.resolve(args.data_dir, root=SKILL_ROOT)
    log_path = create_timestamped_log_path(paths.logs_dir, "remove")
    with file_logging(log_path) as active_log:
        try:
            job_path, removed = remove_summary_job(
                Path(args.summary_job_path), results_dir=paths.results_dir
            )
        except (OSError, JobValidationError, TypeError, ValueError) as exc:
            report_failure(exc, active_log)
            return 1
        label = "removed_summary_job" if removed else "summary_job_absent"
        result(logger, "%s: %s", label, job_path)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
