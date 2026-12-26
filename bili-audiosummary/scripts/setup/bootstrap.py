from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from scripts.process_logging import (
    SetupError,
    file_logging,
    filesystem_cli,
    get_logger,
    report_failure,
    result,
    run_command,
    status,
)
from scripts.runtime_paths import add_data_dir_argument

logger = get_logger("setup")


def run_setup(root: Path | None = None, *, data_dir: Path | None = None) -> Path:
    from scripts.setup.environment import (
        SetupPaths,
        assert_python_312,
        configure_environment,
        create_log_path,
    )
    from scripts.setup.install_core import (
        resolve_packaged_ffmpeg,
        verify_contract,
        verify_core_imports,
        verify_ffmpeg_executables,
    )

    root = (root or Path(__file__).resolve().parents[2]).resolve()
    paths = SetupPaths.from_root(root, data_dir)
    configure_environment(paths, os.environ)
    with file_logging(create_log_path(paths)) as active_log:
        try:
            result(logger, "Full log: %s", active_log)
            assert_python_312(sys.version_info[:3], "Setup launcher")

            status(logger, "[1/2] Sync core dependencies")
            run_command(
                ["uv", "sync", "--python", "3.12", "--no-dev"],
                "Sync core dependencies",
                env=os.environ,
                cwd=root,
            )

            status(logger, "[2/2] Verify contract, core imports, and packaged ffmpeg")
            verify_contract(paths.venv_python, os.environ, cwd=paths.root)
            verify_core_imports(paths.venv_python, os.environ)
            ffmpeg, ffprobe = resolve_packaged_ffmpeg(
                paths.venv_python,
                os.environ,
                cwd=paths.root,
            )
            verify_ffmpeg_executables(ffmpeg, ffprobe)

            result(logger, "Setup completed.")
            return active_log
        except Exception as exc:
            report_failure(exc, active_log)
            if not isinstance(exc, SetupError):
                raise SetupError(f"Setup failed. See {active_log}") from exc
            raise


@filesystem_cli
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set up the Skill environment.")
    add_data_dir_argument(parser)
    args = parser.parse_args(argv)
    try:
        run_setup(data_dir=args.data_dir)
    except SetupError:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
