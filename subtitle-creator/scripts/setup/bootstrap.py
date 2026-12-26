from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from scripts.process_logging import (
    SetupError,
    create_log_path,
    emit,
    get_logger,
    open_log,
    report_failure,
    run_command,
)
from scripts.runtime_paths import RuntimePaths, add_data_dir_argument

CONTRACT_VERIFY_SNIPPET = (
    "import audio_transcribe_contract as c; "
    "err = getattr(c, 'ResultValidationError', None); "
    "ok = ("
    "type(getattr(c, 'PUBLIC_SCHEMA_VERSION', None)) is int "
    "and c.PUBLIC_SCHEMA_VERSION == 6 "
    "and callable(getattr(c, 'load_result', None)) "
    "and isinstance(getattr(c, 'TranscriptionResult', None), type) "
    "and isinstance(err, type) and issubclass(err, Exception)"
    "); "
    "raise SystemExit(0 if ok else 'audio_transcribe_contract schema 6 API check failed')"
)


def run_setup(root: Path | None = None, *, data_dir: Path | None = None) -> Path:
    root = (root or Path(__file__).resolve().parents[2]).resolve()
    paths = RuntimePaths.resolve(data_dir, root=root)
    paths.configure_uv(os.environ)
    log_path = create_log_path(paths.logs_dir, "setup")
    logger = get_logger("setup")
    try:
        log_ctx = open_log(log_path)
        resolved_log = log_ctx.__enter__()
    except OSError as exc:
        raise OSError(
            exc.errno,
            f"start log (log not created): {type(exc).__name__}: {exc} (path: {log_path.resolve()})",
        ) from exc
    try:
        try:
            emit(logger, "Full log: %s", resolved_log)
            emit(logger, "[1/2] Sync runtime dependencies")
            run_command(
                ["uv", "sync", "--python", "3.12", "--no-dev"],
                "Sync runtime dependencies",
                env=os.environ,
                cwd=root,
            )
            emit(logger, "[2/2] Verify transcription contract API")
            run_command(
                [
                    "uv",
                    "run",
                    "--python",
                    "3.12",
                    "--no-sync",
                    "python",
                    "-c",
                    CONTRACT_VERIFY_SNIPPET,
                ],
                "Verify transcription contract API",
                env=os.environ,
                cwd=root,
            )
            emit(logger, "Setup completed.")
            return resolved_log
        except Exception as exc:
            report_failure(exc, resolved_log)
            if not isinstance(exc, SetupError):
                raise SetupError(f"Setup failed. See {resolved_log}") from exc
            raise
    finally:
        log_ctx.__exit__(None, None, None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set up the Skill environment.")
    add_data_dir_argument(parser)
    args = parser.parse_args(argv)
    try:
        run_setup(data_dir=args.data_dir)
    except SetupError:
        return 1
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
