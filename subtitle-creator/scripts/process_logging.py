from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

LOGGER_NAME = "subtitle_creator"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class SetupError(RuntimeError):
    pass


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


def emit(logger: logging.Logger, message: str, *args: object, level: int = logging.INFO) -> None:
    text = message % args if args else message
    logger.log(level, "%s", text)
    print(text, file=sys.stderr if level >= logging.WARNING else sys.stdout)


def create_log_path(logs_dir: Path, prefix: str) -> Path:
    return logs_dir / f"{prefix}-{datetime.now(UTC):%Y%m%d-%H%M%S-%f}-{uuid4().hex[:6]}.log"


@contextmanager
def open_log(log_path: Path) -> Iterator[Path]:
    resolved = Path(log_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(resolved, encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger, warnings_logger = get_logger(), logging.getLogger("py.warnings")
    prev = (logger.level, logger.propagate, warnings_logger.propagate)
    logger.setLevel(logging.DEBUG)
    logger.propagate = warnings_logger.propagate = False
    logger.addHandler(handler)
    warnings_logger.addHandler(handler)
    logging.captureWarnings(True)
    try:
        yield resolved
    finally:
        logging.captureWarnings(False)
        warnings_logger.removeHandler(handler)
        logger.removeHandler(handler)
        logger.setLevel(prev[0])
        logger.propagate, warnings_logger.propagate = prev[1], prev[2]
        handler.close()


def report_failure(exc: BaseException, log_path: Path) -> None:
    get_logger(__name__).error("Process failed: %s", exc, exc_info=exc)
    print(f"Error: {exc}\nFull log: {log_path}", file=sys.stderr)


def run_command(
    command: Sequence[str | os.PathLike[str]],
    description: str,
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    argv, log = [str(part) for part in command], get_logger("setup")
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        log.error("$ %s\n[failed to start: %s]", subprocess.list2cmdline(argv), exc)
        raise SetupError(f"{description} could not start.") from exc
    log.info(
        "$ %s\n%s[exit %d]",
        subprocess.list2cmdline(argv),
        (completed.stdout or "").rstrip(),
        completed.returncode,
    )
    if completed.returncode != 0:
        raise SetupError(f"{description} failed.")
    return completed
