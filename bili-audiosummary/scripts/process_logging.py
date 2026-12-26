from __future__ import annotations

import logging
import os
import subprocess
import sys
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from pathlib import Path

LOGGER_NAME = "bili_audiosummary"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class SetupError(RuntimeError):
    pass


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


def create_timestamped_log_path(logs_dir: Path, prefix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return logs_dir / f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}.log"


def emit(
    logger: logging.Logger, message: str, *args: object, level: int = logging.INFO
) -> None:
    text = message % args if args else message
    logger.log(level, "%s", text)
    print(text, file=sys.stderr if level >= logging.WARNING else sys.stdout)


status = result = emit


def warning(logger: logging.Logger, message: str, *args: object) -> None:
    emit(logger, message, *args, level=logging.WARNING)


def error(logger: logging.Logger, message: str, *args: object) -> None:
    emit(logger, message, *args, level=logging.ERROR)


def report_failure(exc: BaseException, log_path: Path | None = None) -> None:
    if log_path is not None:
        get_logger(__name__).error("Process failed: %s", exc, exc_info=exc)
        print(f"Error: {exc}\nFull log: {log_path}", file=sys.stderr)
        return
    print(f"Error: {exc}", file=sys.stderr)


@contextmanager
def file_logging(log_path: Path) -> Iterator[Path]:
    resolved = Path(log_path).resolve()
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(resolved, encoding="utf-8")
    except OSError as exc:
        raise OSError(
            f"start log (log not created): {type(exc).__name__}: {exc} (path: {resolved})"
        ) from exc
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    targets = (
        (get_logger(), logging.DEBUG),
        (logging.getLogger("py.warnings"), logging.WARNING),
    )
    saved = [(lg, lg.level, lg.propagate) for lg, _ in targets]
    for lg, level in targets:
        lg.setLevel(level)
        lg.propagate = False
        lg.addHandler(handler)
    logging.captureWarnings(True)
    try:
        yield resolved
    finally:
        logging.captureWarnings(False)
        for lg, level, propagate in saved:
            lg.removeHandler(handler)
            lg.setLevel(level)
            lg.propagate = propagate
        handler.close()


def run_command(
    command: Sequence[str | os.PathLike[str]],
    description: str,
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    argv = [str(part) for part in command]
    log = get_logger("setup")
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
        "$ %s\n%s\n[exit %d]",
        subprocess.list2cmdline(argv),
        (completed.stdout or "").rstrip(),
        completed.returncode,
    )
    if completed.returncode != 0:
        raise SetupError(f"{description} failed.")
    return completed


def filesystem_cli(function: Callable[..., int]) -> Callable[..., int]:
    @wraps(function)
    def guarded(*args: object, **kwargs: object) -> int:
        try:
            return function(*args, **kwargs)
        except OSError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    return guarded
