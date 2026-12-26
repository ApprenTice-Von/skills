from __future__ import annotations

import logging
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Callable, Iterator, Mapping, Sequence
from uuid import uuid4

LOGGER_NAME = "audio_transcribe"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_active_log_path: Path | None = None


class SetupError(RuntimeError):
    pass


class FilesystemFailure(OSError):
    def __init__(self, operation: str, path: Path, cause: OSError) -> None:
        super().__init__(
            cause.errno,
            f"{operation}: {type(cause).__name__}: {cause}",
            str(path.resolve()),
        )

    def __str__(self) -> str:
        return f"{self.strerror} (path: {self.filename})"


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


def create_timestamped_log_path(logs_dir: Path, prefix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return logs_dir / f"{prefix}-{stamp}-{uuid4().hex[:6]}.log"


@contextmanager
def configure_file_logging(log_path: Path, *, mode: str = "a") -> Iterator[Path]:
    global _active_log_path
    resolved = Path(log_path).resolve()
    if _active_log_path == resolved:
        yield resolved
        return
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(resolved, mode=mode, encoding="utf-8")
    except OSError as exc:
        raise FilesystemFailure("start log (log not created)", resolved, exc) from exc
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    root, warn = get_logger(), logging.getLogger("py.warnings")
    prev = (root.level, root.propagate, warn.propagate, _active_log_path)
    root.setLevel(logging.DEBUG)
    root.propagate = warn.propagate = False
    for target in (root, warn):
        target.addHandler(handler)
    logging.captureWarnings(True)
    _active_log_path = resolved
    try:
        yield resolved
    except BaseException as exc:
        get_logger(__name__).error("Process failed: %s", exc, exc_info=exc)
        raise
    finally:
        logging.captureWarnings(False)
        for target in (root, warn):
            target.removeHandler(handler)
        handler.close()
        root.setLevel(prev[0])
        root.propagate, warn.propagate, _active_log_path = prev[1:]


def run_logged(
    command: Sequence[str | os.PathLike[str]],
    description: str,
    *,
    logger: logging.Logger,
    log_path: Path,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    argv = [str(part) for part in command]
    cmd = subprocess.list2cmdline(argv)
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
        logger.error("$ %s\n[failed to start: %s]", cmd, exc)
        raise SetupError(f"{description} could not start. See {log_path}") from exc
    logger.info(
        "$ %s\n%s[exit %d]",
        cmd,
        (completed.stdout or "").rstrip(),
        completed.returncode,
    )
    if completed.returncode != 0:
        raise SetupError(f"{description} failed. See {log_path}")
    return completed


def filesystem_cli(function: Callable[..., int]) -> Callable[..., int]:
    @wraps(function)
    def guarded(*args, **kwargs) -> int:
        try:
            return function(*args, **kwargs)
        except OSError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    return guarded
