import logging
import sys
import warnings
from pathlib import Path

import pytest

from scripts.process_logging import (
    SetupError,
    emit,
    get_logger,
    open_log,
    report_failure,
    run_command,
)


def test_open_log_routes_console_and_captures_details(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_path = tmp_path / "process.log"
    with open_log(log_path):
        logger = get_logger(__name__)
        logger.info("file only")
        emit(logger, "result line")
        emit(logger, "warning line", level=logging.WARNING)
        emit(logger, "error line", level=logging.ERROR)

    terminal = capsys.readouterr()
    assert terminal.out == "result line\n"
    assert terminal.err == "warning line\nerror line\n"
    log_text = log_path.read_text(encoding="utf-8")
    for message in ("file only", "result line", "warning line", "error line"):
        assert message in log_text


def test_open_log_captures_python_warnings_and_restores_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_path = tmp_path / "warnings.log"
    original_showwarning = warnings.showwarning
    with open_log(log_path):
        warnings.warn("python warning", FutureWarning, stacklevel=1)

    terminal = capsys.readouterr()
    assert terminal.out == ""
    assert terminal.err == ""
    assert "python warning" in log_path.read_text(encoding="utf-8")
    assert warnings.showwarning is original_showwarning


def test_report_failure_writes_traceback_to_log_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_path = tmp_path / "failure.log"
    with open_log(log_path) as resolved:
        try:
            raise RuntimeError("fatal detail")
        except RuntimeError as exc:
            report_failure(exc, resolved)

    terminal = capsys.readouterr()
    assert terminal.out == ""
    assert terminal.err == f"Error: fatal detail\nFull log: {log_path.resolve()}\n"
    assert "Traceback" not in terminal.err
    assert "Traceback (most recent call last)" in log_path.read_text(encoding="utf-8")


def test_run_command_failure_output_stays_in_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_path = tmp_path / "setup.log"
    with (
        open_log(log_path),
        pytest.raises(SetupError, match="Sync dependencies"),
    ):
        run_command(
            [
                sys.executable,
                "-c",
                "import sys; print('private failure', file=sys.stderr); raise SystemExit(2)",
            ],
            "Sync dependencies",
        )

    terminal = capsys.readouterr()
    assert terminal.out == ""
    assert terminal.err == ""
    assert "private failure" in log_path.read_text(encoding="utf-8")
