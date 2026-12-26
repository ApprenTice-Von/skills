import warnings
from pathlib import Path

from scripts.fetch_audio import YtDlpLogger
from scripts.process_logging import (
    error,
    file_logging,
    get_logger,
    report_failure,
    result,
    status,
    warning,
)


def test_file_logging_separates_terminal_and_file_logs(
    workspace_tmp_path: Path,
    capsys,
) -> None:
    log_path = workspace_tmp_path / "pipeline.log"

    with file_logging(log_path):
        logger = get_logger(__name__)
        logger.info("file only")
        status(logger, "status line")
        result(logger, "result line")
        warning(logger, "warning line")
        error(logger, "error line")

    terminal = capsys.readouterr()
    assert terminal.out == "status line\nresult line\n"
    assert terminal.err == "warning line\nerror line\n"
    log_text = log_path.read_text(encoding="utf-8")
    assert "file only" in log_text
    assert "status line" in log_text
    assert "result line" in log_text
    assert "warning line" in log_text
    assert "error line" in log_text


def test_ytdlp_logger_writes_to_file_without_terminal_output(
    workspace_tmp_path: Path,
    capsys,
) -> None:
    log_path = workspace_tmp_path / "fetch.log"

    with file_logging(log_path):
        logger = YtDlpLogger(get_logger("fetch_audio"))
        logger.debug("[BiliBili] Downloading webpage")
        logger.warning("third-party warning")
        logger.error("third-party error")

    terminal = capsys.readouterr()
    assert terminal.out == ""
    assert terminal.err == ""
    log_text = log_path.read_text(encoding="utf-8")
    assert "[BiliBili] Downloading webpage" in log_text
    assert "third-party warning" in log_text
    assert "third-party error" in log_text


def test_file_logging_captures_python_warnings_via_stdlib(
    workspace_tmp_path: Path,
    capsys,
) -> None:
    log_path = workspace_tmp_path / "warnings.log"
    original_showwarning = warnings.showwarning

    with file_logging(log_path):
        warnings.warn("audioread compatibility warning", FutureWarning, stacklevel=1)

    terminal = capsys.readouterr()
    assert terminal.out == ""
    assert terminal.err == ""
    assert "audioread compatibility warning" in log_path.read_text(encoding="utf-8")
    assert warnings.showwarning is original_showwarning


def test_report_failure_writes_traceback_to_log_only(
    workspace_tmp_path: Path,
    capsys,
) -> None:
    log_path = workspace_tmp_path / "pipeline.log"

    with file_logging(log_path) as active_log:
        try:
            raise RuntimeError("fatal detail")
        except RuntimeError as exc:
            report_failure(exc, active_log)

    terminal = capsys.readouterr()
    assert terminal.out == ""
    assert terminal.err.startswith("Error: fatal detail\n")
    assert "Traceback" not in terminal.err
    assert f"Full log: {log_path}" in terminal.err
    log_text = log_path.read_text(encoding="utf-8")
    assert "Traceback (most recent call last)" in log_text
    assert "RuntimeError: fatal detail" in log_text
