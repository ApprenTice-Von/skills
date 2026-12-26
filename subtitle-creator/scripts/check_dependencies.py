from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.process_logging import (
    create_log_path,
    emit,
    get_logger,
    open_log,
    report_failure,
)
from scripts.runtime_paths import RuntimePaths, add_data_dir_argument

SKILL_NAME = "subtitle-creator"
SETUP_COMMAND = r".\scripts\setup\setup_windows.bat"


def _item(
    check_id: str,
    status: str,
    expected: str,
    actual: str,
    message: str,
    fix: str = "",
) -> dict[str, str]:
    return {
        "id": check_id,
        "status": status,
        "expected": expected,
        "actual": actual,
        "message": message,
        "fix": fix,
    }


def _run(command: list[str]) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return (
            completed.returncode,
            (completed.stdout or "").strip(),
            (completed.stderr or "").strip(),
        )
    except OSError as exc:
        return 1, "", str(exc)


def _check_contract() -> dict[str, str]:
    expected = "audio_transcribe_contract: PUBLIC_SCHEMA_VERSION=6, load_result, TranscriptionResult, ResultValidationError"
    try:
        contract = importlib.import_module("audio_transcribe_contract")
        if (
            type(getattr(contract, "PUBLIC_SCHEMA_VERSION", None)) is not int
            or contract.PUBLIC_SCHEMA_VERSION != 6
        ):
            raise ValueError("Unsupported PUBLIC_SCHEMA_VERSION; consumer requires public schema 6")
        if not callable(getattr(contract, "load_result", None)):
            raise TypeError("Missing callable load_result")
        if not isinstance(getattr(contract, "TranscriptionResult", None), type):
            raise TypeError("Missing TranscriptionResult type")
        error_type = getattr(contract, "ResultValidationError", None)
        if not isinstance(error_type, type) or not issubclass(error_type, Exception):
            raise TypeError("Missing ResultValidationError exception type")
    except Exception as exc:  # noqa: BLE001 - 将公共合同导入故障转为失败检查项
        return _item(
            "contract:api",
            "fail",
            expected,
            f"{type(exc).__name__}: {exc}",
            f"{type(exc).__name__}: {exc}",
            SETUP_COMMAND,
        )
    version = str(getattr(contract, "__version__", "importable"))
    return _item(
        "contract:api",
        "pass",
        expected,
        version,
        "Public transcription contract capabilities are available.",
    )


def _publish_report(report: dict[str, Any], path: Path, log_path: Path) -> None:
    report["logs"] = {"report": str(path), "log": str(log_path)}
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=path.parent,
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def run_check(root: Path | None = None) -> dict[str, Any]:
    root = (root or Path(__file__).resolve().parents[1]).resolve()
    checks: list[dict[str, str]] = [
        _item(
            "platform",
            "pass" if os.name == "nt" else "fail",
            "Windows",
            platform.platform(),
            "Platform check.",
            "Run this checker on Windows.",
        )
    ]
    for filename in ("pyproject.toml", "uv.lock"):
        path = root / filename
        checks.append(
            _item(
                filename,
                "pass" if path.is_file() else "fail",
                "file exists",
                str(path),
                "Project configuration found."
                if path.is_file()
                else "Project configuration is missing.",
                "Restore the project file.",
            )
        )

    uv = shutil.which("uv")
    if uv:
        code, stdout, stderr = _run([uv, "--version"])
        checks.append(
            _item(
                "uv",
                "pass" if code == 0 else "fail",
                "uv is executable",
                uv,
                (stdout or stderr)[:300],
                "Install uv and reopen PowerShell.",
            )
        )
        uv_version = stdout or stderr
    else:
        checks.append(
            _item(
                "uv",
                "fail",
                "uv is executable",
                "not found",
                "uv was not found on PATH.",
                "Install uv from https://docs.astral.sh/uv/",
            )
        )
        uv_version = ""

    python = Path(sys.executable).resolve()
    version = platform.python_version()
    checks.append(
        _item(
            "python",
            "pass" if sys.version_info[:2] == (3, 12) else "fail",
            "3.12.x",
            version,
            f"Checker interpreter: {python}",
            SETUP_COMMAND,
        )
    )

    if uv and (root / "uv.lock").is_file():
        code, stdout, stderr = _run([uv, "pip", "check", "--python", str(python)])
        checks.append(
            _item(
                "uv-pip-check",
                "pass" if code == 0 else "fail",
                "installed packages are mutually consistent",
                (stdout or stderr)[:300],
                "uv pip check completed."
                if code == 0
                else "Installed packages are missing or inconsistent.",
                SETUP_COMMAND,
            )
        )
    else:
        checks.append(
            _item(
                "uv-pip-check",
                "fail",
                "installed packages are mutually consistent",
                "not run",
                "Cannot validate the environment.",
                SETUP_COMMAND,
            )
        )

    checks.append(_check_contract())
    checks.append(
        _item(
            "audio-transcribe",
            "warn",
            "external Skill checked separately",
            "not checked",
            "subtitle-creator does not locate or configure audio-transcribe.",
            r"Run audio-transcribe\scripts\check_dependencies.bat before transcription.",
        )
    )
    failed = [item for item in checks if item["status"] == "fail"]
    return {
        "skill": SKILL_NAME,
        "checked_at": datetime.now(UTC).isoformat(),
        "root": str(root),
        "windows": os.name == "nt",
        "python": {"path": str(python), "version": version},
        "uv": {"path": uv or "", "version": uv_version},
        "overall_status": "not_ready" if failed else "ready",
        "checks": checks,
        "logs": {},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only dependency check for subtitle-creator.")
    parser.add_argument("--root", type=Path, default=None)
    add_data_dir_argument(parser)
    args = parser.parse_args(argv)
    root = (args.root or Path(__file__).resolve().parents[1]).resolve()
    paths = RuntimePaths.resolve(args.data_dir, root=root)
    paths.configure_uv(os.environ)
    log_path = create_log_path(paths.logs_dir, "dependency-check")
    json_path = log_path.with_suffix(".json")
    logger = get_logger(__name__)
    try:
        with open_log(log_path) as resolved_log:
            try:
                report = run_check(root)
                _publish_report(report, json_path, resolved_log)
            except OSError as exc:
                report_failure(
                    OSError(
                        exc.errno,
                        f"publish check report: {type(exc).__name__}: {exc} (path: {json_path.resolve()})",
                    ),
                    resolved_log,
                )
                return 1

            emit(logger, "Dependency check: %s", report["skill"])
            emit(logger, "Overall: %s", report["overall_status"])
            passed = sum(check["status"] == "pass" for check in report["checks"])
            for check in report["checks"]:
                line = f"[{check['status'].upper()}] {check['id']}: {check['message']}"
                if check["status"] == "pass":
                    logger.info("%s", line)
                elif check["status"] == "warn":
                    emit(logger, "%s", line, level=logging.WARNING)
                else:
                    emit(logger, "%s", line, level=logging.ERROR)
            if passed:
                emit(logger, "[PASS] Dependencies OK (%d checks passed)", passed)
            emit(logger, "JSON report: %s", json_path)
            emit(logger, "Log: %s", resolved_log)
    except OSError as exc:
        print(
            f"Error: start log (log not created): {type(exc).__name__}: {exc} (path: {log_path.resolve()})",
            file=sys.stderr,
        )
        return 1

    critical_ids = {"platform", "pyproject.toml", "uv.lock", "uv"}
    if any(item["id"] in critical_ids and item["status"] == "fail" for item in report["checks"]):
        return 2
    return 1 if report["overall_status"] == "not_ready" else 0


if __name__ == "__main__":
    raise SystemExit(main())
