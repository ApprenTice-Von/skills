from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.dependency_policy import CORE_IMPORTS
from scripts.process_logging import (
    create_timestamped_log_path,
    error,
    file_logging,
    filesystem_cli,
    get_logger,
    report_failure,
    result,
    warning,
)
from scripts.runtime_paths import RuntimePaths, add_data_dir_argument
from scripts.utils import resolve_ffmpeg_binaries, write_json_atomic

SKILL_NAME = "bili-audiosummary"


def _item(
    check_id: str, status: str, expected: str, actual: str, message: str, fix: str = ""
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


def _contract_check() -> dict[str, str]:
    fix = "uv sync --python 3.12; rerun the dependency checker"
    expected = (
        "load_result, TranscriptionResult, ResultValidationError, "
        "PUBLIC_SCHEMA_VERSION=6"
    )
    try:
        contract = importlib.import_module("audio_transcribe_contract")
        if not callable(getattr(contract, "load_result", None)):
            raise TypeError("Missing callable load_result")
        if not isinstance(getattr(contract, "TranscriptionResult", None), type):
            raise TypeError("Missing TranscriptionResult type")
        error_type = getattr(contract, "ResultValidationError", None)
        if not isinstance(error_type, type) or not issubclass(error_type, Exception):
            raise TypeError("Missing ResultValidationError exception type")
        if (
            type(getattr(contract, "PUBLIC_SCHEMA_VERSION", None)) is not int
            or contract.PUBLIC_SCHEMA_VERSION != 6
        ):
            raise ValueError(
                "Unsupported PUBLIC_SCHEMA_VERSION; consumer requires public schema 6"
            )
    except Exception as exc:  # noqa: BLE001 - 将公共合同包导入故障转成失败检查项
        message = f"{type(exc).__name__}: {exc}"
        return _item("contract:api", "fail", expected, message, message, fix)
    return _item(
        "contract:api",
        "pass",
        expected,
        "Public contract capabilities are available.",
        "Public contract capabilities are available.",
    )


def _ffmpeg_checks() -> list[dict[str, str]]:
    try:
        resolved = resolve_ffmpeg_binaries()
        if resolved is None:
            raise RuntimeError("ffmpeg_binaries is unavailable")
        directory, ffmpeg_exe, ffprobe_exe = resolved
    except Exception as exc:  # noqa: BLE001 - 依赖自检将初始化故障转为失败项
        return [
            _item(
                "ffmpeg-binaries",
                "fail",
                "ffmpeg_binaries provides two executables",
                "unavailable",
                str(exc),
                "uv sync --python 3.12",
            )
        ]
    results = [
        _item(
            "ffmpeg-binaries",
            "pass",
            "ffmpeg_binaries provides two executables",
            str(directory),
            "Packaged binary directory resolved.",
        )
    ]
    for name, path in zip(
        ("ffmpeg", "ffprobe"), (ffmpeg_exe, ffprobe_exe), strict=True
    ):
        if not path.is_file():
            results.append(
                _item(
                    name,
                    "fail",
                    "packaged executable",
                    str(path),
                    "Executable is missing.",
                    "uv sync --python 3.12",
                )
            )
            continue
        code, stdout, stderr = _run([str(path), "-version"])
        results.append(
            _item(
                name,
                "pass" if code == 0 else "fail",
                "-version exits 0",
                str(path),
                (stdout or stderr)[:300],
                "uv sync --python 3.12" if code else "",
            )
        )
    return results


def run_check(root: Path | None = None) -> dict[str, Any]:
    root = (root or Path(__file__).resolve().parents[1]).resolve()
    now = datetime.now(timezone.utc).isoformat()
    items: list[dict[str, str]] = []
    items.append(
        _item(
            "platform",
            "pass" if os.name == "nt" else "fail",
            "Windows",
            platform.platform(),
            "Platform check.",
            "Run this checker on Windows.",
        )
    )
    for filename in ("pyproject.toml", "uv.lock"):
        exists = (root / filename).is_file()
        items.append(
            _item(
                filename,
                "pass" if exists else "fail",
                "file exists",
                str(root / filename),
                "Project configuration found."
                if exists
                else "Project configuration is missing.",
                "Restore the project file.",
            )
        )
    uv = shutil.which("uv")
    if uv:
        code, out, err = _run([uv, "--version"])
        items.append(
            _item(
                "uv",
                "pass" if code == 0 else "fail",
                "uv is executable",
                uv,
                (out or err)[:300],
                "Install uv and reopen PowerShell.",
            )
        )
        uv_version = out or err
    else:
        items.append(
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
    python_ok = sys.version_info[:2] == (3, 12)
    items.append(
        _item(
            "python",
            "pass" if python_ok else "fail",
            "3.12.x",
            version,
            f"Checker interpreter: {python}",
            "Use the Skill .venv Python 3.12.",
        )
    )
    if uv and (root / "uv.lock").is_file():
        code, out, err = _run([uv, "pip", "check", "--python", str(python)])
        items.append(
            _item(
                "uv-pip-check",
                "pass" if code == 0 else "fail",
                "installed packages are mutually consistent",
                (out or err)[:300],
                "uv pip check completed."
                if code == 0
                else "Installed packages are missing or inconsistent; project requirements are checked separately.",
                "uv sync --python 3.12",
            )
        )
    else:
        items.append(
            _item(
                "uv-pip-check",
                "fail",
                "installed packages are mutually consistent",
                "not run",
                "Cannot validate the environment.",
                "Restore uv, uv.lock and the .venv.",
            )
        )
    for module in CORE_IMPORTS:
        try:
            imported = __import__(module)
            value = getattr(imported, "__version__", "importable")
            items.append(
                _item(
                    f"import:{module}",
                    "pass",
                    "module imports",
                    str(value),
                    "Module imported successfully.",
                )
            )
        except Exception as exc:
            items.append(
                _item(
                    f"import:{module}",
                    "fail",
                    "module imports",
                    type(exc).__name__,
                    str(exc),
                    "uv sync --python 3.12",
                )
            )
    items.extend(_ffmpeg_checks())
    items.append(
        _item(
            "audio-transcribe",
            "warn",
            "external Skill checked separately",
            "not checked",
            "bili-audiosummary does not import or locate audio-transcribe.",
            "Run audio-transcribe\\scripts\\check_dependencies.bat before external transcription.",
        )
    )
    items.append(_contract_check())
    failed = [item for item in items if item["status"] == "fail"]
    return {
        "skill": SKILL_NAME,
        "checked_at": now,
        "root": str(root),
        "windows": os.name == "nt",
        "python": {"path": str(python), "version": version},
        "uv": {"path": uv or "", "version": uv_version},
        "overall_status": "not_ready" if failed else "ready",
        "checks": items,
        "logs": {},
    }


@filesystem_cli
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only dependency check for bili-audiosummary."
    )
    parser.add_argument("--root", type=Path, default=None)
    add_data_dir_argument(parser)
    args = parser.parse_args(argv)
    root = (args.root or Path(__file__).resolve().parents[1]).resolve()
    paths = RuntimePaths.resolve(args.data_dir, root=root)
    paths.configure_uv(os.environ)
    log_path = create_timestamped_log_path(paths.logs_dir, "dependency-check")
    json_path = log_path.with_suffix(".json")
    logger = get_logger(__name__)
    with file_logging(log_path) as active_log:
        report = run_check(root)
        report["logs"] = {"report": str(json_path), "log": str(active_log)}
        try:
            write_json_atomic(json_path, report)
        except OSError as exc:
            report_failure(
                OSError(
                    f"publish check report: {type(exc).__name__}: {exc} (path: {json_path})"
                ),
                active_log,
            )
            return 1

        result(logger, "Dependency check: %s", report["skill"])
        result(logger, "Overall: %s", report["overall_status"])
        passed = sum(check["status"] == "pass" for check in report["checks"])
        for check in report["checks"]:
            line = f"[{check['status'].upper()}] {check['id']}: {check['message']}"
            if check["status"] == "pass":
                logger.info("%s", line)
            elif check["status"] == "warn":
                warning(logger, "%s", line)
            else:
                error(logger, "%s", line)
        if passed:
            result(logger, "[PASS] Dependencies OK (%d checks passed)", passed)
        result(logger, "JSON report: %s", json_path)
        result(logger, "Log: %s", active_log)
    return (
        2
        if any(
            item["id"] in {"platform", "pyproject.toml", "uv.lock", "uv"}
            and item["status"] == "fail"
            for item in report["checks"]
        )
        else (1 if report["overall_status"] == "not_ready" else 0)
    )


if __name__ == "__main__":
    raise SystemExit(main())
