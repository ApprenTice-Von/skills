from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.config import (
    DEFAULT_WHISPER_MODEL_DIR,
    QWEN3_ASR_ALIGNER_MODEL_DIR,
    QWEN3_ASR_MODEL_DIR,
)
from scripts.dependency_policy import (
    BASE_IMPORTS,
    PYTORCH_PROBE,
    QWEN3_ASR_IMPORTS,
    TORCH_IMPORTS,
    parse_pytorch_probe,
)
from scripts.import_compat import probe_statement
from scripts.model_artifacts import (
    QWEN3_ASR_WEIGHT_PATTERNS,
    WHISPER_WEIGHT_PATTERNS,
)
from scripts.model_identity import MODEL_REVISIONS, validate_installation
from scripts.process_logging import (
    LoggingSession,
    filesystem_cli,
    get_logger,
    publish_check_report,
)
from scripts.runtime_paths import RuntimePaths, add_data_dir_argument

SKILL_NAME = "audio-transcribe"
CPU_SYNC_COMMAND = "uv sync --python 3.12 --no-dev --extra cpu"
QWEN_SYNC_COMMAND = "uv sync --python 3.12 --no-dev --extra qwen3-asr"


def item(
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


def run_command(command: list[str]) -> tuple[int, str, str]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return (
            result.returncode,
            (result.stdout or "").strip(),
            (result.stderr or "").strip(),
        )
    except OSError as exc:
        return 1, "", f"{type(exc).__name__}: {exc}"


def check_module_import(module: str) -> tuple[bool, str, str]:
    """Import one dependency in a clean interpreter process."""
    return check_import_sequence((module,))


def check_import_sequence(modules: tuple[str, ...]) -> tuple[bool, str, str]:
    code, stdout, stderr = run_command([sys.executable, "-c", probe_statement(modules)])
    if stderr:
        logging.getLogger("audio_transcribe.dependency_probe").debug("%s", stderr)
    try:
        payload = json.loads(stdout.splitlines()[-1])
        if not isinstance(payload, dict):
            raise ValueError("Import probe must return an object")
        actual = payload.get("error", payload.get("result", "invalid probe output"))
        if not isinstance(actual, str) or not (
            "error" in payload or "result" in payload
        ):
            raise ValueError("Import probe must return a result or error string")
    except (IndexError, ValueError):
        actual = f"Probe process failed or returned invalid output: {stderr or stdout}"
        return False, actual, actual
    return code == 0, actual, "" if code == 0 else actual


def check_pytorch_build() -> tuple[bool, dict[str, str | bool | None], str]:
    """Inspect the PyTorch build and GPU runtime in a clean interpreter process."""
    code, stdout, stderr = run_command([sys.executable, "-c", PYTORCH_PROBE])
    if code != 0:
        return False, {}, (stderr or stdout)[:300]
    try:
        return True, parse_pytorch_probe(stdout), ""
    except ValueError as exc:
        return False, {}, str(exc)


def dependency_sync_fix(probe_ok: bool, probe: dict[str, str | bool | None]) -> str:
    """Select the repair command without persisting an environment profile."""
    if probe_ok:
        return (
            QWEN_SYNC_COMMAND
            if probe.get("cuda_build") is not None
            else CPU_SYNC_COMMAND
        )
    return (
        "Choose one mutually exclusive profile for the target Provider: "
        f"faster-whisper -> {CPU_SYNC_COMMAND} | "
        f"qwen3-asr -> {QWEN_SYNC_COMMAND}"
    )


def pytorch_checks(
    probe_ok: bool,
    probe: dict[str, str | bool | None],
    error: str,
) -> tuple[list[dict[str, str]], bool, bool]:
    cuda_build = probe_ok and probe.get("cuda_build") is not None
    cuda_available = probe_ok and probe.get("cuda_available") is True
    if probe_ok:
        build = probe["cuda_build"] or "cpu"
        pytorch_actual = f"torch={probe['version']}; build={build}"
        pytorch_message = (
            "PyTorch CUDA build is installed."
            if cuda_build
            else "PyTorch CPU build is installed."
        )
    else:
        pytorch_actual = error or "probe failed"
        pytorch_message = "PyTorch build could not be inspected."
    sync_fix = dependency_sync_fix(probe_ok, probe)
    if not probe_ok:
        cuda_fix = "Inspect the PyTorch probe failure before choosing a repair."
    elif not cuda_build:
        cuda_fix = QWEN_SYNC_COMMAND
    elif not cuda_available:
        cuda_fix = (
            "Verify the NVIDIA driver and GPU runtime; do not reinstall dependencies."
        )
    else:
        cuda_fix = ""
    return (
        [
            item(
                "pytorch:build",
                "pass" if probe_ok else "fail",
                "CPU or CUDA PyTorch build",
                pytorch_actual,
                pytorch_message,
                sync_fix,
            ),
            item(
                "provider:qwen3-asr:cuda",
                "pass" if cuda_build and cuda_available else "warn",
                "CUDA PyTorch build and available GPU runtime",
                f"build={'cuda' if cuda_build else 'cpu-or-missing'}; "
                f"runtime={cuda_available}",
                "CUDA build and GPU runtime are available."
                if cuda_build and cuda_available
                else (
                    "Qwen3-ASR requires both a CUDA PyTorch build and an available GPU."
                ),
                cuda_fix,
            ),
        ],
        cuda_build,
        cuda_available,
    )


def model_check(
    check_id: str,
    directory: Path,
    patterns: tuple[str, ...],
    identity: dict[str, str],
    required: tuple[str, ...] = (),
) -> dict[str, str]:
    try:
        validate_installation(
            directory, identity["repo"], identity["revision"], patterns, required
        )
        status, actual = "pass", f"{directory}; marker=match; files=ready"
    except RuntimeError as exc:
        status, actual = "fail", str(exc)
    return item(
        check_id,
        status,
        f"weights and revision {identity['revision']}",
        actual,
        "Model artifacts are ready."
        if status == "pass"
        else "Model directory is incomplete or has the wrong revision marker.",
        f"uv run --no-sync python -m scripts.setup.install_model --model {'qwen3-asr' if 'qwen3-asr' in check_id else 'faster-whisper'}",
    )


def provider_readiness(
    import_status: dict[str, bool],
    *,
    ffmpeg_ok: bool,
    whisper_model_ready: bool,
    qwen_imports: bool,
    cuda_build: bool,
    cuda_available: bool,
    qwen_asr_model_ready: bool,
    qwen_aligner_ready: bool,
) -> dict[str, dict[str, str]]:
    base_ready = all(import_status.get(module, False) for module in BASE_IMPORTS)
    whisper_ready = base_ready and ffmpeg_ok and whisper_model_ready
    qwen_ready = (
        base_ready
        and qwen_imports
        and cuda_build
        and cuda_available
        and ffmpeg_ok
        and qwen_asr_model_ready
        and qwen_aligner_ready
    )
    return {
        "faster-whisper": {"status": "ready" if whisper_ready else "not_ready"},
        "qwen3-asr": {"status": "ready" if qwen_ready else "not_ready"},
    }


def ffmpeg_checks(sync_fix: str) -> list[dict[str, str]]:
    try:
        import ffmpeg_binaries as ffmpeg

        ffmpeg.init()
        location = Path(str(ffmpeg.FFMPEG_PATH))
        directory = location.parent if location.is_file() else location
    except Exception as exc:
        return [
            item(
                "ffmpeg-binaries",
                "fail",
                "packaged ffmpeg and ffprobe",
                "unavailable",
                str(exc),
                sync_fix,
            )
        ]
    results = [
        item(
            "ffmpeg-binaries",
            "pass",
            "packaged ffmpeg and ffprobe",
            str(directory),
            "Packaged binary directory resolved.",
        )
    ]
    for name in ("ffmpeg", "ffprobe"):
        path = directory / f"{name}.exe"
        if not path.is_file():
            results.append(
                item(
                    name,
                    "fail",
                    "packaged executable",
                    str(path),
                    "Executable is missing.",
                    sync_fix,
                )
            )
            continue
        code, out, err = run_command([str(path), "-version"])
        results.append(
            item(
                name,
                "pass" if code == 0 else "fail",
                "-version exits 0",
                str(path),
                (out or err)[:300],
                sync_fix if code else "",
            )
        )
    return results


def run_check(root: Path | None = None) -> dict[str, Any]:
    root = (root or Path(__file__).resolve().parents[1]).resolve()
    checks: list[dict[str, str]] = []
    checks.append(
        item(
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
        checks.append(
            item(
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
        code, out, err = run_command([uv, "--version"])
        checks.append(
            item(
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
        checks.append(
            item(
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
    checks.append(
        item(
            "python",
            "pass" if python_ok else "fail",
            "3.12.x",
            version,
            f"Checker interpreter: {python}",
            "Use the Skill .venv Python 3.12.",
        )
    )
    pytorch_ok, pytorch, pytorch_error = check_pytorch_build()
    sync_fix = dependency_sync_fix(pytorch_ok, pytorch)
    if uv and (root / "uv.lock").is_file():
        code, out, err = run_command([uv, "pip", "check", "--python", str(python)])
        checks.append(
            item(
                "uv-pip-check",
                "pass" if code == 0 else "fail",
                "dependencies match environment",
                (out or err)[:300],
                "Dependencies are consistent."
                if code == 0
                else "Dependencies are missing or inconsistent.",
                sync_fix,
            )
        )
    else:
        checks.append(
            item(
                "uv-pip-check",
                "fail",
                "dependencies match environment",
                "not run",
                "Cannot validate the environment.",
                "Restore uv, uv.lock and the .venv.",
            )
        )

    import_status: dict[str, bool] = {}
    for module in BASE_IMPORTS + TORCH_IMPORTS:
        imported_ok, actual, stderr = check_module_import(module)
        if imported_ok:
            import_status[module] = True
            checks.append(
                item(
                    f"import:{module}",
                    "pass",
                    "module imports",
                    actual,
                    "Module imported successfully.",
                )
            )
        else:
            import_status[module] = False
            checks.append(
                item(
                    f"import:{module}",
                    "fail",
                    "module imports",
                    actual or "import failed",
                    stderr or actual,
                    sync_fix,
                )
            )
    checks.extend(ffmpeg_checks(sync_fix))
    whisper = model_check(
        "provider:faster-whisper:model",
        DEFAULT_WHISPER_MODEL_DIR,
        WHISPER_WEIGHT_PATTERNS,
        {
            "repo": MODEL_REVISIONS["faster-whisper"]["repo"],
            "revision": MODEL_REVISIONS["faster-whisper"]["revision"],
        },
    )
    checks.append(whisper)
    qwen_asr = model_check(
        "provider:qwen3-asr:asr-model",
        QWEN3_ASR_MODEL_DIR,
        QWEN3_ASR_WEIGHT_PATTERNS,
        {
            "repo": MODEL_REVISIONS["qwen3-asr"]["repo"],
            "revision": MODEL_REVISIONS["qwen3-asr"]["revision"],
        },
    )
    qwen_aligner = model_check(
        "provider:qwen3-asr:forced-aligner",
        QWEN3_ASR_ALIGNER_MODEL_DIR,
        QWEN3_ASR_WEIGHT_PATTERNS,
        {
            "repo": MODEL_REVISIONS["qwen3-asr"]["aligner_repo"],
            "revision": MODEL_REVISIONS["qwen3-asr"]["aligner_revision"],
        },
    )
    checks.extend((qwen_asr, qwen_aligner))
    qwen_optional_imports: dict[str, bool] = {}
    for module in QWEN3_ASR_IMPORTS:
        imported_ok, actual, stderr = check_module_import(module)
        if imported_ok:
            qwen_optional_imports[module] = True
        else:
            qwen_optional_imports[module] = False
            checks.append(
                item(
                    f"import:{module}",
                    "warn",
                    "Qwen3-ASR optional module imports",
                    actual or "import failed",
                    stderr or actual,
                    "uv sync --python 3.12 --no-dev --extra qwen3-asr",
                )
            )
    combined_ok, combined_actual, combined_error = check_import_sequence(
        TORCH_IMPORTS + QWEN3_ASR_IMPORTS
    )
    checks.append(
        item(
            "provider:qwen3-asr:combined-imports",
            "pass" if combined_ok else "warn",
            "PyTorch then Qwen imports in one process",
            combined_actual,
            combined_error or "Combined imports succeeded.",
            QWEN_SYNC_COMMAND,
        )
    )
    qwen_imports = all(qwen_optional_imports.values()) and combined_ok
    pytorch_check_items, cuda_build, cuda_available = pytorch_checks(
        pytorch_ok, pytorch, pytorch_error
    )
    checks.extend(pytorch_check_items)
    checks.append(
        item(
            "provider:qwen3-asr:imports",
            "pass" if qwen_imports else "warn",
            "Qwen3-ASR optional imports",
            "available" if qwen_imports else "failed",
            "Qwen3-ASR imports are available."
            if qwen_imports
            else "Qwen3-ASR import verification failed; inspect individual and combined diagnostics.",
            "uv sync --python 3.12 --no-dev --extra qwen3-asr",
        )
    )
    ffmpeg_ok = all(
        check["status"] == "pass"
        for check in checks
        if check["id"] in {"ffmpeg", "ffprobe", "ffmpeg-binaries"}
    )
    providers = provider_readiness(
        import_status,
        ffmpeg_ok=ffmpeg_ok,
        whisper_model_ready=whisper["status"] == "pass",
        qwen_imports=qwen_imports,
        cuda_build=cuda_build,
        cuda_available=cuda_available,
        qwen_asr_model_ready=qwen_asr["status"] == "pass",
        qwen_aligner_ready=qwen_aligner["status"] == "pass",
    )
    core_ids = {
        "platform",
        "pyproject.toml",
        "uv.lock",
        "uv",
        "python",
        "uv-pip-check",
        "ffmpeg-binaries",
        "ffmpeg",
        "ffprobe",
        "pytorch:build",
    } | {f"import:{name}" for name in BASE_IMPORTS + TORCH_IMPORTS}
    core_failed = any(
        check["id"] in core_ids and check["status"] == "fail" for check in checks
    )
    ready_count = sum(value["status"] == "ready" for value in providers.values())
    overall = (
        "not_ready"
        if core_failed or ready_count == 0
        else ("ready" if ready_count == 2 else "degraded")
    )
    return {
        "skill": SKILL_NAME,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "windows": os.name == "nt",
        "python": {"path": str(python), "version": version},
        "uv": {"path": uv or "", "version": uv_version},
        "overall_status": overall,
        "checks": checks,
        "providers": providers,
        "logs": {},
    }


@filesystem_cli
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only dependency check for audio-transcribe."
    )
    parser.add_argument("--root", type=Path, default=None)
    add_data_dir_argument(parser)
    args = parser.parse_args(argv)
    paths = RuntimePaths.resolve(args.data_dir, root=args.root)
    paths.configure_uv(os.environ)
    logs_dir = paths.logs_dir
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    json_path = logs_dir / f"dependency-check-{stamp}.json"
    log_path = logs_dir / f"dependency-check-{stamp}.log"
    with LoggingSession(log_path):
        report = run_check(args.root)
        publish_check_report(report, json_path, log_path)
        check_lines = [
            f"[{check['status'].upper()}] {check['id']}: {check['message']}"
            for check in report["checks"]
        ]
        provider_lines = [
            f"Provider {name}: {value['status']}"
            for name, value in report["providers"].items()
        ]
        terminal_lines = [
            f"Dependency check: {report['skill']}",
            f"Overall: {report['overall_status']}",
        ]
        passed = sum(check["status"] == "pass" for check in report["checks"])
        if passed:
            terminal_lines.append(f"[PASS] Dependencies OK ({passed} checks passed)")
        terminal_lines.extend(
            line for line in check_lines if not line.startswith("[PASS] ")
        )
        terminal_lines.extend(provider_lines)
        terminal_lines.extend([f"JSON report: {json_path}", f"Log: {log_path}"])
        get_logger(__name__).info(
            "\n".join(
                [
                    f"Dependency check: {report['skill']}",
                    f"Overall: {report['overall_status']}",
                    *check_lines,
                    *provider_lines,
                    f"JSON report: {json_path}",
                    f"Log: {log_path}",
                ]
            )
        )
        print("\n".join(terminal_lines))
    if any(
        check["id"] in {"platform", "pyproject.toml", "uv.lock", "uv"}
        and check["status"] == "fail"
        for check in report["checks"]
    ):
        return 2
    return 1 if report["overall_status"] == "not_ready" else 0


if __name__ == "__main__":
    raise SystemExit(main())
