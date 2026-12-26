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
from uuid import uuid4

from scripts.dependency_policy import (
    BASE_IMPORTS,
    COHERE_IMPORTS,
    TORCH_IMPORTS,
    parse_pytorch_probe,
    supports_cohere,
)
from scripts.io_utils import write_json_atomic
from scripts.model_identity import (
    MODEL_FILES,
    MODEL_REVISIONS,
    MODELS_DIR,
    validate_installation,
)
from scripts.process_logging import (
    FilesystemFailure,
    configure_file_logging,
    filesystem_cli,
    get_logger,
)
from scripts.runtime_paths import RuntimePaths, add_data_dir_argument

SKILL_NAME = "audio-transcribe"
CPU_SYNC_COMMAND = "uv sync --python 3.12 --no-dev --extra cpu"
CUDA_SYNC_COMMAND = "uv sync --python 3.12 --no-dev --extra cuda"
ALL_PROBE_MODULES = BASE_IMPORTS + TORCH_IMPORTS + COHERE_IMPORTS

ENVIRONMENT_PROBE_SCRIPT = f"""
import json
import traceback
from importlib import import_module
from scripts.import_compat import describe_import_error

modules = {{}}
for name in {ALL_PROBE_MODULES!r}:
    try:
        import_module(name)
        if name == "audio_transcribe_contract":
            from scripts.dependency_policy import verify_contract
            verify_contract()
        modules[name] = {{"ok": True, "actual": "importable"}}
    except Exception as exc:
        modules[name] = {{"ok": False, "error": describe_import_error(name, exc)}}
        traceback.print_exc()

pytorch = {{"ok": False, "info": {{}}, "error": "torch import failed"}}
if modules.get("torch", {{}}).get("ok"):
    try:
        from scripts.dependency_policy import pytorch_capabilities
        pytorch = {{"ok": True, "info": pytorch_capabilities(), "error": ""}}
    except Exception as exc:
        pytorch = {{"ok": False, "info": {{}}, "error": f"{{type(exc).__name__}}: {{exc}}"}}
        traceback.print_exc()

transformers_pinned = False
if modules.get("transformers", {{}}).get("ok"):
    try:
        from scripts.asr.cohere import pinned_transformers
        transformers_pinned = bool(pinned_transformers())
    except Exception:
        traceback.print_exc()

print(
    json.dumps(
        {{
            "modules": modules,
            "pytorch": pytorch,
            "transformers_pinned": transformers_pinned,
        }}
    )
)
"""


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


def probe_environment() -> dict[str, Any]:
    """Probe all imports, PyTorch/CUDA capabilities, and transformers commit in one subprocess."""
    code, stdout, stderr = run_command([sys.executable, "-c", ENVIRONMENT_PROBE_SCRIPT])
    if stderr:
        logging.getLogger("audio_transcribe.dependency_probe").debug("%s", stderr)
    failure_message = (
        f"Probe process failed or returned invalid output: {stderr or stdout}"
    )
    if code != 0:
        return _failed_probe(failure_message)
    try:
        payload = json.loads(stdout.splitlines()[-1])
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("modules"), dict)
            or not isinstance(payload.get("pytorch"), dict)
            or not isinstance(payload.get("transformers_pinned"), bool)
        ):
            raise ValueError("Invalid environment probe payload")
        modules: dict[str, dict[str, Any]] = {}
        for name in ALL_PROBE_MODULES:
            entry = payload["modules"].get(name)
            if not isinstance(entry, dict) or not isinstance(entry.get("ok"), bool):
                raise ValueError(f"Missing probe result for {name}")
            if entry["ok"]:
                actual = entry.get("actual", "importable")
                if not isinstance(actual, str):
                    raise ValueError(f"Invalid actual value for {name}")
                modules[name] = {"ok": True, "actual": actual, "error": ""}
            else:
                error = entry.get("error")
                if not isinstance(error, str) or not error:
                    raise ValueError(f"Invalid error value for {name}")
                modules[name] = {"ok": False, "actual": error, "error": error}
        raw_pytorch = payload["pytorch"]
        if not isinstance(raw_pytorch.get("ok"), bool):
            raise ValueError("Invalid pytorch probe status")
        if raw_pytorch["ok"]:
            pytorch_info = parse_pytorch_probe(json.dumps(raw_pytorch.get("info")))
            pytorch = {"ok": True, "info": pytorch_info, "error": ""}
        else:
            pytorch_error = raw_pytorch.get("error")
            if not isinstance(pytorch_error, str):
                raise ValueError("Invalid pytorch probe error")
            pytorch = {"ok": False, "info": {}, "error": pytorch_error}
        return {
            "modules": modules,
            "pytorch": pytorch,
            "transformers_pinned": payload["transformers_pinned"],
        }
    except (IndexError, ValueError):
        return _failed_probe(failure_message)


def _failed_probe(message: str) -> dict[str, Any]:
    return {
        "modules": {
            name: {"ok": False, "actual": message, "error": message}
            for name in ALL_PROBE_MODULES
        },
        "pytorch": {"ok": False, "info": {}, "error": message},
        "transformers_pinned": False,
    }


def dependency_sync_fix(probe_ok: bool, probe: dict[str, str | bool | None]) -> str:
    """Select the repair command without persisting an environment profile."""
    if probe_ok:
        return (
            CUDA_SYNC_COMMAND
            if probe.get("cuda_build") is not None
            else CPU_SYNC_COMMAND
        )
    return (
        "Choose one mutually exclusive profile for the target Provider: "
        f"cohere-nano -> {CPU_SYNC_COMMAND} | "
        f"cohere -> {CUDA_SYNC_COMMAND}"
    )


def pytorch_checks(
    probe_ok: bool,
    probe: dict[str, str | bool | None],
    error: str,
) -> tuple[list[dict[str, str]], bool]:
    cuda_build = probe_ok and probe.get("cuda_build") is not None
    cuda_ready = probe_ok and supports_cohere(probe)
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
        cuda_fix = CUDA_SYNC_COMMAND
    elif not cuda_ready:
        cuda_fix = "Verify the NVIDIA driver, BF16 support and GPU runtime; do not reinstall dependencies."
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
                "provider:cohere:cuda",
                "pass" if cuda_ready else "warn",
                "CUDA PyTorch build and available BF16 GPU runtime",
                f"build={'cuda' if cuda_build else 'cpu-or-missing'}; "
                f"runtime={probe.get('cuda_available')}; bf16={probe.get('bf16_supported')}",
                "CUDA build and GPU runtime are available."
                if cuda_ready
                else (
                    "Cohere requires both a CUDA PyTorch build and an available BF16 GPU."
                ),
                cuda_fix,
            ),
        ],
        cuda_ready,
    )


def model_check(
    check_id: str,
    directory: Path,
    identity: dict[str, str],
    required: tuple[str, ...],
) -> dict[str, str]:
    try:
        validate_installation(
            directory, identity["repo"], identity["revision"], required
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
        f"uv run --no-sync python -m scripts.setup.install_model --model {'cohere-nano' if 'cohere-nano' in check_id else 'cohere'}",
    )


def provider_readiness(
    import_status: dict[str, bool],
    *,
    nano_model_ready: bool,
    cohere_imports: bool,
    cuda_ready: bool,
    cohere_model_ready: bool,
) -> dict[str, dict[str, str]]:
    ready = cohere_imports and all(
        import_status.get(module, False) for module in BASE_IMPORTS + TORCH_IMPORTS
    )
    return {
        "cohere-nano": {
            "status": "ready" if ready and nano_model_ready else "not_ready"
        },
        "cohere": {
            "status": "ready"
            if ready and cuda_ready and cohere_model_ready
            else "not_ready"
        },
    }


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

    probe = probe_environment()
    pytorch_ok = probe["pytorch"]["ok"]
    pytorch = probe["pytorch"]["info"]
    pytorch_error = probe["pytorch"]["error"]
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
        result = probe["modules"][module]
        if result["ok"]:
            import_status[module] = True
            checks.append(
                item(
                    f"import:{module}",
                    "pass",
                    "module imports",
                    result["actual"],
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
                    result["actual"] or "import failed",
                    result["error"] or result["actual"],
                    sync_fix,
                )
            )

    installed = {}
    for name, identity in MODEL_REVISIONS.items():
        check = model_check(
            f"provider:{name}:model",
            MODELS_DIR / identity["logical_id"],
            identity,
            MODEL_FILES,
        )
        installed[name] = check["status"] == "pass"
        checks.append(check)

    failed_cohere = next(
        (
            probe["modules"][name]
            for name in TORCH_IMPORTS + COHERE_IMPORTS
            if not probe["modules"][name]["ok"]
        ),
        None,
    )
    if failed_cohere is not None:
        combined_ok = False
        cohere_actual = failed_cohere["actual"]
        cohere_error = failed_cohere["error"]
    elif not probe["transformers_pinned"]:
        combined_ok = False
        cohere_actual = "importable"
        cohere_error = "Transformers revision mismatch."
    else:
        combined_ok = True
        cohere_actual = "importable"
        cohere_error = ""
    checks.append(
        item(
            "cohere:imports",
            "pass" if combined_ok else "fail",
            "Pinned Cohere runtime",
            cohere_actual,
            cohere_error or "Combined imports succeeded.",
            sync_fix,
        )
    )

    pytorch_check_items, cuda_ready = pytorch_checks(pytorch_ok, pytorch, pytorch_error)
    checks.extend(pytorch_check_items)
    providers = provider_readiness(
        import_status,
        nano_model_ready=installed["cohere-nano"],
        cohere_imports=combined_ok and pytorch_ok,
        cuda_ready=cuda_ready,
        cohere_model_ready=installed["cohere"],
    )
    core_ids = {
        "platform",
        "pyproject.toml",
        "uv.lock",
        "uv",
        "python",
        "uv-pip-check",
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


def _publish_check_report(report: dict[str, Any], path: Path, log_path: Path) -> None:
    report["logs"] = {"report": str(path), "log": str(log_path)}
    try:
        write_json_atomic(path, report)
    except OSError as exc:
        failure = FilesystemFailure("publish check report", path, exc)
        get_logger(__name__).error("Process failed: %s", failure, exc_info=failure)
        print(f"Error: {failure}\nFull log: {log_path}", file=sys.stderr)
        raise _ReportPublishError(failure) from exc


class _ReportPublishError(RuntimeError):
    pass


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
    stamp = f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{uuid4().hex[:6]}"
    json_path = logs_dir / f"dependency-check-{stamp}.json"
    log_path = logs_dir / f"dependency-check-{stamp}.log"
    with configure_file_logging(log_path):
        report = run_check(args.root)
        try:
            _publish_check_report(report, json_path, log_path)
        except _ReportPublishError:
            return 1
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
