import os
import sys
from pathlib import Path

import pytest

from scripts.dependency_policy import CORE_IMPORTS
from scripts.process_logging import SetupError, file_logging
from scripts.setup import install_core
from scripts.setup.install_core import (
    resolve_packaged_ffmpeg,
    verify_contract,
    verify_core_imports,
    verify_ffmpeg_executables,
)


def test_verify_core_imports_checks_installed_runtime_modules(
    workspace_tmp_path: Path,
) -> None:
    modules_dir = workspace_tmp_path / "modules"
    modules_dir.mkdir()
    for name in CORE_IMPORTS:
        (modules_dir / f"{name}.py").write_text("", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(modules_dir)
    with file_logging(workspace_tmp_path / "setup.log"):
        verify_core_imports(Path(sys.executable), env)


def test_verify_contract_accepts_valid_schema_and_rejects_broken_contract(
    workspace_tmp_path: Path,
) -> None:
    modules_dir = workspace_tmp_path / "modules"
    modules_dir.mkdir()
    contract_file = modules_dir / "audio_transcribe_contract.py"
    contract_file.write_text(
        "PUBLIC_SCHEMA_VERSION = 6\n"
        "class TranscriptionResult: pass\n"
        "class ResultValidationError(Exception): pass\n"
        "def load_result(path): return path\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(modules_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with file_logging(workspace_tmp_path / "setup.log"):
        verify_contract(Path(sys.executable), env)

        bad_modules_dir = workspace_tmp_path / "bad_modules"
        bad_modules_dir.mkdir()
        (bad_modules_dir / "audio_transcribe_contract.py").write_text(
            "PUBLIC_SCHEMA_VERSION = 5\n"
            "class TranscriptionResult: pass\n"
            "class ResultValidationError(Exception): pass\n"
            "def load_result(path): return path\n",
            encoding="utf-8",
        )
        bad_env = {**env, "PYTHONPATH": str(bad_modules_dir)}
        with pytest.raises(SetupError, match="Verify transcription contract"):
            verify_contract(Path(sys.executable), bad_env)


def test_resolve_packaged_ffmpeg_returns_package_binaries(
    workspace_tmp_path: Path,
) -> None:
    modules_dir = workspace_tmp_path / "modules"
    modules_dir.mkdir()
    bin_dir = workspace_tmp_path / "ffmpeg"
    bin_dir.mkdir()
    ffmpeg = bin_dir / "ffmpeg.exe"
    ffprobe = bin_dir / "ffprobe.exe"
    ffmpeg.write_bytes(b"")
    ffprobe.write_bytes(b"")
    (modules_dir / "ffmpeg_binaries.py").write_text(
        f"FFMPEG_PATH = r'{ffmpeg}'\ndef init():\n    pass\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(modules_dir)
    with file_logging(workspace_tmp_path / "setup.log"):
        resolved = resolve_packaged_ffmpeg(Path(sys.executable), env)

    assert resolved == (ffmpeg, ffprobe)


def test_verify_ffmpeg_executables_checks_both_tools(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ffmpeg = workspace_tmp_path / "ffmpeg.exe"
    ffprobe = workspace_tmp_path / "ffprobe.exe"
    calls: list[list[str]] = []

    def fake_run(command, _description, **_kwargs):
        calls.append([str(part) for part in command])

    monkeypatch.setattr(install_core, "run_command", fake_run)

    verify_ffmpeg_executables(ffmpeg, ffprobe)

    assert calls == [
        [str(ffmpeg), "-version"],
        [str(ffprobe), "-version"],
    ]
