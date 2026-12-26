from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from scripts.config import SKILL_ROOT
from scripts.dependency_policy import CORE_IMPORTS
from scripts.process_logging import SetupError, run_command

CONTRACT_VERIFIER = """
import audio_transcribe_contract as contract

if not callable(getattr(contract, "load_result", None)):
    raise SystemExit("Missing callable load_result")
if not isinstance(getattr(contract, "TranscriptionResult", None), type):
    raise SystemExit("Missing TranscriptionResult type")
error_type = getattr(contract, "ResultValidationError", None)
if not isinstance(error_type, type) or not issubclass(error_type, Exception):
    raise SystemExit("Missing ResultValidationError exception type")
if (
    type(getattr(contract, "PUBLIC_SCHEMA_VERSION", None)) is not int
    or contract.PUBLIC_SCHEMA_VERSION != 6
):
    raise SystemExit("Unsupported PUBLIC_SCHEMA_VERSION; consumer requires public schema 6")
"""

FFMPEG_RESOLVER = """
import json
from scripts.utils import resolve_ffmpeg_binaries

resolved = resolve_ffmpeg_binaries()
if resolved is None:
    raise SystemExit("ffmpeg-binaries-compat is unavailable")
_bin_dir, ffmpeg_exe, ffprobe_exe = resolved
if not ffmpeg_exe.is_file() or not ffprobe_exe.is_file():
    raise SystemExit("ffmpeg-binaries-compat did not provide ffmpeg and ffprobe")
print(json.dumps([str(ffmpeg_exe), str(ffprobe_exe)]))
"""


def verify_contract(
    python: Path,
    env: Mapping[str, str],
    *,
    cwd: Path | None = None,
) -> None:
    run_command(
        [python, "-c", CONTRACT_VERIFIER],
        "Verify transcription contract version and API",
        env=env,
        cwd=cwd or SKILL_ROOT,
    )


def verify_core_imports(
    python: Path,
    env: Mapping[str, str],
) -> None:
    statement = "; ".join(f"import {module}" for module in CORE_IMPORTS)
    run_command(
        [python, "-c", statement],
        "Verify core imports",
        env=env,
    )


def resolve_packaged_ffmpeg(
    python: Path,
    env: Mapping[str, str],
    *,
    cwd: Path | None = None,
) -> tuple[Path, Path]:
    completed = run_command(
        [python, "-c", FFMPEG_RESOLVER],
        "Resolve ffmpeg-binaries-compat",
        env=env,
        cwd=cwd or SKILL_ROOT,
    )
    try:
        ffmpeg, ffprobe = json.loads((completed.stdout or "").strip().splitlines()[-1])
    except (IndexError, ValueError, json.JSONDecodeError) as exc:
        raise SetupError("Unable to parse packaged ffmpeg paths.") from exc
    return Path(ffmpeg), Path(ffprobe)


def verify_ffmpeg_executables(ffmpeg: Path, ffprobe: Path) -> None:
    run_command([ffmpeg, "-version"], "Verify packaged ffmpeg")
    run_command([ffprobe, "-version"], "Verify packaged ffprobe")
