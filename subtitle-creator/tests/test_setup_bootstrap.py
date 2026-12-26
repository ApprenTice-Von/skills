import subprocess
import sys
from pathlib import Path

import pytest

from scripts.process_logging import SetupError
from scripts.setup import bootstrap


def test_bootstrap_syncs_and_verifies_contract_inline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[list[str], str, Path | None]] = []

    def fake_run(command, description, *, env=None, cwd=None):
        calls.append(([str(part) for part in command], description, cwd))
        return subprocess.CompletedProcess(command, 0, "")

    monkeypatch.setattr(bootstrap, "run_command", fake_run)

    returned = bootstrap.run_setup(tmp_path)

    assert returned.is_file()
    assert [entry[:2] for entry in calls] == [
        (["uv", "sync", "--python", "3.12", "--no-dev"], "Sync runtime dependencies"),
        (
            [
                "uv",
                "run",
                "--python",
                "3.12",
                "--no-sync",
                "python",
                "-c",
                bootstrap.CONTRACT_VERIFY_SNIPPET,
            ],
            "Verify transcription contract API",
        ),
    ]
    assert all(entry[2] == tmp_path.resolve() for entry in calls)


def test_bootstrap_inline_contract_snippet_succeeds_in_current_env() -> None:
    completed = subprocess.run(
        [sys.executable, "-c", bootstrap.CONTRACT_VERIFY_SNIPPET],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize(
    "description", ["Sync runtime dependencies", "Verify transcription contract API"]
)
def test_bootstrap_reports_sync_and_contract_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    description: str,
) -> None:
    def fake_run(command, step_description, *, env=None, cwd=None):
        if step_description == description:
            raise SetupError(f"{step_description} failed.")
        return subprocess.CompletedProcess(command, 0, "")

    monkeypatch.setattr(bootstrap, "run_command", fake_run)

    with pytest.raises(SetupError, match=description):
        bootstrap.run_setup(tmp_path)

    assert "Full log:" in capsys.readouterr().err
