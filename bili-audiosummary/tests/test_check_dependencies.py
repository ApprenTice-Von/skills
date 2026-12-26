import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import check_dependencies
from scripts.dependency_policy import CORE_IMPORTS


def test_report_has_stable_shape_and_external_skill_is_not_checked() -> None:
    report = check_dependencies.run_check(Path(__file__).resolve().parents[1])
    assert report["skill"] == "bili-audiosummary"
    assert "providers" not in report
    assert {"id", "status", "expected", "actual", "message", "fix"} <= set(
        report["checks"][0]
    )
    external = next(
        item for item in report["checks"] if item["id"] == "audio-transcribe"
    )
    assert external["status"] == "warn"
    assert "not checked" in external["actual"]
    contract = next(item for item in report["checks"] if item["id"] == "contract:api")
    assert contract["status"] == "pass"
    checked_imports = {
        item["id"].removeprefix("import:")
        for item in report["checks"]
        if item["id"].startswith("import:")
    }
    assert set(CORE_IMPORTS) == checked_imports


@pytest.mark.parametrize(
    "attribute",
    [
        "load_result",
        "TranscriptionResult",
        "ResultValidationError",
        "PUBLIC_SCHEMA_VERSION",
    ],
)
def test_inline_contract_check_rejects_incomplete_api(
    monkeypatch: pytest.MonkeyPatch, attribute: str
) -> None:
    api = SimpleNamespace(
        load_result=lambda path: path,
        TranscriptionResult=type("Result", (), {}),
        ResultValidationError=ValueError,
        PUBLIC_SCHEMA_VERSION=6,
    )
    delattr(api, attribute)
    monkeypatch.setattr(
        check_dependencies.importlib, "import_module", lambda _name: api
    )

    result = check_dependencies._contract_check()

    assert result["id"] == "contract:api"
    assert result["status"] == "fail"
    assert "uv sync" in result["fix"]


def test_inline_contract_check_rejects_wrong_schema_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = SimpleNamespace(
        load_result=lambda path: path,
        TranscriptionResult=type("Result", (), {}),
        ResultValidationError=ValueError,
        PUBLIC_SCHEMA_VERSION=5,
    )
    monkeypatch.setattr(
        check_dependencies.importlib, "import_module", lambda _name: api
    )

    result = check_dependencies._contract_check()

    assert result["status"] == "fail"
    assert "PUBLIC_SCHEMA_VERSION" in result["message"]


def test_checker_cannot_report_ready_when_contract_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        check_dependencies,
        "_contract_check",
        lambda: {
            "id": "contract:api",
            "status": "fail",
            "expected": "PUBLIC_SCHEMA_VERSION=6",
            "actual": "ImportError",
            "message": "missing contract",
            "fix": "sync",
        },
    )
    report = check_dependencies.run_check(Path(__file__).resolve().parents[1])
    assert report["overall_status"] == "not_ready"


def test_main_publishes_utf8_json_and_log_without_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    report = {
        "skill": "bili-audiosummary",
        "overall_status": "ready",
        "checks": [],
        "logs": {},
    }
    monkeypatch.setattr(check_dependencies, "run_check", lambda _root: report)
    assert check_dependencies.main(["--root", str(tmp_path)]) == 0
    terminal = capsys.readouterr()
    output = terminal.out
    assert terminal.err == ""
    assert "JSON report:" in output
    paths = list((tmp_path / ".cache" / "logs").glob("dependency-check-*.json"))
    assert len(paths) == 1
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    assert payload["skill"] == "bili-audiosummary"
    assert "environment" not in paths[0].read_text(encoding="utf-8").lower()


def test_main_compresses_pass_lines_in_terminal_but_keeps_them_in_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    report = {
        "skill": "bili-audiosummary",
        "overall_status": "not_ready",
        "checks": [
            {"id": "uv", "status": "pass", "message": "uv is ready"},
            {"id": "yt_dlp", "status": "fail", "message": "module failed"},
        ],
        "logs": {},
    }
    monkeypatch.setattr(check_dependencies, "run_check", lambda _root: report)

    assert check_dependencies.main(["--root", str(tmp_path)]) == 1
    terminal = capsys.readouterr()
    output = terminal.out
    log_path = next((tmp_path / ".cache" / "logs").glob("*.log"))
    log = log_path.read_text(encoding="utf-8")

    assert "[PASS] Dependencies OK (1 checks passed)" in output
    assert "[PASS] uv: uv is ready" not in output
    assert "[FAIL] yt_dlp: module failed" not in output
    assert terminal.err == "[FAIL] yt_dlp: module failed\n"
    assert "[PASS] uv: uv is ready" in log
