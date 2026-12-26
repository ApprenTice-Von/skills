import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import check_dependencies


def test_report_has_stable_shape_and_external_skill_is_not_checked() -> None:
    report = check_dependencies.run_check(Path(__file__).resolve().parents[1])

    assert report["skill"] == "subtitle-creator"
    assert all(
        {"id", "status", "expected", "actual", "message", "fix"} <= set(item)
        for item in report["checks"]
    )
    check_ids = [item["id"] for item in report["checks"]]
    assert "contract:api" in check_ids
    assert "import:audio_transcribe_contract" not in check_ids
    external = next(item for item in report["checks"] if item["id"] == "audio-transcribe")
    assert external["status"] == "warn"


@pytest.mark.parametrize(
    "attribute",
    ["load_result", "TranscriptionResult", "ResultValidationError", "PUBLIC_SCHEMA_VERSION"],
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
    monkeypatch.setattr(check_dependencies.importlib, "import_module", lambda _name: api)

    check = check_dependencies._check_contract()

    assert check["id"] == "contract:api"
    assert check["status"] == "fail"
    assert check["fix"] == check_dependencies.SETUP_COMMAND


def test_inline_contract_check_rejects_wrong_schema_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = SimpleNamespace(
        load_result=lambda path: path,
        TranscriptionResult=type("Result", (), {}),
        ResultValidationError=ValueError,
        PUBLIC_SCHEMA_VERSION=5,
    )
    monkeypatch.setattr(check_dependencies.importlib, "import_module", lambda _name: api)

    report = check_dependencies.run_check(Path(__file__).resolve().parents[1])

    assert report["overall_status"] == "not_ready"
    contract = next(item for item in report["checks"] if item["id"] == "contract:api")
    assert contract["status"] == "fail"
    assert "PUBLIC_SCHEMA_VERSION" in contract["message"]


def test_main_publishes_json_and_log(monkeypatch, tmp_path: Path, capsys) -> None:
    report = {
        "skill": "subtitle-creator",
        "overall_status": "ready",
        "checks": [],
        "logs": {},
    }
    monkeypatch.setattr(check_dependencies, "run_check", lambda _root: report)

    assert check_dependencies.main(["--root", str(tmp_path)]) == 0
    assert "JSON report:" in capsys.readouterr().out
    json_path = next((tmp_path / ".cache" / "logs").glob("dependency-check-*.json"))
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["skill"] == "subtitle-creator"
    assert len(list((tmp_path / ".cache" / "logs").glob("dependency-check-*.log"))) == 1


def test_main_keeps_pass_details_in_log_and_routes_problems_to_stderr(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    report = {
        "skill": "subtitle-creator",
        "overall_status": "not_ready",
        "checks": [
            {"id": "uv", "status": "pass", "message": "uv is ready"},
            {"id": "external", "status": "warn", "message": "check separately"},
            {"id": "contract:api", "status": "fail", "message": "import failed"},
        ],
        "logs": {},
    }
    monkeypatch.setattr(check_dependencies, "run_check", lambda _root: report)

    assert check_dependencies.main(["--root", str(tmp_path)]) == 1

    terminal = capsys.readouterr()
    assert "[PASS] Dependencies OK (1 checks passed)" in terminal.out
    assert "[PASS] uv: uv is ready" not in terminal.out
    assert terminal.err == (
        "[WARN] external: check separately\n[FAIL] contract:api: import failed\n"
    )
    log_path = next((tmp_path / ".cache" / "logs").glob("dependency-check-*.log"))
    log_text = log_path.read_text(encoding="utf-8")
    assert "[PASS] uv: uv is ready" in log_text
    assert "[WARN] external: check separately" in log_text
    assert "[FAIL] contract:api: import failed" in log_text
