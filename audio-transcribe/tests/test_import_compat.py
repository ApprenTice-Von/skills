import importlib.util
import json

import pytest

from scripts import check_dependencies, import_compat


def test_missing_dependency_diagnostics():
    missing = ModuleNotFoundError("missing dependency", name="transformers")
    failure = ImportError("lazy import failed")
    failure.__cause__ = missing
    diagnostic = import_compat.describe_import_error("transformers", failure)
    assert "missing_module=transformers" in diagnostic
    assert "required-dependency-missing" in diagnostic
    assert "ImportError" in diagnostic and "ModuleNotFoundError" in diagnostic


def test_process_launch_failure_is_not_reported_as_missing_package(monkeypatch):
    monkeypatch.setattr(
        check_dependencies,
        "run_command",
        lambda command: (1, "", "PermissionError: denied"),
    )
    probe = check_dependencies.probe_environment()
    entry = probe["modules"]["transformers"]
    assert not entry["ok"]
    assert "Probe process failed" in entry["actual"]
    assert "PermissionError" in entry["error"]
    assert "required-dependency-missing" not in entry["error"]


def test_cohere_import_failure_blocks_both_providers(monkeypatch, tmp_path):
    modules = {
        name: {"ok": True, "actual": "importable", "error": ""}
        for name in check_dependencies.ALL_PROBE_MODULES
    }
    modules["transformers"] = {
        "ok": False,
        "actual": "import conflict",
        "error": "import conflict",
    }
    monkeypatch.setattr(
        check_dependencies,
        "probe_environment",
        lambda: {
            "modules": modules,
            "pytorch": {
                "ok": True,
                "info": {
                    "version": "2",
                    "cuda_build": "12.6",
                    "cuda_available": True,
                    "bf16_supported": True,
                },
                "error": "",
            },
            "transformers_pinned": True,
        },
    )
    monkeypatch.setattr(
        check_dependencies,
        "model_check",
        lambda check_id, *args, **kwargs: check_dependencies.item(
            check_id, "pass", "model", "ready", "ready"
        ),
    )
    report = check_dependencies.run_check(tmp_path)
    assert report["providers"]["cohere"]["status"] == "not_ready"
    assert report["providers"]["cohere-nano"]["status"] == "not_ready"


def test_real_single_process_probe_in_existing_cohere_environment():
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("Cohere dependencies are not installed")
    probe = check_dependencies.probe_environment()
    for name, entry in probe["modules"].items():
        assert entry["ok"], f"{name}: {entry['error']}"
    assert probe["pytorch"]["ok"]
    assert probe["transformers_pinned"] is True


def test_probe_logs_complete_traceback_and_retains_original_diagnostic(
    monkeypatch, caplog
):
    diagnostic = "importing=transformers; ImportError: conflict"
    traceback_text = (
        "Traceback (most recent call last):\n" + "context\n" * 20 + diagnostic
    )
    payload = {
        "modules": {
            name: (
                {"ok": False, "error": diagnostic}
                if name == "transformers"
                else {"ok": True, "actual": "importable"}
            )
            for name in check_dependencies.ALL_PROBE_MODULES
        },
        "pytorch": {"ok": False, "info": {}, "error": "torch failed"},
        "transformers_pinned": False,
    }
    monkeypatch.setattr(
        check_dependencies,
        "run_command",
        lambda command: (0, json.dumps(payload), traceback_text),
    )
    with caplog.at_level("DEBUG", logger="audio_transcribe.dependency_probe"):
        probe = check_dependencies.probe_environment()
    entry = probe["modules"]["transformers"]
    assert not entry["ok"]
    assert entry["actual"] == entry["error"] == diagnostic
    assert traceback_text in caplog.text


def test_import_error_with_module_name_is_not_a_missing_dependency():
    failure = ImportError("cannot import name changed_api", name="transformers")
    diagnostic = import_compat.describe_import_error("transformers", failure)
    assert "category=import-compatibility" in diagnostic
    assert "required-dependency-missing" not in diagnostic
    assert "changed_api" in diagnostic


@pytest.mark.parametrize("payload", ["[]", "{}", '{"modules": {}}', "not JSON"])
def test_invalid_probe_output_is_not_ready(monkeypatch, payload):
    monkeypatch.setattr(
        check_dependencies, "run_command", lambda command: (0, payload, "")
    )
    probe = check_dependencies.probe_environment()
    assert not probe["modules"]["transformers"]["ok"]
    assert "invalid output" in probe["modules"]["transformers"]["error"]
