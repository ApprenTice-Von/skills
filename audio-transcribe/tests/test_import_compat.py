import pytest

from scripts import check_dependencies, import_compat
from scripts.dependency_policy import COHERE_IMPORTS, TORCH_IMPORTS


@pytest.mark.parametrize(
    "name,category",
    [
        ("transformers", "required-dependency-missing"),
        ("k2", "optional-module/compatibility"),
    ],
)
def test_missing_dependency_diagnostics(name, category):
    missing = ModuleNotFoundError("missing dependency", name=name)
    failure = ImportError("lazy import failed")
    failure.__cause__ = missing
    diagnostic = import_compat.describe_import_error("transformers", failure)
    assert f"missing_module={name}" in diagnostic
    assert category in diagnostic
    assert "ImportError" in diagnostic and "ModuleNotFoundError" in diagnostic


def test_process_launch_failure_is_not_reported_as_missing_package(monkeypatch):
    monkeypatch.setattr(
        check_dependencies,
        "run_command",
        lambda command: (1, "", "PermissionError: denied"),
    )
    ok, actual, error = check_dependencies.check_import_sequence(("transformers",))
    assert not ok
    assert "Probe process failed" in actual
    assert "PermissionError" in error
    assert "required-dependency-missing" not in error


def test_combined_failure_blocks_both_providers(monkeypatch, tmp_path):
    monkeypatch.setattr(
        check_dependencies, "check_module_import", lambda name: (True, "importable", "")
    )
    monkeypatch.setattr(
        check_dependencies,
        "check_import_sequence",
        lambda names: (False, "import conflict", "import conflict"),
    )
    monkeypatch.setattr(
        check_dependencies,
        "check_pytorch_build",
        lambda: (
            True,
            {"version": "2", "cuda_build": "12.6", "cuda_available": True},
            "",
        ),
    )
    monkeypatch.setattr(
        check_dependencies,
        "model_check",
        lambda check_id, *args, **kwargs: check_dependencies.item(
            check_id, "pass", "model", "ready", "ready"
        ),
    )
    monkeypatch.setattr(
        check_dependencies,
        "ffmpeg_checks",
        lambda fix: [
            check_dependencies.item("ffmpeg", "pass", "binary", "ready", "ready")
        ],
    )
    report = check_dependencies.run_check(tmp_path)
    assert report["providers"]["cohere"]["status"] == "not_ready"
    assert report["providers"]["cohere-nano"]["status"] == "not_ready"


def test_real_continuous_import_in_existing_cohere_environment():
    import importlib.util

    if importlib.util.find_spec("transformers") is None:
        pytest.skip("Cohere dependencies are not installed")
    ok, actual, error = check_dependencies.check_import_sequence(
        TORCH_IMPORTS + COHERE_IMPORTS
    )
    assert ok, error
    assert actual == "importable"


def test_probe_logs_complete_traceback_and_retains_original_diagnostic(
    monkeypatch, caplog
):
    import json

    diagnostic = "importing=transformers; ImportError: conflict; missing_module=k2"
    traceback = "Traceback (most recent call last):\n" + "context\n" * 100 + diagnostic
    monkeypatch.setattr(
        check_dependencies,
        "run_command",
        lambda command: (1, json.dumps({"error": diagnostic}), traceback),
    )
    with caplog.at_level("DEBUG", logger="audio_transcribe.dependency_probe"):
        ok, actual, error = check_dependencies.check_import_sequence(("transformers",))
    assert not ok and actual == error == diagnostic
    assert traceback in caplog.text


def test_import_error_with_module_name_is_not_a_missing_dependency():
    failure = ImportError("cannot import name changed_api", name="transformers")
    diagnostic = import_compat.describe_import_error("transformers", failure)
    assert "category=import-compatibility" in diagnostic
    assert "required-dependency-missing" not in diagnostic
    assert "changed_api" in diagnostic


@pytest.mark.parametrize("payload", ["[]", "{}", '{"result": false}', "not JSON"])
def test_invalid_probe_output_is_not_ready(monkeypatch, payload):
    monkeypatch.setattr(
        check_dependencies, "run_command", lambda command: (0, payload, "")
    )
    ok, _, error = check_dependencies.check_import_sequence(("transformers",))
    assert not ok
    assert "invalid output" in error
