import importlib.util
import json
from pathlib import Path

import pytest

from scripts import check_dependencies
from scripts.dependency_policy import (
    BASE_IMPORTS,
    COHERE_IMPORTS,
    TORCH_IMPORTS,
)


def test_model_check_requires_revision_marker_and_required_files(
    tmp_path: Path,
) -> None:
    model = tmp_path / "language-id"
    model.mkdir()
    required = ("embedding_model.ckpt", "classifier.ckpt")
    for name in required:
        (model / name).write_bytes(b"model")
    identity = {"repo": "owner/model", "revision": "a" * 40}
    result = check_dependencies.model_check("model:test", model, identity, required)
    assert result["status"] == "fail"
    (model / ".model_identity.json").write_text(json.dumps(identity), encoding="utf-8")
    result = check_dependencies.model_check("model:test", model, identity, required)
    assert result["status"] == "pass"


def test_cohere_import_check_runs_in_a_clean_process() -> None:
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("cohere optional dependencies are not installed")
    imported, actual, error = check_dependencies.check_module_import("transformers")
    assert imported is True
    assert actual
    assert error == ""


def test_pytorch_build_check_runs_in_a_clean_process(monkeypatch) -> None:
    calls: list[list[str]] = []

    def run(command):
        calls.append(command)
        return (
            0,
            json.dumps(
                {
                    "version": "2.7.1+cpu",
                    "cuda_build": None,
                    "cuda_available": False,
                    "bf16_supported": False,
                }
            ),
            "",
        )

    monkeypatch.setattr(check_dependencies, "run_command", run)

    ok, probe, error = check_dependencies.check_pytorch_build()

    assert ok is True
    assert probe == {
        "version": "2.7.1+cpu",
        "cuda_build": None,
        "cuda_available": False,
        "bf16_supported": False,
    }
    assert error == ""
    assert calls[0][0] == check_dependencies.sys.executable
    assert calls[0][1] == "-c"


def test_report_has_provider_statuses_and_stable_shape(
    monkeypatch, tmp_path: Path
) -> None:
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "uv.lock").touch()
    monkeypatch.setattr(check_dependencies.shutil, "which", lambda _name: "uv")

    def run_probe(command):
        if command[0] == "uv":
            return 0, "uv ready", ""
        if command[-1] == check_dependencies.PYTORCH_PROBE:
            return (
                0,
                '{"version":"2.7.1+cu126","cuda_build":"12.6","cuda_available":true,"bf16_supported":true}',
                "",
            )
        return 0, '{"result":"importable"}', ""

    monkeypatch.setattr(check_dependencies, "run_command", run_probe)
    monkeypatch.setattr(
        check_dependencies,
        "model_check",
        lambda check_id, *_args, **_kwargs: check_dependencies.item(
            check_id, "pass", "model", "installed", "ready"
        ),
    )

    report = check_dependencies.run_check(tmp_path)
    assert report["providers"] == {
        "cohere-nano": {"status": "ready"},
        "cohere": {"status": "ready"},
    }
    assert report["overall_status"] == ("ready" if report["windows"] else "not_ready")
    assert all(
        {"id", "status", "expected", "actual", "message", "fix"} <= set(item)
        for item in report["checks"]
    )
    assert "lingua" in BASE_IMPORTS
    assert set(TORCH_IMPORTS) == {"torch", "torchaudio"}
    assert "transformers" in COHERE_IMPORTS
    checked_imports = {
        item["id"].removeprefix("import:")
        for item in report["checks"]
        if item["id"].startswith("import:")
    }
    assert set(BASE_IMPORTS + TORCH_IMPORTS) <= checked_imports


@pytest.mark.parametrize(
    "probe_ok,cuda_build,cuda_available,repair",
    [
        (True, None, False, "sync"),
        (True, "12.6", False, "driver"),
        (True, "12.6", True, ""),
        (False, None, False, "probe failure"),
    ],
)
def test_cohere_cuda_repair_distinguishes_build_driver_and_probe_failure(
    probe_ok, cuda_build, cuda_available, repair
):
    checks, _ = check_dependencies.pytorch_checks(
        probe_ok,
        {
            "version": "2.7.1",
            "cuda_build": cuda_build,
            "cuda_available": cuda_available,
            "bf16_supported": cuda_available,
        },
        "probe error",
    )
    fix = checks[1]["fix"]
    if repair:
        assert repair in fix
    else:
        assert fix == ""
    if repair != "sync":
        assert "uv sync" not in fix


def test_missing_core_import_blocks_all_providers() -> None:
    import_status = {module: True for module in BASE_IMPORTS + TORCH_IMPORTS}
    import_status["lingua"] = False

    providers = check_dependencies.provider_readiness(
        import_status,
        nano_model_ready=True,
        cohere_imports=True,
        cuda_ready=True,
        cohere_model_ready=True,
    )

    assert providers == {
        "cohere-nano": {"status": "not_ready"},
        "cohere": {"status": "not_ready"},
    }


@pytest.mark.parametrize(
    (
        "probe_ok",
        "probe",
        "build_status",
        "cuda_status",
        "runtime",
        "expected_fix",
    ),
    [
        (
            True,
            {
                "version": "2.7.1+cpu",
                "cuda_build": None,
                "cuda_available": False,
                "bf16_supported": False,
            },
            "pass",
            "warn",
            False,
            check_dependencies.CPU_SYNC_COMMAND,
        ),
        (
            True,
            {
                "version": "2.7.1+cu126",
                "cuda_build": "12.6",
                "cuda_available": False,
                "bf16_supported": False,
            },
            "pass",
            "warn",
            False,
            check_dependencies.CUDA_SYNC_COMMAND,
        ),
        (
            True,
            {
                "version": "2.7.1+cu126",
                "cuda_build": "12.6",
                "cuda_available": True,
                "bf16_supported": True,
            },
            "pass",
            "pass",
            True,
            check_dependencies.CUDA_SYNC_COMMAND,
        ),
        (
            False,
            {},
            "fail",
            "warn",
            False,
            None,
        ),
    ],
)
def test_pytorch_checker_maps_build_and_runtime(
    probe_ok,
    probe,
    build_status,
    cuda_status,
    runtime,
    expected_fix,
) -> None:
    checks, actual_runtime = check_dependencies.pytorch_checks(
        probe_ok, probe, "torch import failed"
    )

    assert [check["id"] for check in checks] == [
        "pytorch:build",
        "provider:cohere:cuda",
    ]
    assert checks[0]["status"] == build_status
    assert checks[1]["status"] == cuda_status
    assert actual_runtime is runtime
    if expected_fix is None:
        assert "Choose one mutually exclusive profile" in checks[0]["fix"]
        assert check_dependencies.CPU_SYNC_COMMAND in checks[0]["fix"]
        assert check_dependencies.CUDA_SYNC_COMMAND in checks[0]["fix"]
    else:
        assert checks[0]["fix"] == expected_fix


@pytest.mark.parametrize(
    ("probe_ok", "probe", "expected_fix"),
    [
        (
            True,
            {
                "version": "2.7.1+cpu",
                "cuda_build": None,
                "cuda_available": False,
                "bf16_supported": False,
            },
            check_dependencies.CPU_SYNC_COMMAND,
        ),
        (
            True,
            {
                "version": "2.7.1+cu126",
                "cuda_build": "12.6",
                "cuda_available": True,
                "bf16_supported": True,
            },
            check_dependencies.CUDA_SYNC_COMMAND,
        ),
    ],
)
def test_dependency_sync_fix_follows_detected_build(
    probe_ok, probe, expected_fix
) -> None:
    assert check_dependencies.dependency_sync_fix(probe_ok, probe) == expected_fix


@pytest.mark.parametrize(
    ("probe_result", "expected_fix"),
    [
        (
            (
                True,
                {
                    "version": "2.7.1+cpu",
                    "cuda_build": None,
                    "cuda_available": False,
                    "bf16_supported": False,
                },
                "",
            ),
            check_dependencies.CPU_SYNC_COMMAND,
        ),
        (
            (
                True,
                {
                    "version": "2.7.1+cu126",
                    "cuda_build": "12.6",
                    "cuda_available": True,
                    "bf16_supported": True,
                },
                "",
            ),
            check_dependencies.CUDA_SYNC_COMMAND,
        ),
        ((False, {}, "torch import failed"), None),
    ],
)
def test_shared_dependency_fixes_follow_pytorch_build(
    monkeypatch, tmp_path: Path, probe_result, expected_fix
) -> None:
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "uv.lock").touch()
    monkeypatch.setattr(check_dependencies.shutil, "which", lambda _name: "uv")
    monkeypatch.setattr(
        check_dependencies,
        "run_command",
        lambda command: (
            (0, "uv 0.8.17", "")
            if command == ["uv", "--version"]
            else (1, "", "dependency mismatch")
        ),
    )
    monkeypatch.setattr(
        check_dependencies,
        "check_module_import",
        lambda _module: (False, "import failed", "import failed"),
    )
    monkeypatch.setattr(
        check_dependencies,
        "check_pytorch_build",
        lambda: probe_result,
    )
    monkeypatch.setattr(
        check_dependencies,
        "model_check",
        lambda check_id, *_args, **_kwargs: check_dependencies.item(
            check_id, "fail", "model", "missing", "not installed"
        ),
    )

    report = check_dependencies.run_check(tmp_path)
    shared_fixes = {
        check["fix"]
        for check in report["checks"]
        if check["id"] == "uv-pip-check"
        or check["id"].removeprefix("import:") in set(BASE_IMPORTS + TORCH_IMPORTS)
    }

    assert len(shared_fixes) == 1
    (actual_fix,) = shared_fixes
    if expected_fix is None:
        assert "Choose one mutually exclusive profile" in actual_fix
        assert check_dependencies.CPU_SYNC_COMMAND in actual_fix
        assert check_dependencies.CUDA_SYNC_COMMAND in actual_fix
    else:
        assert actual_fix == expected_fix


def test_provider_readiness_allows_nano_in_cuda_environment() -> None:
    imports = {module: True for module in BASE_IMPORTS + TORCH_IMPORTS}

    providers = check_dependencies.provider_readiness(
        imports,
        nano_model_ready=True,
        cohere_imports=True,
        cuda_ready=True,
        cohere_model_ready=True,
    )

    assert providers == {
        "cohere-nano": {"status": "ready"},
        "cohere": {"status": "ready"},
    }


def test_provider_readiness_requires_torch_for_nano() -> None:
    imports = {module: True for module in BASE_IMPORTS + TORCH_IMPORTS}
    imports["torch"] = False

    providers = check_dependencies.provider_readiness(
        imports,
        nano_model_ready=True,
        cohere_imports=True,
        cuda_ready=False,
        cohere_model_ready=True,
    )

    assert providers["cohere-nano"]["status"] == "not_ready"
    assert providers["cohere"]["status"] == "not_ready"


def test_main_compresses_pass_lines_in_terminal_but_keeps_them_in_log(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    report = {
        "skill": "audio-transcribe",
        "overall_status": "not_ready",
        "checks": [
            {"id": "uv", "status": "pass", "message": "uv is ready"},
            {"id": "torch", "status": "fail", "message": "module failed"},
        ],
        "providers": {"cohere-nano": {"status": "not_ready"}},
        "logs": {},
    }
    monkeypatch.setattr(check_dependencies, "run_check", lambda _root: report)

    assert check_dependencies.main(["--root", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    log_path = next((tmp_path / ".cache" / "logs").glob("*.log"))
    log = log_path.read_text(encoding="utf-8")

    assert "[PASS] Dependencies OK (1 checks passed)" in output
    assert "[PASS] uv: uv is ready" not in output
    assert "[FAIL] torch: module failed" in output
    assert "Provider cohere-nano: not_ready" in output
    assert "[PASS] uv: uv is ready" in log


def test_main_preserves_probe_tracebacks_in_published_log(monkeypatch, tmp_path):
    diagnostic = "Traceback (most recent call last):\nImportError: original conflict"

    def run_check(root):
        import logging

        logging.getLogger("audio_transcribe.dependency_probe").debug("%s", diagnostic)
        return {
            "skill": "audio-transcribe",
            "overall_status": "not_ready",
            "checks": [],
            "providers": {},
            "logs": {},
        }

    monkeypatch.setattr(check_dependencies, "run_check", run_check)
    assert check_dependencies.main(["--root", str(tmp_path)]) == 1
    log_path = next((tmp_path / ".cache" / "logs").glob("*.log"))
    assert diagnostic in log_path.read_text(encoding="utf-8")


def test_cuda_without_bf16_cannot_run_full_model():
    checks, ready = check_dependencies.pytorch_checks(
        True,
        {
            "version": "2",
            "cuda_build": "12.6",
            "cuda_available": True,
            "bf16_supported": False,
        },
        "",
    )
    assert not ready
    assert checks[1]["status"] == "warn"
    assert "bf16=False" in checks[1]["actual"]


def test_producer_rejects_stale_contract(monkeypatch):
    import importlib.metadata

    import audio_transcribe_contract as contract

    from scripts.dependency_policy import verify_contract

    verify_contract()
    with monkeypatch.context() as patch:
        patch.setattr(importlib.metadata, "version", lambda _: "0.4.1")
        with pytest.raises(RuntimeError, match="0.4.1"):
            verify_contract()
    with monkeypatch.context() as patch:
        patch.setattr(contract, "PUBLIC_SCHEMA_VERSION", 5)
        with pytest.raises(RuntimeError, match="schema 6"):
            verify_contract()
    monkeypatch.setattr(contract, "load_manifest", None)
    with pytest.raises(RuntimeError, match="producer API"):
        verify_contract()
