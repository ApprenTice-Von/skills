import json
import logging
import os
import subprocess
import tomllib
from pathlib import Path

import pytest

from scripts.model_identity import MODEL_REVISIONS
from scripts.process_logging import SetupError
from scripts.setup import bootstrap, install_model
from scripts.setup.install_model import download_model


def test_dependency_profiles_and_sources_are_explicit_and_mutually_exclusive() -> None:
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = config["project"]
    extras = project["optional-dependencies"]
    assert "ffmpeg-binaries-compat" not in project["dependencies"]
    assert "librosa" not in project["dependencies"]
    assert "soundfile" not in project["dependencies"]
    assert "ffmpeg-binaries-compat" in config["dependency-groups"]["benchmark"]

    for dependency in ("torch", "torchaudio"):
        assert dependency not in project["dependencies"]
        assert any(dep.startswith(dependency + "==") for dep in extras["cpu"])
        assert any(dep.startswith(dependency + "==") for dep in extras["cuda"])

    uv = config["tool"]["uv"]
    assert uv["sources"]["audio-transcribe-contract"] == {
        "git": "https://github.com/Apprentice-Geo/skills.git",
        "tag": "audio-transcribe-contract-v0.6.0",
        "subdirectory": "audio-transcribe/packages/audio-transcribe-contract",
    }
    assert uv["sources"]["torch"] == [
        {"index": "pytorch-cpu", "extra": "cpu"},
        {"index": "pytorch-cu126", "extra": "cuda"},
    ]
    assert uv["sources"]["torchaudio"] == uv["sources"]["torch"]
    assert uv["conflicts"] == [[{"extra": "cpu"}, {"extra": "cuda"}]]
    indexes = {entry["name"]: entry for entry in uv["index"]}
    assert indexes["pytorch-cpu"]["explicit"] is True
    assert indexes["pytorch-cpu"]["url"] == "https://download.pytorch.org/whl/cpu"
    assert indexes["pytorch-cu126"]["explicit"] is True
    assert indexes["pytorch-cu126"]["url"] == "https://download.pytorch.org/whl/cu126"
    lock = (root / "uv.lock").read_text(encoding="utf-8")
    assert 'registry = "https://download.pytorch.org/whl/cpu"' in lock
    assert 'registry = "https://download.pytorch.org/whl/cu126"' in lock
    locked_packages = {pkg["name"] for pkg in tomllib.loads(lock)["package"]}
    assert "librosa" not in locked_packages
    assert "soundfile" not in locked_packages


@pytest.mark.parametrize(("cuda_build", "raises"), [(None, False), ("12.6", True)])
def test_default_setup_requires_cpu_pytorch_build(
    monkeypatch, cuda_build, raises
) -> None:
    payload = {
        "version": "2.7.1",
        "cuda_build": cuda_build,
        "cuda_available": False,
        "bf16_supported": False,
    }
    monkeypatch.setattr(
        bootstrap,
        "run_logged",
        lambda command, *_a, **_kw: subprocess.CompletedProcess(
            command, 0, stdout=json.dumps(payload)
        ),
    )
    logger = logging.getLogger("test")
    if raises:
        with pytest.raises(SetupError, match="requires the CPU PyTorch build"):
            bootstrap.verify_cpu_pytorch_build(
                Path("python.exe"), logger=logger, log_path=Path("setup.log"), env={}
            )
    else:
        bootstrap.verify_cpu_pytorch_build(
            Path("python.exe"), logger=logger, log_path=Path("setup.log"), env={}
        )


@pytest.mark.parametrize(
    ("cuda_build", "cuda_available", "error"),
    [
        (None, False, "CUDA-enabled PyTorch build"),
        ("12.6", False, "available CUDA GPU"),
        ("12.6", True, "BF16"),
    ],
)
def test_cohere_environment_rejects_unready_cuda_before_model_download(
    monkeypatch, cuda_build, cuda_available, error
) -> None:
    events: list[str] = []

    def fake_run(command, description, **_kwargs):
        events.append(description)
        stdout = ""
        if "CUDA environment" in description:
            stdout = json.dumps(
                {
                    "version": "2.7.1",
                    "cuda_build": cuda_build,
                    "cuda_available": cuda_available,
                    "bf16_supported": False,
                }
            )
        return subprocess.CompletedProcess(command, 0, stdout=stdout)

    monkeypatch.setattr(bootstrap, "run_logged", fake_run)
    with pytest.raises(SetupError, match=error):
        bootstrap.verify_cuda_environment(
            Path("python.exe"),
            logger=logging.getLogger("test"),
            log_path=Path("setup.log"),
        )
    assert events == ["Verify Cohere imports", "Verify Cohere CUDA environment"]


def test_cohere_environment_accepts_cuda_build_with_available_gpu(monkeypatch) -> None:
    def fake_run(command, description, **_kwargs):
        stdout = ""
        if "CUDA environment" in description:
            stdout = json.dumps(
                {
                    "version": "2.7.1+cu126",
                    "cuda_build": "12.6",
                    "cuda_available": True,
                    "bf16_supported": True,
                }
            )
        return subprocess.CompletedProcess(command, 0, stdout=stdout)

    monkeypatch.setattr(bootstrap, "run_logged", fake_run)
    bootstrap.verify_cuda_environment(
        Path("python.exe"),
        logger=logging.getLogger("test"),
        log_path=Path("setup.log"),
    )


def test_setup_and_config_identity_share_pinned_revisions():
    assert install_model.MODEL_REVISIONS is MODEL_REVISIONS
    assert set(MODEL_REVISIONS) == {"cohere", "cohere-nano"}


def test_existing_weights_are_reused_only_with_matching_revision_marker(
    workspace_tmp_path: Path,
) -> None:
    model_dir = workspace_tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.bin").write_bytes(b"weights")
    calls: list[dict[str, object]] = []

    def fake_download(*, repo_id, revision, local_dir, allow_patterns):
        calls.append(
            {
                "repo_id": repo_id,
                "revision": revision,
                "allow_patterns": allow_patterns,
            }
        )
        Path(local_dir).mkdir(exist_ok=True)
        (Path(local_dir) / "model.bin").write_bytes(b"weights")

    assert (
        download_model(
            "owner/model",
            "a" * 40,
            model_dir,
            ("model.bin",),
            downloader=fake_download,
        )
        is True
    )
    assert len(calls) == 1
    assert (
        download_model(
            "owner/model",
            "a" * 40,
            model_dir,
            ("model.bin",),
            downloader=fake_download,
        )
        is False
    )
    assert len(calls) == 1

    assert (
        download_model(
            "owner/model",
            "b" * 40,
            model_dir,
            ("model.bin",),
            downloader=fake_download,
        )
        is True
    )
    assert len(calls) == 2


def test_failed_download_keeps_previous_model(workspace_tmp_path: Path) -> None:
    model_dir = workspace_tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.bin").write_bytes(b"old")
    (model_dir / ".model_identity.json").write_text(
        '{"repo": "owner/model", "revision": "a"}', encoding="utf-8"
    )

    def fail(**_kwargs):
        raise RuntimeError("download failed")

    with pytest.raises(RuntimeError, match="download failed"):
        download_model("owner/model", "b", model_dir, ("model.bin",), downloader=fail)
    assert (model_dir / "model.bin").read_bytes() == b"old"


@pytest.mark.skipif(os.name != "nt", reason="Windows sandbox directory permissions")
def test_download_uses_accessible_staging_and_cleans_failed_attempt(
    workspace_tmp_path, monkeypatch
):
    model_dir = workspace_tmp_path / "models" / "model"
    original_mkdir = os.mkdir

    def deny_private_directory(path, mode=0o777, *, dir_fd=None):
        if mode == 0o700:
            raise PermissionError("private directory ACL excludes sandbox identity")
        return original_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "mkdir", deny_private_directory)
    should_fail = False

    def fake_download(*, local_dir, **_kwargs):
        (Path(local_dir) / "model.bin").write_bytes(b"weights")
        if should_fail:
            raise RuntimeError("download failed")

    assert download_model(
        "owner/model", "a", model_dir, ("model.bin",), downloader=fake_download
    )
    old_marker = (model_dir / ".model_identity.json").read_bytes()
    should_fail = True
    with pytest.raises(RuntimeError, match="download failed"):
        download_model(
            "owner/model", "b", model_dir, ("model.bin",), downloader=fake_download
        )
    assert (model_dir / "model.bin").read_bytes() == b"weights"
    assert (model_dir / ".model_identity.json").read_bytes() == old_marker
    assert list(model_dir.parent.iterdir()) == [model_dir]


def test_cohere_import_failure_preserves_cause_without_claiming_missing_packages(
    monkeypatch,
):
    def fail(*_args, **_kwargs):
        raise SetupError("ImportError: lazy import conflict")

    monkeypatch.setattr(bootstrap, "run_logged", fail)
    with pytest.raises(SetupError, match="import verification failed") as captured:
        bootstrap.verify_cuda_environment(
            Path("python.exe"),
            logger=logging.getLogger("test"),
            log_path=Path("setup.log"),
        )
    assert "lazy import conflict" in str(captured.value)
    assert "dependencies are missing" not in str(captured.value)
    assert isinstance(captured.value.__cause__, SetupError)
