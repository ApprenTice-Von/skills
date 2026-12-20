import json
import os
import tomllib
from pathlib import Path

import pytest

from scripts.model_identity import MODEL_REVISIONS
from scripts.process_logging import SetupError
from scripts.setup import install_model
from scripts.setup.download_models import download_model
from scripts.setup.install_core import verify_cpu_pytorch_build


def test_dependency_profiles_and_sources_are_explicit_and_mutually_exclusive() -> None:
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = config["project"]
    extras = project["optional-dependencies"]
    assert "ffmpeg-binaries-compat" not in project["dependencies"]
    assert "ffmpeg-binaries-compat" in config["dependency-groups"]["benchmark"]

    for dependency in ("torch", "torchaudio"):
        assert dependency not in project["dependencies"]
        assert any(dep.startswith(dependency + "==") for dep in extras["cpu"])
        assert any(dep.startswith(dependency + "==") for dep in extras["cuda"])

    uv = config["tool"]["uv"]
    assert uv["sources"]["audio-transcribe-contract"] == {
        "git": "https://github.com/Apprentice-Geo/skills.git",
        "tag": "audio-transcribe-contract-v0.5.0",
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
    assert indexes["pytorch-cu126"]["url"] == ("https://download.pytorch.org/whl/cu126")
    lock = (root / "uv.lock").read_text(encoding="utf-8")
    assert 'registry = "https://download.pytorch.org/whl/cpu"' in lock
    assert 'registry = "https://download.pytorch.org/whl/cu126"' in lock


@pytest.mark.parametrize(
    ("cuda_build", "raises"),
    [(None, False), ("12.6", True)],
)
def test_default_setup_requires_cpu_pytorch_build(cuda_build, raises) -> None:
    class Logger:
        def run(self, *_args, **_kwargs):
            payload = {
                "version": "2.7.1",
                "cuda_build": cuda_build,
                "cuda_available": False,
                "bf16_supported": False,
            }
            return type("Result", (), {"output": json.dumps(payload)})()

    if raises:
        with pytest.raises(SetupError, match="requires the CPU PyTorch build"):
            verify_cpu_pytorch_build(Path("python.exe"), Logger(), {})
    else:
        verify_cpu_pytorch_build(Path("python.exe"), Logger(), {})


@pytest.mark.parametrize(
    ("cuda_build", "cuda_available", "error"),
    [
        (None, False, "CUDA-enabled PyTorch build"),
        ("12.6", False, "available CUDA GPU"),
        ("12.6", True, "BF16"),
    ],
)
def test_cohere_environment_rejects_unready_cuda_before_model_download(
    cuda_build, cuda_available, error
) -> None:
    events: list[str] = []

    class Logger:
        def run(self, command, description, **_kwargs):
            events.append(description)
            if "CUDA environment" in description:
                payload = {
                    "version": "2.7.1",
                    "cuda_build": cuda_build,
                    "cuda_available": cuda_available,
                    "bf16_supported": False,
                }
                return type("Result", (), {"output": json.dumps(payload)})()
            return type("Result", (), {"output": ""})()

    with pytest.raises(SetupError, match=error):
        install_model.verify_cuda_environment(Path("python.exe"), Logger())

    assert events == ["Verify Cohere imports", "Verify Cohere CUDA environment"]


def test_cohere_environment_accepts_cuda_build_with_available_gpu() -> None:
    class Logger:
        def run(self, _command, description, **_kwargs):
            output = ""
            if "CUDA environment" in description:
                output = json.dumps(
                    {
                        "version": "2.7.1+cu126",
                        "cuda_build": "12.6",
                        "cuda_available": True,
                        "bf16_supported": True,
                    }
                )
            return type("Result", (), {"output": output})()

    install_model.verify_cuda_environment(Path("python.exe"), Logger())


def test_setup_and_config_identity_share_pinned_revisions():
    assert install_model.MODEL_REVISIONS is MODEL_REVISIONS
    assert set(MODEL_REVISIONS) == {"cohere", "cohere-nano"}


def test_existing_weights_are_reused_only_with_matching_revision_marker(
    workspace_tmp_path: Path,
) -> None:
    model_dir = workspace_tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.bin").write_bytes(b"weights")
    calls: list[list[object]] = []

    class Logger:
        def run(self, command, _description, *, env):
            del env
            calls.append(list(command))
            Path(command[-1]).mkdir(exist_ok=True)
            (Path(command[-1]) / "model.bin").write_bytes(b"weights")

    logger = Logger()
    kwargs = {
        "python": Path("python.exe"),
        "repo_id": "owner/model",
        "revision": "a" * 40,
        "model_dir": model_dir,
        "required_files": ("model.bin",),
        "logger": logger,
        "env": {},
    }

    assert download_model(**kwargs) is True
    assert len(calls) == 1
    assert download_model(**kwargs) is False
    assert len(calls) == 1

    kwargs["revision"] = "b" * 40
    assert download_model(**kwargs) is True
    assert len(calls) == 2


def test_failed_download_keeps_previous_model(workspace_tmp_path: Path) -> None:
    model_dir = workspace_tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.bin").write_bytes(b"old")
    (model_dir / ".model_identity.json").write_text(
        '{"repo": "owner/model", "revision": "a"}', encoding="utf-8"
    )

    class Logger:
        def run(self, *_args, **_kwargs):
            raise RuntimeError("download failed")

    try:
        download_model(
            Path("python.exe"),
            "owner/model",
            "b",
            model_dir,
            ("model.bin",),
            Logger(),
            {},
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("download should fail")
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

    class Logger:
        fail = False

        def run(self, command, _description, *, env):
            del env
            (Path(command[-1]) / "model.bin").write_bytes(b"weights")
            if self.fail:
                raise RuntimeError("download failed")

    logger = Logger()
    assert download_model(
        Path("python.exe"), "owner/model", "a", model_dir, ("model.bin",), logger, {}
    )
    old_marker = (model_dir / ".model_identity.json").read_bytes()
    logger.fail = True
    with pytest.raises(RuntimeError, match="download failed"):
        download_model(
            Path("python.exe"),
            "owner/model",
            "b",
            model_dir,
            ("model.bin",),
            logger,
            {},
        )
    assert (model_dir / "model.bin").read_bytes() == b"weights"
    assert (model_dir / ".model_identity.json").read_bytes() == old_marker
    assert list(model_dir.parent.iterdir()) == [model_dir]


def test_cohere_import_failure_preserves_cause_without_claiming_missing_packages():
    class Logger:
        def run(self, *_args, **_kwargs):
            raise SetupError("ImportError: lazy import conflict")

    with pytest.raises(SetupError, match="import verification failed") as captured:
        install_model.verify_cuda_environment(Path("python.exe"), Logger())
    assert "lazy import conflict" in str(captured.value)
    assert "dependencies are missing" not in str(captured.value)
    assert isinstance(captured.value.__cause__, SetupError)
