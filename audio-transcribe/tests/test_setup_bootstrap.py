import subprocess

import pytest

from scripts.process_logging import SetupError
from scripts.setup import bootstrap


@pytest.mark.parametrize("profile", [None, "cpu", "cuda"])
def test_setup_syncs_only_selected_environment_and_verifies_without_models(
    tmp_path, monkeypatch, profile
):
    commands = []
    verified = []

    def fake_run(command, description, **_kwargs):
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(bootstrap, "run_logged", fake_run)
    monkeypatch.setattr(
        bootstrap, "read_python_version", lambda *args, **kwargs: (3, 12, 1)
    )
    monkeypatch.setattr(
        bootstrap,
        "verify_core_imports",
        lambda *args, **kwargs: verified.append("core"),
    )
    monkeypatch.setattr(
        bootstrap,
        "verify_cpu_pytorch_build",
        lambda *args, **kwargs: verified.append("cpu"),
    )
    monkeypatch.setattr(
        bootstrap,
        "verify_cuda_environment",
        lambda *args, **kwargs: verified.append("cuda"),
    )
    selected = profile or "cpu"
    kwargs = {} if profile is None else {"environment": profile}
    returned = bootstrap.run_setup(tmp_path, **kwargs)

    assert commands == [
        ["uv", "sync", "--python", "3.12", "--no-dev", "--extra", selected]
    ]
    assert verified == ["core", selected]
    assert returned.is_file()
    assert not (tmp_path / "models").exists()


def test_setup_cli_forwards_environment_and_data_dir(monkeypatch, tmp_path):
    received = []
    monkeypatch.setattr(
        bootstrap, "run_setup", lambda **kwargs: received.append(kwargs)
    )
    assert bootstrap.main(["--environment", "cuda", "--data-dir", str(tmp_path)]) == 0
    assert received == [{"environment": "cuda", "data_dir": tmp_path}]


def test_unsupported_environment_is_rejected_before_writes(tmp_path):
    with pytest.raises(SetupError, match="Unsupported setup environment"):
        bootstrap.run_setup(tmp_path, environment="unsupported")
    assert list(tmp_path.iterdir()) == []
