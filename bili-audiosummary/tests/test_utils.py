import os
import sys
import types
from pathlib import Path

import pytest

import scripts.utils as utils


@pytest.mark.skipif(os.name != "nt", reason="Windows sandbox directory permissions")
def test_atomic_writes_create_accessible_directories(workspace_tmp_path, monkeypatch):
    original_mkdir = os.mkdir

    def deny_private_directory(path, mode=0o777, *, dir_fd=None):
        if mode == 0o700:
            raise PermissionError("private directory ACL excludes sandbox identity")
        return original_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "mkdir", deny_private_directory)
    directory = workspace_tmp_path / "nested" / "job"
    utils.write_json_atomic(directory / "job.json", {"status": "ready"})
    utils.write_text_atomic(directory / "summary.md", "summary")
    assert utils.read_json(directory / "job.json") == {"status": "ready"}
    assert (directory / "summary.md").read_text() == "summary"
    assert not list(directory.glob("*.tmp"))


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://www.bilibili.com/list/watchlater/?bvid=BV1W1JxzjEty&oid=114827194271844",
            "https://www.bilibili.com/video/BV1W1JxzjEty/",
        ),
        (
            "https://www.bilibili.com/list/watchlater?bvid=BV1W1JxzjEty&p=3",
            "https://www.bilibili.com/video/BV1W1JxzjEty/?p=3",
        ),
        (
            "https://www.bilibili.com/video/BV1W1JxzjEty/?spm_id_from=333.788&p=2&vd_source=test",
            "https://www.bilibili.com/video/BV1W1JxzjEty/?p=2",
        ),
        (
            "https://www.bilibili.com/video/BV1W1JxzjEty/?p=1",
            "https://www.bilibili.com/video/BV1W1JxzjEty/?p=1",
        ),
        (
            "https://www.bilibili.com/search?redirect=/video/BV1W1JxzjEty/",
            "https://www.bilibili.com/search?redirect=/video/BV1W1JxzjEty/",
        ),
    ],
)
def test_normalize_bilibili_video_url(url: str, expected: str) -> None:
    assert utils.normalize_bilibili_video_url(url) == expected


def make_ffmpeg_module(ffmpeg_path: Path, init_fn=None) -> types.ModuleType:
    module = types.ModuleType("ffmpeg_binaries")
    module.FFMPEG_PATH = str(ffmpeg_path)
    module.init = init_fn or (lambda: None)
    return module


def test_resolve_ffmpeg_binaries_location_returns_packaged_binary_directory(
    workspace_tmp_path: Path,
    monkeypatch,
) -> None:
    bin_dir = workspace_tmp_path / "ffmpeg"
    bin_dir.mkdir()
    ffmpeg = bin_dir / "ffmpeg.exe"
    ffprobe = bin_dir / "ffprobe.exe"
    ffmpeg.write_bytes(b"")
    ffprobe.write_bytes(b"")
    monkeypatch.setitem(sys.modules, "ffmpeg_binaries", make_ffmpeg_module(ffmpeg))

    assert utils.resolve_ffmpeg_binaries_location() == bin_dir.as_posix()


def test_resolve_ffmpeg_binaries_location_rejects_incomplete_package(
    workspace_tmp_path: Path,
    monkeypatch,
) -> None:
    bin_dir = workspace_tmp_path / "ffmpeg"
    bin_dir.mkdir()
    ffmpeg = bin_dir / "ffmpeg.exe"
    ffmpeg.write_bytes(b"")
    monkeypatch.setitem(sys.modules, "ffmpeg_binaries", make_ffmpeg_module(ffmpeg))

    assert utils.resolve_ffmpeg_binaries_location() is None


def test_resolve_ffmpeg_binaries_location_handles_missing_package(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "ffmpeg_binaries", None)

    assert utils.resolve_ffmpeg_binaries_location() is None


def test_resolve_ffmpeg_binaries_location_exposes_init_error(
    workspace_tmp_path: Path,
    monkeypatch,
) -> None:
    def broken_init() -> None:
        raise RuntimeError("ffmpeg init failed")

    monkeypatch.setitem(
        sys.modules,
        "ffmpeg_binaries",
        make_ffmpeg_module(workspace_tmp_path / "ffmpeg.exe", broken_init),
    )

    with pytest.raises(RuntimeError, match="ffmpeg init failed"):
        utils.resolve_ffmpeg_binaries_location()


def test_write_json_atomic_fsyncs_file_and_replaces_from_same_directory(
    workspace_tmp_path: Path,
    monkeypatch,
) -> None:
    target = workspace_tmp_path / "cache" / "result.json"
    replacements: list[tuple[Path, Path]] = []
    fsynced: list[int] = []
    real_replace = utils.os.replace
    real_fsync = utils.os.fsync

    def replace_spy(source, destination) -> None:
        replacements.append((Path(source), Path(destination)))
        real_replace(source, destination)

    def fsync_spy(fd: int) -> None:
        fsynced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(utils.os, "replace", replace_spy)
    monkeypatch.setattr(utils.os, "fsync", fsync_spy)

    utils.write_json_atomic(target, {"status": "complete"})

    assert utils.read_json(target) == {"status": "complete"}
    assert len(fsynced) == 1
    assert len(replacements) == 1
    temporary, destination = replacements[0]
    assert temporary.parent == target.parent
    assert temporary.suffix == ".tmp"
    assert destination == target
