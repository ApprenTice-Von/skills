import errno
import json
import wave
from pathlib import Path

import pytest
from audio_transcribe_contract import load_result

from scripts import batch, pipeline, transcribe
from scripts.asr.alignment import AlignedTranscript, AlignmentItem

pytestmark = pytest.mark.usefixtures("installed_models")


def audio(path, seconds):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(32000 * seconds))
    return path


@pytest.fixture
def folder(tmp_path, monkeypatch, capsys):
    src = tmp_path / "音频"
    src.mkdir()
    calls = []

    class Runtime:
        def __init__(self, path, config):
            calls.append("load")

        def transcribe(self, samples):
            n = len(samples) // 16000
            calls.append(n)
            if n == 3:
                raise transcribe.NoSpeechDetectedError("silence")
            if n == 4:
                raise ValueError("bad alignment")
            return AlignedTranscript("hello", (AlignmentItem("hello", 0, n / 2),))

    monkeypatch.setattr(pipeline, "CohereRuntime", Runtime)

    def run(code, *options):
        args = [
            str(src),
            "--data-dir",
            str(tmp_path),
            "--provider",
            "cohere-nano",
            *options,
        ]
        assert transcribe.main(args) == code
        return json.loads(capsys.readouterr().out)

    return src, calls, run


def test_folder_cache_restore_and_recursion(folder, tmp_path):
    src, calls, run = folder
    sub = src / "nested"
    sub.mkdir()
    a = audio(src / "a.WAV", 1)
    audio(src / "B.wav", 1)
    b = audio(sub / "c.wav", 2)
    (src / "notes.txt").touch()
    items = run(0)["items"]
    assert [i["status"] for i in items] == ["published", "cached"]
    assert items[0]["manifest"] == items[1]["manifest"]
    assert calls == ["load", 1]
    calls.clear()
    load_result(Path(items[0]["manifest"])).transcript_path.unlink()
    assert [i["status"] for i in run(0)["items"]] == ["published", "cached"]
    assert calls == ["load", 1]
    calls.clear()
    items = run(0, "--recursive")["items"]
    assert [i["status"] for i in items] == ["cached", "cached", "published"]
    assert calls == ["load", 2]
    calls.clear()
    assert run(0, "--recursive")["counts"]["cached"] == 3
    assert not calls
    for path, item in zip([a, src / "B.wav", b], items, strict=True):
        single = transcribe.run_transcribe(
            path, provider="cohere-nano", results_dir=tmp_path / "single"
        )
        assert (
            load_result(single.manifest_path).transcript
            == load_result(Path(item["manifest"])).transcript
        )


def test_folder_failure_isolation_and_exit_codes(folder):
    src, calls, run = folder
    assert run(1)["error"]
    audio(src / "a.wav", 3)
    assert run(3)["counts"]["no_speech"] == 1
    audio(src / "z.wav", 1)
    assert run(0)["counts"]["published"] == 1
    (src / "b.mp3").write_bytes(b"corrupt")
    audio(src / "c.wav", 4)
    audio(src / "d.wav", 2)
    calls.clear()
    report = run(1)
    assert [i["status"] for i in report["items"]] == [
        "no_speech",
        "failed",
        "failed",
        "published",
        "cached",
    ]
    assert calls == ["load", 3, 4, 2]
    for item in report["items"][:3]:
        assert item["reason"] and "manifest" not in item


def test_shared_failure_stops_folder(folder, monkeypatch):
    src, calls, run = folder
    audio(src / "a.wav", 1)
    audio(src / "b.wav", 2)

    def fail(*args):
        calls.append("fail")
        raise RuntimeError("load failure")

    monkeypatch.setattr(pipeline, "CohereRuntime", fail)
    assert [i["status"] for i in run(1)["items"]] == ["failed", "unprocessed"]
    monkeypatch.setattr(pipeline, "select_provider", fail)
    assert run(1)["counts"]["unprocessed"] == 2
    assert calls == ["fail", "fail"]


def test_interrupted_folder_resumes(folder, monkeypatch):
    src, calls, run = folder
    audio(src / "a.wav", 1)
    audio(src / "b.wav", 2)
    original = pipeline.CohereRuntime.transcribe

    def interrupt(self, samples):
        if len(samples) == 32000:
            raise KeyboardInterrupt
        return original(self, samples)

    with monkeypatch.context() as patch:
        patch.setattr(pipeline.CohereRuntime, "transcribe", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(0)
    assert [i["status"] for i in run(0)["items"]] == ["cached", "published"]
    assert calls == ["load", 1, "load", 2]


@pytest.mark.parametrize("link", ["is_symlink", "is_junction"])
def test_skip_linked_directory(folder, monkeypatch, link):
    src, _, run = folder
    linked = src / "link"
    linked.mkdir()
    audio(linked / "skip.wav", 1)
    monkeypatch.setattr(Path, link, lambda path: path == linked)
    assert run(1, "--recursive")["items"] == []
    with pytest.raises(ValueError, match="Linked"):
        batch._audio_files(linked, True)


def test_recursive_requires_directory(tmp_path):
    with pytest.raises(SystemExit) as error:
        transcribe.parse_args([str(audio(tmp_path / "a.wav", 1)), "--recursive"])
    assert error.value.code == 2


def test_scan_error_has_summary(folder, monkeypatch):
    _, calls, run = folder

    def denied(root, recursive):
        raise PermissionError("cannot scan")

    monkeypatch.setattr(batch, "_audio_files", denied)
    report = run(1, "--recursive")
    assert report["items"] == []
    assert "cannot scan" in report["error"]
    assert not calls


def test_cli_progress_and_elapsed(folder, tmp_path, capsys, monkeypatch):
    src, _, _ = folder
    sub = src / "sub"
    sub.mkdir()
    audio(sub / "one.wav", 1)
    audio(sub / "two.wav", 1)
    ticks = iter([0, 1, 3.5, 4, 4.25, 5])
    monkeypatch.setattr(batch, "perf_counter", lambda: next(ticks))
    assert (
        transcribe.main(
            [
                str(src),
                "--recursive",
                "--provider",
                "cohere-nano",
                "--data-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert report["elapsed_seconds"] == 5
    assert [i["elapsed_seconds"] for i in report["items"]] == [2.5, 0.25]
    assert output.err.splitlines() == [
        f"[1/2] processing  {Path('sub/one.wav')}",
        f"[1/2] published  {Path('sub/one.wav')}  2.50s",
        f"[2/2] processing  {Path('sub/two.wav')}",
        f"[2/2] cached  {Path('sub/two.wav')}  0.25s",
    ]


@pytest.mark.parametrize(
    ("error", "stop"),
    [
        (OSError(errno.ENOSPC, "disk full"), True),
        (RuntimeError("CUDA error: an illegal memory access was encountered"), True),
        (
            RuntimeError(
                "CUDA error: device-side assert triggered\nCUDA kernel errors"
            ),
            True,
        ),
        (RuntimeError("CUDA error: unspecified launch failure"), True),
        (RuntimeError("CUDA error: context is destroyed"), True),
        (RuntimeError("CUDA out of memory."), False),
        (PermissionError("file denied"), False),
        (RuntimeError("bad input"), False),
    ],
)
def test_batch_failure_policy(folder, tmp_path, monkeypatch, error, stop):
    src, _, _ = folder
    for name in ("a.wav", "b.wav", "c.wav"):
        (src / name).touch()
    monkeypatch.setattr(pipeline, "select_provider", lambda provider: "cohere")
    events = []

    def process(path, *args):
        assert events[-1] == (path.name, "processing")
        if path.name == "b.wav":
            raise error
        return pipeline.TranscribeOutcome(tmp_path / "manifest.json")

    monkeypatch.setattr(pipeline, "run_file", process)
    report = batch.run_folder(
        src,
        results_dir=tmp_path,
        progress=lambda i, n, path, status, elapsed: events.append((path.name, status)),
    )
    first, failed, last = report["items"]
    assert first["status"] == "published"
    assert failed["status"] == "failed"
    assert failed["elapsed_seconds"] >= 0
    assert ("b.wav", "failed") in events
    if stop:
        assert last["status"] == "unprocessed"
        assert last["elapsed_seconds"] is None
        assert last["reason"] == report["error"] == failed["reason"]
        assert len(events) == 4
    else:
        assert last["status"] == "published"
        assert report["error"] is None
        assert len(events) == 6


def test_wrapped_windows_disk_full_and_cpu_error():
    full = OSError("full")
    full.winerror = 112
    wrapped = RuntimeError("publication failed")
    wrapped.__cause__ = full
    assert batch._shared_failure(wrapped, cuda=False)
    assert not batch._shared_failure(
        RuntimeError("CUDA error: device-side assert triggered"), cuda=False
    )


def test_alignment_failure_has_readable_reason_and_batch_continues(folder, monkeypatch):
    from scripts.asr.alignment import AlignmentContractError

    src, _, run = folder
    audio(src / "a.wav", 1)
    audio(src / "b.wav", 2)
    original = pipeline.run_file

    def run_file(path, *args):
        if path.name == "a.wav":
            raise AlignmentContractError("第 1 片拆分重试后仍异常")
        return original(path, *args)

    monkeypatch.setattr(pipeline, "run_file", run_file)
    report = run(1)
    failed, success = report["items"]
    assert report["error"] is None
    assert failed["status"] == "failed" and "manifest" not in failed
    assert "未发布结果" in failed["reason"] and "拆分重试" in failed["reason"]
    assert "AlignmentContractError" not in failed["reason"]
    assert success["status"] == "published"
