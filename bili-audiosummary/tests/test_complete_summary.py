from pathlib import Path

import pytest

import scripts.complete_summary as complete_summary
import scripts.continue_summary as continue_summary
from scripts.utils import read_json, write_json
from tests.test_continue_summary import make_needs_job, transcription


def import_transcription(
    job_path: Path,
    audio_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[dict, Path]:
    monkeypatch.setattr(
        continue_summary,
        "load_transcription",
        lambda _path: transcription(continue_summary._file_sha256(audio_path)),
    )
    manifest_path = (job_path.parent / "upstream" / "manifest.json").resolve()
    manifest_path.parent.mkdir()
    manifest_path.write_text("opaque", encoding="utf-8")
    return continue_summary.continue_summary(job_path, manifest_path), manifest_path


def test_validate_summary_rejects_missing_empty_and_non_utf8_files(
    workspace_tmp_path: Path,
) -> None:
    missing = workspace_tmp_path / "missing.md"
    missing_result = complete_summary.validate_summary(missing)
    assert not missing_result.ok
    assert missing_result.errors == [f"summary file does not exist: {missing}"]

    non_utf8 = workspace_tmp_path / "bad.md"
    non_utf8.write_bytes(b"\xff\xfe\x00")
    non_utf8_result = complete_summary.validate_summary(non_utf8)
    assert not non_utf8_result.ok
    assert non_utf8_result.errors == ["summary file is not valid UTF-8"]

    empty = workspace_tmp_path / "empty.md"
    empty.write_text("  \n", encoding="utf-8")
    empty_result = complete_summary.validate_summary(empty)
    assert not empty_result.ok
    assert empty_result.errors == ["summary body is empty"]


@pytest.mark.parametrize(
    "body",
    [
        "# 视频总结\n\n- 内容完整。\n",
        "- 用户只需要这一条核心结论。\n",
        "日本語の要約。",
        "Résumé en français.",
        "# 123\n",
    ],
)
def test_validate_summary_accepts_nonempty_utf8_without_format_or_language_rules(
    workspace_tmp_path: Path,
    body: str,
) -> None:
    summary = workspace_tmp_path / "BVTEST_summary_zh.md"
    summary.write_text(body, encoding="utf-8")

    result = complete_summary.validate_summary(summary)

    assert result.ok and result.errors == []


def test_complete_keeps_prompt_ready_when_summary_is_invalid(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    job, _manifest_path = import_transcription(job_path, audio_path, monkeypatch)
    summary_path = job_path.parent / job["prompt"]["summary_path"]
    summary_path.write_text(" \n", encoding="utf-8")

    current, result = complete_summary.complete_summary(job_path)

    assert not result.ok
    assert current["status"] == "prompt_ready"
    assert read_json(job_path)["status"] == "prompt_ready"


def test_complete_accepts_nonempty_utf8_and_is_idempotent(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    job, manifest_path = import_transcription(job_path, audio_path, monkeypatch)
    summary_path = job_path.parent / job["prompt"]["summary_path"]
    summary_path.write_text(
        "English only text, without fixed headings.",
        encoding="utf-8",
    )
    manifest_path.unlink()

    completed, result = complete_summary.complete_summary(job_path)
    repeated, repeated_result = complete_summary.complete_summary(job_path)

    assert result.ok
    assert completed["status"] == "complete"
    assert repeated == completed
    assert repeated_result.ok


def test_continue_restores_missing_prompt_without_upstream(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    job, manifest_path = import_transcription(job_path, audio_path, monkeypatch)
    prompt_path = job_path.parent / job["prompt"]["path"]
    prompt_path.unlink()
    manifest_path.unlink()

    assert continue_summary.continue_summary(job_path) == job
    assert read_json(job_path)["status"] == "prompt_ready"
    assert prompt_path.is_file()


@pytest.mark.parametrize(
    "segments",
    [
        [None],
        [{"id": 1, "start": 0.0, "end": 1.0, "text": "bad"}],
        [{"id": 0, "start": 1.0, "end": 1.0, "text": "bad"}],
        [{"id": 0, "start": 1.0, "end": 0.5, "text": "bad"}],
        [{"id": 0, "start": 0.0, "end": 1.0, "text": "  "}],
    ],
)
def test_complete_rejects_malformed_native_subtitle_transcript(
    workspace_tmp_path: Path,
    segments,
) -> None:
    job_path, _audio_path = make_needs_job(workspace_tmp_path)
    job = read_json(job_path)
    transcript_path = job_path.parent / "BVTEST_transcript.json"
    write_json(
        transcript_path,
        {
            "bvid": "BVTEST",
            "source": "subtitle",
            "segments": segments,
        },
    )
    prompt_path = job_path.parent / "BVTEST_summary_prompt.md"
    summary_path = job_path.parent / "BVTEST_summary_zh.md"
    prompt_path.write_text("prompt", encoding="utf-8")
    summary_path.write_text("# 总结\n\n内容。\n", encoding="utf-8")
    job.update(
        {
            "status": "complete",
            "transcript": {
                "source": "bilibili_subtitle",
                "path": transcript_path.name,
            },
            "prompt": {
                "path": prompt_path.name,
                "summary_path": summary_path.name,
            },
        }
    )
    write_json(job_path, job)

    with pytest.raises(ValueError, match="subtitle transcript"):
        complete_summary.complete_summary(job_path)
    assert read_json(job_path)["status"] == "prompt_ready"


def test_complete_main_logs_success_without_checking_language(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    job, _manifest_path = import_transcription(job_path, audio_path, monkeypatch)
    summary_path = job_path.parent / job["prompt"]["summary_path"]
    summary_path.write_text(
        "English only text, without fixed headings.",
        encoding="utf-8",
    )

    assert complete_summary.main([str(job_path)]) == 0

    terminal = capsys.readouterr()
    assert terminal.out == (
        f"Summary validation passed.\nSummary job is complete: {job_path.resolve()}\n"
    )
    assert terminal.err == ""
    assert (
        len(list((workspace_tmp_path / ".cache" / "logs").glob("complete-*.log"))) == 1
    )


def test_complete_main_keeps_validation_failure_log_in_cache(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    job, _manifest_path = import_transcription(job_path, audio_path, monkeypatch)
    summary_path = job_path.parent / job["prompt"]["summary_path"]
    summary_path.write_text(" \n", encoding="utf-8")

    assert complete_summary.main([str(job_path)]) == 1

    terminal = capsys.readouterr()
    assert terminal.out == ""
    assert terminal.err.startswith("Summary validation failed:\n")
    assert (
        len(list((workspace_tmp_path / ".cache" / "logs").glob("complete-*.log"))) == 1
    )
    assert not list(job_path.parent.glob("complete-*.log"))


@pytest.mark.parametrize("missing", ["source", "prompt"])
def test_complete_reopens_finished_job_when_required_artifact_is_missing(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing: str,
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    job, _ = import_transcription(job_path, audio_path, monkeypatch)
    summary_path = job_path.parent / job["prompt"]["summary_path"]
    summary_path.write_text("# 总结\n\n转写支持的完整总结。\n", encoding="utf-8")
    complete_summary.complete_summary(job_path)
    artifact = (
        job_path.parent / job["transcript"]["path"]
        if missing == "source"
        else job_path.parent / job["prompt"]["path"]
    )
    artifact.unlink()

    with pytest.raises(ValueError, match="does not exist"):
        complete_summary.complete_summary(job_path)

    assert read_json(job_path)["status"] == "prompt_ready"
    if missing == "prompt":
        continue_summary.continue_summary(job_path)
        completed, validation = complete_summary.complete_summary(job_path)
        assert validation.ok and completed["status"] == "complete"
