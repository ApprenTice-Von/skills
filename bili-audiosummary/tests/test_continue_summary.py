from pathlib import Path

import pytest

import scripts.complete_summary as complete_summary
import scripts.continue_summary as continue_summary
from scripts.summary_job import JobValidationError
from scripts.transcription_input import TranscriptionInput, TranscriptionInputError
from scripts.utils import read_json, write_json


def make_needs_job(root: Path) -> tuple[Path, Path]:
    result_dir = root / "results" / "BVTEST"
    resource_dir = result_dir / "resource"
    resource_dir.mkdir(parents=True)
    audio_path = resource_dir / "BVTEST.m4a"
    audio_path.write_bytes(b"source audio")
    write_json(resource_dir / "fetch_manifest.json", {"id": "BVTEST"})
    job_path = result_dir / "summary_job.json"
    write_json(
        job_path,
        {
            "status": "needs_transcription",
            "video": {
                "bvid": "BVTEST",
                "title": "测试视频",
                "url": "https://www.bilibili.com/video/BVTEST/",
                "uploader": "测试作者",
                "summary_language": "zh",
            },
            "resources": {
                "fetch_manifest": "resource/fetch_manifest.json",
                "subtitle": None,
                "audio": "resource/BVTEST.m4a",
                "subtitle_skipped": False,
            },
            "transcript": None,
            "prompt": None,
            "error": None,
        },
    )
    return job_path, audio_path


def transcription(audio_id: str) -> TranscriptionInput:
    return TranscriptionInput(
        audio_id=audio_id,
        language="zh",
        duration=12.0,
        segments=[
            {"id": 0, "start": 0.0, "end": 1.0, "text": "转写文本"},
            {"id": 1, "start": 1.5, "end": 2.0, "text": "结束。"},
        ],
    )


def test_continue_imports_job_local_snapshot(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    expected = transcription(continue_summary._file_sha256(audio_path))
    manifest_path = (workspace_tmp_path / "upstream" / "manifest.json").resolve()
    manifest_path.parent.mkdir()
    manifest_path.write_text("opaque", encoding="utf-8")
    monkeypatch.setattr(continue_summary, "load_transcription", lambda _path: expected)

    job = continue_summary.continue_summary(job_path, manifest_path)

    assert job["status"] == "prompt_ready"
    assert job["transcript"] == {"source": "audio_transcribe", "path": "transcript.md"}
    assert job["video"]["summary_language"] == "zh"
    assert "transcription_manifest" not in job
    markdown = (job_path.parent / "transcript.md").read_text(encoding="utf-8")
    assert "[00:00:00 - 00:00:02] 转写文本结束。" in markdown
    prompt = (job_path.parent / job["prompt"]["path"]).read_text(encoding="utf-8")
    assert "[读取转写数据](transcript.md)" in prompt


def test_continue_requires_absolute_manifest(workspace_tmp_path: Path) -> None:
    job_path, _ = make_needs_job(workspace_tmp_path)
    with pytest.raises(TranscriptionInputError, match="absolute"):
        continue_summary.continue_summary(job_path, Path("manifest.json"))


@pytest.mark.parametrize("failure", ["contract", "audio_identity"])
def test_continue_failure_preserves_job_and_local_artifacts(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    manifest_path = (workspace_tmp_path / "manifest.json").resolve()
    manifest_path.write_text("opaque", encoding="utf-8")
    if failure == "contract":

        def fail(_path: Path) -> TranscriptionInput:
            raise TranscriptionInputError("invalid transcription")

        monkeypatch.setattr(continue_summary, "load_transcription", fail)
    else:
        monkeypatch.setattr(
            continue_summary,
            "load_transcription",
            lambda _path: transcription("a" * 64),
        )
    markdown_path = job_path.parent / "transcript.md"
    prompt_path = job_path.parent / "BVTEST_summary_prompt.md"
    markdown_path.write_text("keep markdown", encoding="utf-8")
    prompt_path.write_text("keep prompt", encoding="utf-8")
    summary_path = job_path.parent / "BVTEST_summary_zh.md"
    summary_path.write_text("keep user summary", encoding="utf-8")
    before = read_json(job_path)

    with pytest.raises(TranscriptionInputError):
        continue_summary.continue_summary(job_path, manifest_path)

    assert read_json(job_path) == before
    assert markdown_path.read_text(encoding="utf-8") == "keep markdown"
    assert prompt_path.read_text(encoding="utf-8") == "keep prompt"
    assert summary_path.read_text(encoding="utf-8") == "keep user summary"
    assert audio_path.is_file()


def test_continue_rejects_job_local_path_escape(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_path, _ = make_needs_job(workspace_tmp_path)
    job = read_json(job_path)
    job["resources"]["audio"] = "../outside.m4a"
    write_json(job_path, job)
    monkeypatch.setattr(
        continue_summary, "load_transcription", lambda _path: transcription("a" * 64)
    )

    with pytest.raises(ValueError, match="escapes"):
        continue_summary.continue_summary(job_path, workspace_tmp_path.resolve())


def test_continue_reuses_local_snapshot_without_reading_upstream(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    manifest_path = (workspace_tmp_path / "manifest.json").resolve()
    manifest_path.write_text("opaque", encoding="utf-8")
    monkeypatch.setattr(
        continue_summary,
        "load_transcription",
        lambda _path: transcription(continue_summary._file_sha256(audio_path)),
    )
    first = continue_summary.continue_summary(job_path, manifest_path)

    def unexpected(_path: Path) -> TranscriptionInput:
        raise AssertionError("published jobs must not reload upstream transcription")

    monkeypatch.setattr(continue_summary, "load_transcription", unexpected)
    assert continue_summary.continue_summary(job_path) == first


def test_continue_main_keeps_log_in_cache_and_stdout_contract(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    manifest_path = (workspace_tmp_path / "manifest.json").resolve()
    manifest_path.write_text("opaque", encoding="utf-8")
    monkeypatch.setattr(
        continue_summary,
        "load_transcription",
        lambda _path: transcription(continue_summary._file_sha256(audio_path)),
    )

    assert (
        continue_summary.main(
            [str(job_path), "--transcription-manifest", str(manifest_path)]
        )
        == 0
    )

    terminal = capsys.readouterr()
    assert terminal.out == f"Summary job is prompt_ready: {job_path.resolve()}\n"
    assert terminal.err == ""
    assert (
        len(list((workspace_tmp_path / ".cache" / "logs").glob("continue-*.log"))) == 1
    )
    assert not list(job_path.parent.glob("continue-*.log"))


def test_continue_main_keeps_failure_log_in_cache(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    job_path, _audio_path = make_needs_job(workspace_tmp_path)
    manifest_path = (workspace_tmp_path / "manifest.json").resolve()
    manifest_path.write_text("opaque", encoding="utf-8")
    monkeypatch.setattr(
        continue_summary,
        "load_transcription",
        lambda _path: transcription("a" * 64),
    )

    assert (
        continue_summary.main(
            [str(job_path), "--transcription-manifest", str(manifest_path)]
        )
        == 1
    )

    terminal = capsys.readouterr()
    assert terminal.out == ""
    assert "Error: transcription result audio does not match" in terminal.err
    logs = list((workspace_tmp_path / ".cache" / "logs").glob("continue-*.log"))
    assert len(logs) == 1
    assert "Traceback (most recent call last)" in logs[0].read_text(encoding="utf-8")


def test_explicit_manifest_reimports_and_deletes_previous_summary(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    payload = transcription(continue_summary._file_sha256(audio_path))
    monkeypatch.setattr(continue_summary, "load_transcription", lambda _path: payload)
    manifest = (workspace_tmp_path / "manifest.json").resolve()
    job = continue_summary.continue_summary(job_path, manifest)
    summary = job_path.parent / job["prompt"]["summary_path"]
    summary.write_text("user summary", encoding="utf-8")
    job["status"] = "complete"
    write_json(job_path, job)
    payload.segments[0]["text"] = "新的转写"

    updated = continue_summary.continue_summary(job_path, manifest)

    assert updated["status"] == "prompt_ready"
    assert "新的转写" in (job_path.parent / "transcript.md").read_text(encoding="utf-8")
    assert not summary.exists()
    assert not list(job_path.parent.glob("*.superseded-*.md"))
    assert audio_path.is_file()
    _, validation = complete_summary.complete_summary(job_path)
    assert not validation.ok


def test_language_change_preserves_transcript_and_deletes_old_summaries(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_path, audio_path = make_needs_job(workspace_tmp_path)
    monkeypatch.setattr(
        continue_summary,
        "load_transcription",
        lambda _path: transcription(continue_summary._file_sha256(audio_path)),
    )
    job = continue_summary.continue_summary(
        job_path, (workspace_tmp_path / "manifest.json").resolve()
    )
    transcript_path = job_path.parent / "transcript.md"
    before = transcript_path.read_bytes()
    old_zh = job_path.parent / job["prompt"]["summary_path"]
    old_zh.write_text("old zh", encoding="utf-8")
    existing_en = job_path.parent / "BVTEST_summary_en.md"
    existing_en.write_text("existing en", encoding="utf-8")

    updated = continue_summary.continue_summary(job_path, summary_language="en")

    assert updated["status"] == "prompt_ready"
    assert updated["video"]["summary_language"] == "en"
    assert updated["prompt"]["summary_path"] == "BVTEST_summary_en.md"
    assert transcript_path.read_bytes() == before
    assert not old_zh.exists()
    assert not existing_en.exists()
    assert not list(job_path.parent.glob("*.superseded-*.md"))


@pytest.mark.parametrize(
    "explicit_language, expected", [(None, "zh"), ("en", "en"), ("de", "de")]
)
def test_reimport_keeps_summary_language_when_transcript_language_changes(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit_language: str | None,
    expected: str,
) -> None:
    from dataclasses import replace

    job_path, audio_path = make_needs_job(workspace_tmp_path)
    payload = transcription(continue_summary._file_sha256(audio_path))
    monkeypatch.setattr(continue_summary, "load_transcription", lambda _path: payload)
    manifest = (workspace_tmp_path / "manifest.json").resolve()
    continue_summary.continue_summary(
        job_path, manifest, summary_language=explicit_language
    )
    payload = replace(payload, language="ja")

    job = continue_summary.continue_summary(job_path, manifest)

    assert job["prompt"]["summary_path"] == f"BVTEST_summary_{expected}.md"
    assert job["video"]["summary_language"] == expected


@pytest.mark.parametrize(
    "language",
    ["en", "ja", "pt-BR", None, "und", "unknown", "not a tag"],
)
def test_default_summary_is_chinese_regardless_of_transcript_language(
    workspace_tmp_path, monkeypatch, language
):
    from dataclasses import replace

    job_path, audio = make_needs_job(workspace_tmp_path)
    payload = replace(
        transcription(continue_summary._file_sha256(audio)), language=language
    )
    monkeypatch.setattr(continue_summary, "load_transcription", lambda _path: payload)
    job = continue_summary.continue_summary(
        job_path, (workspace_tmp_path / "manifest.json").resolve()
    )
    assert job["video"]["summary_language"] == "zh"
    assert job["prompt"]["summary_path"] == "BVTEST_summary_zh.md"
    summary = job_path.parent / job["prompt"]["summary_path"]
    summary.write_text("中文总结。", encoding="utf-8")
    completed, validation = complete_summary.complete_summary(job_path)
    assert validation.ok
    prompt = job_path.parent / job["prompt"]["path"]
    prompt.unlink()
    monkeypatch.setattr(
        continue_summary,
        "load_transcription",
        lambda _path: pytest.fail("restoration must use the local snapshot"),
    )

    assert continue_summary.continue_summary(job_path) == completed
    assert summary.read_text(encoding="utf-8") == "中文总结。"
    assert "总结语言：中文（zh）。" in prompt.read_text(encoding="utf-8")

    regenerated = continue_summary.continue_summary(job_path, regenerate_summary=True)
    assert regenerated == {**completed, "status": "prompt_ready"}
    assert not summary.exists()
    assert not list(job_path.parent.glob("*.superseded-*.md"))


def test_switch_language_with_cli_deletes_completed_summary(
    workspace_tmp_path, monkeypatch
):
    job_path, summary = completed_job_with_summary(workspace_tmp_path, monkeypatch)
    transcript = (job_path.parent / "transcript.md").read_bytes()

    assert continue_summary.main([str(job_path), "--summary-language", "ru"]) == 0

    switched = read_json(job_path)
    assert switched["status"] == "prompt_ready"
    assert switched["video"]["summary_language"] == "ru"
    assert switched["prompt"]["summary_path"] == "BVTEST_summary_ru.md"
    assert (job_path.parent / "transcript.md").read_bytes() == transcript
    assert not summary.exists()
    assert not list(job_path.parent.glob("*.superseded-*.md"))
    assert continue_summary.continue_summary(job_path) == switched


@pytest.mark.parametrize("language", ["../fr", "pt-BR", "es"])
def test_invalid_summary_language_does_not_modify_job(
    workspace_tmp_path, monkeypatch, language
):
    job_path, summary = completed_job_with_summary(workspace_tmp_path, monkeypatch)
    before = job_path.read_bytes()
    with pytest.raises(ValueError, match="summary language must be one of"):
        continue_summary.continue_summary(job_path, summary_language=language)
    assert job_path.read_bytes() == before
    assert summary.read_text(encoding="utf-8") == "existing user summary"


@pytest.mark.parametrize("language", ["en", "fr"])
def test_persisted_summary_language_survives_restore_and_reimport(
    workspace_tmp_path, monkeypatch, language
):
    job_path, summary = completed_job_with_summary(workspace_tmp_path, monkeypatch)
    job = read_json(job_path)
    previous_summary = summary.with_name(f"BVTEST_summary_{language}.md")
    summary.rename(previous_summary)
    job["video"]["summary_language"] = language
    job["prompt"]["summary_path"] = previous_summary.name
    write_json(job_path, job)

    assert continue_summary.continue_summary(job_path) == job
    assert previous_summary.read_text(encoding="utf-8") == "existing user summary"

    imported = continue_summary.continue_summary(
        job_path, (workspace_tmp_path / "manifest.json").resolve()
    )
    assert imported["video"]["summary_language"] == language
    assert imported["prompt"]["summary_path"] == previous_summary.name
    assert imported["status"] == "prompt_ready"
    assert not previous_summary.exists()


def test_unsupported_existing_language_requires_explicit_supported_selection(
    workspace_tmp_path, monkeypatch
):
    job_path, summary = completed_job_with_summary(workspace_tmp_path, monkeypatch)
    job = read_json(job_path)
    old_summary = summary.with_name("BVTEST_summary_pt-br.md")
    summary.rename(old_summary)
    job["video"]["summary_language"] = "pt-br"
    job["prompt"]["summary_path"] = old_summary.name
    write_json(job_path, job)
    before = job_path.read_bytes()

    with pytest.raises(ValueError, match="summary language must be one of"):
        continue_summary.continue_summary(job_path)
    assert job_path.read_bytes() == before
    assert old_summary.read_text(encoding="utf-8") == "existing user summary"

    updated = continue_summary.continue_summary(job_path, summary_language="zh")
    assert updated["status"] == "prompt_ready"
    assert updated["video"]["summary_language"] == "zh"
    assert updated["prompt"]["summary_path"] == "BVTEST_summary_zh.md"
    assert not old_summary.exists()
    assert not list(job_path.parent.glob("*.superseded-*.md"))


@pytest.mark.parametrize("language", ["es", "pt-BR"])
def test_continue_cli_rejects_unsupported_summary_languages(language):
    with pytest.raises(SystemExit) as exc:
        continue_summary.parse_args(
            ["summary_job.json", "--summary-language", language]
        )
    assert exc.value.code == 2


def completed_job_with_summary(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    job_path, audio = make_needs_job(root)
    monkeypatch.setattr(
        continue_summary,
        "load_transcription",
        lambda _path: transcription(continue_summary._file_sha256(audio)),
    )
    job = continue_summary.continue_summary(
        job_path, (root / "manifest.json").resolve()
    )
    summary = job_path.parent / job["prompt"]["summary_path"]
    summary.write_text("existing user summary", encoding="utf-8")
    job["status"] = "complete"
    write_json(job_path, job)
    return job_path, summary


@pytest.mark.parametrize("initial_status", ["prompt_ready", "complete"])
def test_regenerate_deletes_summary_and_keeps_transcript_and_language(
    workspace_tmp_path, monkeypatch, initial_status
):
    job_path, summary = completed_job_with_summary(workspace_tmp_path, monkeypatch)
    job = read_json(job_path)
    job["status"] = initial_status
    write_json(job_path, job)
    transcript_path = job_path.parent / "transcript.md"
    transcript_before = transcript_path.read_bytes()
    monkeypatch.setattr(
        continue_summary,
        "load_transcription",
        lambda _path: pytest.fail("regeneration must reuse the local transcript"),
    )

    assert continue_summary.main([str(job_path), "--regenerate-summary"]) == 0

    updated = read_json(job_path)
    assert updated == {**job, "status": "prompt_ready"}
    assert transcript_path.read_bytes() == transcript_before
    assert not summary.exists()
    assert not list(job_path.parent.glob("*.superseded-*.md"))
    _, validation = complete_summary.complete_summary(job_path)
    assert not validation.ok
    assert (
        continue_summary.continue_summary(job_path, regenerate_summary=True) == updated
    )


def test_regenerate_requires_transcript_before_mutating_job(workspace_tmp_path):
    job_path, _ = make_needs_job(workspace_tmp_path)
    before = job_path.read_bytes()
    with pytest.raises(JobValidationError, match="before a transcript is available"):
        continue_summary.continue_summary(
            job_path, summary_language="en", regenerate_summary=True
        )
    assert job_path.read_bytes() == before


@pytest.mark.parametrize("damage", ["old_version", "unknown_field", "missing_field"])
def test_incompatible_job_preserves_user_summary_and_artifacts(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    job_path, _summary = completed_job_with_summary(workspace_tmp_path, monkeypatch)
    job = read_json(job_path)
    if damage == "old_version":
        job["schema_version"] = 2
    elif damage == "unknown_field":
        job["extra"] = True
    else:
        del job["status"]
    write_json(job_path, job)
    before = {
        path: path.read_bytes() for path in job_path.parent.rglob("*") if path.is_file()
    }

    with pytest.raises(JobValidationError, match="invalid top-level shape"):
        continue_summary.continue_summary(job_path, summary_language="en")

    assert {
        path: path.read_bytes() for path in job_path.parent.rglob("*") if path.is_file()
    } == before


def test_failed_invalidation_does_not_delete_summary_or_change_input(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_path, summary = completed_job_with_summary(workspace_tmp_path, monkeypatch)
    before = (job_path.parent / "transcript.md").read_bytes()
    monkeypatch.setattr(
        continue_summary,
        "publish_job",
        lambda *_args: (_ for _ in ()).throw(PermissionError("publish denied")),
    )

    with pytest.raises(PermissionError, match="publish denied"):
        continue_summary.continue_summary(job_path, summary_language="en")

    assert read_json(job_path)["status"] == "complete"
    assert summary.read_text(encoding="utf-8") == "existing user summary"
    assert (job_path.parent / "transcript.md").read_bytes() == before


def test_continue_rejects_video_id_that_could_escape_output_directory(
    workspace_tmp_path: Path,
) -> None:
    job_path, _ = make_needs_job(workspace_tmp_path)
    job = read_json(job_path)
    job["video"]["bvid"] = "../outside"
    write_json(job_path, job)

    with pytest.raises(ValueError, match="video.bvid"):
        continue_summary.continue_summary(job_path)

    assert read_json(job_path) == job
