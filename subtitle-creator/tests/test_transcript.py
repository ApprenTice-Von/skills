from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from scripts import (
    bind_transcription,
    generate_subtitle,
    open_subtitle_job,
    subtitle_job,
    subtitle_rendering,
    transcript,
)
from scripts.transcription_input import TranscriptionInput


@pytest.fixture
def task(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    job_path = open_subtitle_job.open_subtitle_job(str(audio))
    manifest = tmp_path / "manifest.json"
    manifest.write_text("opaque")
    snapshot = TranscriptionInput(
        audio_id=subtitle_job.sha256_file(audio),
        provider="fake",
        language="zh",
        duration=6,
        segments=[{"id": i, "start": i, "end": i + 1, "text": f"原文{i}"} for i in range(5)],
        items=[
            {"start": i, "end": i + 1, "text": f"原文{i}", "probability": None} for i in range(5)
        ],
    )
    monkeypatch.setattr(bind_transcription, "load_transcription", lambda _: snapshot)
    path = bind_transcription.bind_transcription(job_path, manifest)
    # 导入后构建精细小数的可信本地基准，不经过 float。
    value = subtitle_job.read_json_object(path, decimal_numbers=True)
    value["duration"] = Decimal("6.12345678901234567890123456789")
    value["segments"][0]["start"] = Decimal("0.00012345678901234567890123456789")
    value["segments"][0]["end"] = Decimal("0.99912345678901234567890123456789")
    subtitle_job.publish_transcript(job_path, subtitle_job.load_job(job_path), baseline=value)
    content = subtitle_job.encode_json_bytes(value)
    return job_path, audio, manifest, value, content


@pytest.mark.parametrize(
    "target,context,ids",
    [
        (2, None, [2]),
        (2, 1, [1, 2, 3]),
        (0, 2, [0, 1, 2]),
        (4, 2, [2, 3, 4]),
        ("all", None, [0, 1, 2, 3, 4]),
        (2, 20, [0, 1, 2, 3, 4]),
    ],
)
def test_show_preserves_artifacts_and_precision(task, target, context, ids):
    job_path, audio, manifest, value, _ = task
    audio.unlink()
    manifest.unlink()
    job = subtitle_job.load_job(job_path)
    files = [
        job_path,
        Path(job["artifacts"]["normalized_transcript"]),
        Path(job["artifacts"]["before_correction"]),
    ]
    before = {p: p.read_bytes() for p in files}
    output = transcript.show_segments(job_path, target, context=context)
    assert output["target_id"] == (None if target == "all" else target)
    assert [s["id"] for s in output["segments"]] == ids
    assert output["segments"] == [value["segments"][i] for i in ids]
    encoded = subtitle_job.transcript_json(output)
    assert json.loads(encoded, parse_float=Decimal) == output
    assert all(p.read_bytes() == content for p, content in before.items())


@pytest.mark.parametrize(
    "start,end,ids",
    [
        (1, 3, [1, 2]),
        (Decimal("0.5"), Decimal("1.5"), [0, 1]),
        (Decimal("0.99912345678901234567890123456789"), 1, []),
        (5, 10, []),
        (0, 100, [0, 1, 2, 3, 4]),
    ],
)
def test_show_time_range_returns_overlapping_segments_without_changes(task, start, end, ids):
    job_path, audio, manifest, _, _ = task
    transcript.edit_segments(job_path, [{"id": 1, "text": "校正后的文字"}])
    subtitle = generate_subtitle.generate_subtitle(job_path)
    audio.unlink()
    manifest.unlink()
    job = subtitle_job.load_job(job_path)
    files = [
        job_path,
        subtitle,
        *(
            Path(job["artifacts"][field])
            for field in ("before_correction", "normalized_transcript")
        ),
    ]
    before = {path: path.read_bytes() for path in files}
    current = transcript.show_segments(job_path, "all")["segments"]
    output = transcript.show_segments(job_path, start=start, end=end)
    assert output == {"target_id": None, "segments": [current[index] for index in ids]}
    assert all(path.read_bytes() == content for path, content in before.items())


def test_show_time_range_cli_preserves_decimal_precision(task, capsys):
    assert transcript.main(["show", str(task[0]), "--start", "0.5", "--end", "1.5"]) == 0
    output = json.loads(capsys.readouterr().out, parse_float=Decimal)
    assert output == {"target_id": None, "segments": task[3]["segments"][:2]}


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--start", "0"],
        ["--end", "1"],
        ["--start", "1", "--end", "1"],
        ["--start", "2", "--end", "1"],
        ["--start", "-1", "--end", "1"],
        ["--start", "nan", "--end", "1"],
        ["--start", "0", "--end", "Infinity"],
        ["--start", "oops", "--end", "1"],
        ["--start", "0", "--end", "1", "--id", "0"],
        ["--start", "0", "--end", "1", "--context", "1"],
    ],
)
def test_invalid_time_range_is_rejected_before_loading_job(task, arguments, capsys):
    before = task[0].read_bytes()
    assert transcript.main(["show", str(task[0]), *arguments]) == 1
    output = capsys.readouterr()
    assert output.out == "" and output.err.startswith("error:")
    assert task[0].read_bytes() == before


def test_edit_reset_records_precision_and_manual_subtitle(task, capsys):
    job_path, _, _, original, baseline = task
    old_subtitle = generate_subtitle.generate_subtitle(job_path)
    old_content = old_subtitle.read_bytes()
    text = '  中文 "引号"\n下一行  '
    first = transcript.edit_segments(job_path, [{"id": 0, "text": text}])
    second = transcript.edit_segments(job_path, [{"id": 2, "text": "校正二"}])
    expected_path = (job_path.parent / subtitle_job.NORMALIZED_FILENAME).resolve()
    assert first == expected_path and second == expected_path
    current = subtitle_job.read_json_object(second, decimal_numbers=True)
    assert current["segments"][0]["text"] == text
    assert current["duration"] == original["duration"]
    assert current["segments"][0]["start"] == original["segments"][0]["start"]
    assert current["segments"][0]["end"] == original["segments"][0]["end"]
    assert current["segments"][1] == original["segments"][1]
    job = subtitle_job.load_job(job_path)
    assert job["changed_segment_ids"] == [0, 2]
    assert job["artifacts"]["subtitle"] is None
    assert Path(job["artifacts"]["before_correction"]).read_bytes() == baseline
    subtitle_job.validate_job(job_path, job)
    assert open_subtitle_job.main([str(task[1])]) == 0
    assert json.loads(capsys.readouterr().out)["subtitle"] is None
    assert old_subtitle.read_bytes() == old_content
    reset = transcript.reset_segments(job_path, 0)
    assert (
        subtitle_job.read_json_object(reset, decimal_numbers=True)["segments"][0]
        == original["segments"][0]
    )
    assert subtitle_job.load_job(job_path)["changed_segment_ids"] == [2]
    repeated = transcript.reset_segments(job_path, 0)
    assert repeated == reset
    generated = generate_subtitle.generate_subtitle(job_path)
    assert "校正二" in generated.read_text(encoding="utf-8-sig")
    assert transcript.reset_segments(job_path, "all").read_bytes() == baseline


@pytest.mark.parametrize(
    "action",
    [
        lambda p: transcript.show_segments(p, -1),
        lambda p: transcript.show_segments(p, 5),
        lambda p: transcript.show_segments(p, "all", context=0),
        lambda p: transcript.show_segments(p, 0, context=-1),
        lambda p: transcript.edit_segments(p, [{"id": 0, "text": ""}]),
        lambda p: transcript.edit_segments(p, [{"id": 0, "text": " \n\t"}]),
        lambda p: transcript.edit_segments(p, [{"id": 5, "text": "x"}]),
        lambda p: transcript.reset_segments(p, 5),
    ],
)
def test_invalid_operation_preserves_job(task, action):
    job_path = task[0]
    before = job_path.read_bytes()
    with pytest.raises(subtitle_job.SubtitleJobError):
        action(job_path)
    assert job_path.read_bytes() == before


@pytest.mark.parametrize(
    "arguments",
    [
        ["show", "--id", "-1"],
        ["show", "--id", "1.0"],
        ["show", "--id", "1-3"],
        ["show", "--id", "all", "--context", "0"],
        ["show", "--id", "0", "--context", "all"],
        ["show", "--id", "0", "--context", "-1"],
        ["edit", "--id", "all", "--text", "x"],
        ["edit", "--id", "0", "--text", " \n"],
        ["reset", "--id", "ALL"],
    ],
)
def test_invalid_cli_arguments_are_not_logged(task, arguments, capsys):
    command, *rest = arguments
    assert transcript.main([command, str(task[0]), *rest]) == 1
    terminal = capsys.readouterr()
    assert terminal.out == "" and terminal.err.startswith("error:")
    assert not list(task[0].parent.glob("transcript-*.log"))


@pytest.mark.parametrize("command", ["show", "edit", "reset"])
@pytest.mark.parametrize("damage", ["baseline", "json", "timeline", "missing"])
def test_invalid_artifacts_refused(task, command, damage):
    job_path = task[0]
    job = subtitle_job.load_job(job_path)
    path = Path(job["artifacts"]["normalized_transcript"])
    if damage == "baseline":
        Path(job["artifacts"]["before_correction"]).write_bytes(b"bad")
    elif damage == "missing":
        path.unlink()
    elif damage == "json":
        path.write_bytes(b"bad")
    else:
        value = subtitle_job.read_json_object(path, decimal_numbers=True)
        value["segments"][0]["end"] = 2
        path.write_text(subtitle_job.transcript_json(value), encoding="utf-8")
    before = job_path.read_bytes()
    with pytest.raises(subtitle_job.SubtitleJobError):
        if command == "show":
            transcript.show_segments(job_path, 0)
        elif command == "edit":
            transcript.edit_segments(job_path, [{"id": 0, "text": "replacement"}])
        else:
            transcript.reset_segments(job_path, 0)
    assert job_path.read_bytes() == before


@pytest.mark.parametrize("artifact", ["before_correction", "normalized_transcript"])
def test_versioned_local_transcript_is_rejected_without_modifying_corrections(task, artifact):
    job_path = task[0]
    transcript.edit_segments(job_path, [{"id": 0, "text": "用户校正"}])
    job = subtitle_job.load_job(job_path)
    path = Path(job["artifacts"][artifact])
    value = subtitle_job.read_json_object(path, decimal_numbers=True)
    value["schema_version"] = 3
    subtitle_job.atomic_write_json(path, value)
    if artifact == "before_correction":
        job["artifacts"]["before_correction_sha256"] = subtitle_job.sha256_file(path)
        subtitle_job.atomic_write_json(job_path, job)
    before = {path: path.read_bytes() for path in job_path.parent.rglob("*") if path.is_file()}

    with pytest.raises(subtitle_job.SubtitleJobError, match="invalid fields"):
        transcript.show_segments(job_path, "all")

    assert {
        path: path.read_bytes() for path in job_path.parent.rglob("*") if path.is_file()
    } == before


def test_cli_external_data_logs_no_text(task, monkeypatch, capsys):
    job_path = task[0]
    data = job_path.parents[2]
    monkeypatch.setenv("SUBTITLE_CREATOR_DATA_DIR", str(data / "other"))
    common = [str(job_path), "--id", "0", "--data-dir", str(data)]
    before = job_path.read_bytes()
    assert transcript.main(["show", *common, "--context", "1"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["target_id"] == 0
    assert job_path.read_bytes() == before
    secret = "私密编辑正文"
    assert transcript.main(["edit", *common, "--text", secret]) == 0
    assert capsys.readouterr().out.startswith("normalized_transcript: ")
    assert transcript.main(["reset", *common]) == 0
    capsys.readouterr()
    assert "schema_version" not in subtitle_job.load_job(job_path)
    for log in (job_path.parents[2] / ".cache" / "logs").glob("transcript-*.log"):
        text = log.read_text(encoding="utf-8")
        assert secret not in text and "原文" not in text
        assert "segments" in text


def test_strict_correction_records_without_subtitle(task):
    job_path = task[0]
    transcript.edit_segments(job_path, [{"id": 1, "text": "changed"}])
    job = subtitle_job.load_job(job_path)
    job["changed_segment_ids"] = []
    with pytest.raises(subtitle_job.SubtitleJobError, match="changed_segment_ids"):
        subtitle_job.validate_job(job_path, job)


@pytest.mark.parametrize("damage", ["missing", "stale"])
def test_segment_operations_allow_unavailable_subtitle(task, damage):
    job_path, audio, manifest, _, _ = task
    subtitle = generate_subtitle.generate_subtitle(job_path)
    if damage == "missing":
        subtitle.unlink()
    else:
        subtitle.write_bytes(b"stale")
    audio.unlink()
    manifest.unlink()
    assert transcript.show_segments(job_path, 0)["target_id"] == 0
    transcript.edit_segments(job_path, [{"id": 0, "text": "校正"}])
    transcript.reset_segments(job_path, 0)
    subtitle_job.validate_job(job_path, subtitle_job.load_job(job_path))


@pytest.mark.parametrize("command", ["show", "edit", "reset"])
def test_segment_operations_do_not_read_or_render_old_subtitle(task, monkeypatch, command):
    job_path = task[0]
    subtitle = generate_subtitle.generate_subtitle(job_path)
    original_read = Path.read_bytes

    def reject_subtitle_read(path):
        if path == subtitle:
            raise PermissionError("old subtitle must not be read")
        return original_read(path)

    def reject_render(*_args, **_kwargs):
        pytest.fail("segment operations must not render subtitles")

    monkeypatch.setattr(Path, "read_bytes", reject_subtitle_read)
    monkeypatch.setattr(subtitle_rendering, "rendered_subtitle_segments", reject_render)

    if command == "show":
        output = transcript.show_segments(job_path, 0)
        assert output["target_id"] == 0
    elif command == "edit":
        output = transcript.edit_segments(job_path, [{"id": 0, "text": "校正"}])
        assert output.is_file()
    else:
        output = transcript.reset_segments(job_path, 0)
        assert output.is_file()


@pytest.mark.parametrize("mode", ["edit", "reset_one", "reset_all"])
def test_unchanged_operation_keeps_paths_and_valid_subtitle(task, mode):
    job_path = task[0]
    generate_subtitle.generate_subtitle(job_path)
    before = subtitle_job.load_job(job_path)
    before_bytes = job_path.read_bytes()
    if mode == "edit":
        path = transcript.edit_segments(
            job_path, [{"id": 0, "text": task[3]["segments"][0]["text"]}]
        )
    elif mode == "reset_one":
        path = transcript.reset_segments(job_path, 0)
    else:
        path = transcript.reset_segments(job_path, "all")
    assert str(path) == before["artifacts"]["normalized_transcript"]
    after = subtitle_job.load_job(job_path)
    assert after["changed_segment_ids"] == []
    assert after == before
    assert job_path.read_bytes() == before_bytes
    subtitle_job.validate_job(job_path, after)


def test_batch_edit_commits_once_and_reuses_baseline(task, monkeypatch, capsys):
    job_path = task[0]
    before = subtitle_job.load_job(job_path)
    baseline_path = Path(before["artifacts"]["before_correction"])
    baseline_stat = baseline_path.stat()
    edits_file = job_path.parent / "edits.json"
    edits_file.write_text(
        json.dumps(
            [{"id": 0, "text": '  引号"与换行\n'}, {"id": 3, "text": "私密批量校正"}],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    commits = []
    original_commit = subtitle_job.atomic_write_json

    def commit(path, value):
        commits.append(value)
        original_commit(path, value)

    monkeypatch.setattr(subtitle_job, "atomic_write_json", commit)
    assert transcript.main(["edit", str(job_path), "--edits-file", str(edits_file)]) == 0
    assert capsys.readouterr().out.startswith("normalized_transcript: ")
    assert len(commits) == 1
    after = subtitle_job.load_job(job_path)
    assert after["changed_segment_ids"] == [0, 3]
    assert after["artifacts"]["before_correction"] == str(baseline_path)
    assert baseline_path.stat().st_mtime_ns == baseline_stat.st_mtime_ns
    assert (
        subtitle_job.sha256_file(baseline_path) == before["artifacts"]["before_correction_sha256"]
    )
    segments = transcript.show_segments(job_path, "all")["segments"]
    assert segments[0]["text"] == '  引号"与换行\n'
    assert segments[3]["text"] == "私密批量校正"
    subtitle = generate_subtitle.generate_subtitle(job_path)
    unchanged = job_path.read_bytes()
    commits.clear()
    assert transcript.main(["edit", str(job_path), "--edits-file", str(edits_file)]) == 0
    assert not commits
    assert job_path.read_bytes() == unchanged
    assert subtitle.is_file()
    logs = (job_path.parents[2] / ".cache" / "logs").glob("transcript-*.log")
    assert all("私密批量校正" not in path.read_text(encoding="utf-8") for path in logs)


@pytest.mark.parametrize(
    "edits",
    [
        [],
        {},
        [{"id": 0, "text": "valid"}, {"id": 5, "text": "invalid"}],
        [{"id": 0, "text": "first"}, {"id": 0, "text": "second"}],
        [{"id": True, "text": "invalid"}],
        [{"id": 0, "text": " \n"}],
        [{"id": 0, "text": "x", "start": 2}],
    ],
)
def test_invalid_batch_changes_nothing(task, edits, capsys):
    job_path = task[0]
    generate_subtitle.generate_subtitle(job_path)
    before = {path: path.read_bytes() for path in job_path.parent.rglob("*") if path.is_file()}
    edits_file = task[1].parent / "edits.json"
    edits_file.write_text(json.dumps(edits), encoding="utf-8")
    assert transcript.main(["edit", str(job_path), "--edits-file", str(edits_file)]) == 1
    assert capsys.readouterr().out == ""
    assert all(path.read_bytes() == content for path, content in before.items())


def test_batch_file_cannot_mix_single_edit_arguments(task, capsys):
    job_path = task[0]
    assert (
        transcript.main(
            ["edit", str(job_path), "--edits-file", "missing.json", "--id", "0", "--text", "x"]
        )
        == 1
    )
    assert "cannot be combined" in capsys.readouterr().err


def test_write_failure_cleans_temp_files_without_corrupting_transcript(task, monkeypatch):
    job_path = task[0]
    before = job_path.read_bytes()
    current = Path(subtitle_job.load_job(job_path)["artifacts"]["normalized_transcript"])
    content = current.read_bytes()

    def fail_replace(*_args, **_kwargs):
        raise OSError("replace failed")

    monkeypatch.setattr(subtitle_job.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        transcript.edit_segments(
            job_path, [{"id": 0, "text": "first"}, {"id": 2, "text": "second"}]
        )
    assert job_path.read_bytes() == before
    assert current.read_bytes() == content
    assert list(job_path.parent.glob("*.tmp")) == []


# 原 test_transcript_reset.py 合并用例
@pytest.mark.parametrize("damage", ["edited", "missing", "json", "timeline"])
def test_reset_all_restores_bound_snapshot_without_audio_or_upstream(task, damage):
    job_path, audio, manifest, _, baseline = task
    normalized_path = Path(subtitle_job.load_job(job_path)["artifacts"]["normalized_transcript"])
    transcript.edit_segments(job_path, [{"id": 0, "text": "校正文本"}])
    generate_subtitle.generate_subtitle(job_path)
    if damage == "missing":
        normalized_path.unlink()
    elif damage == "json":
        normalized_path.write_bytes(b"invalid JSON")
    elif damage == "timeline":
        normalized = subtitle_job.read_json_object(normalized_path, decimal_numbers=True)
        normalized["segments"][0]["start"] = Decimal("0.5")
        subtitle_job.atomic_write_json(normalized_path, normalized)
    audio.unlink()
    manifest.unlink()

    restored = transcript.reset_segments(job_path, "all")

    assert restored == normalized_path
    assert restored.read_bytes() == baseline
    job = subtitle_job.load_job(job_path)
    assert job["status"] == "transcription_bound"
    assert job["changed_segment_ids"] == []
    assert job["artifacts"]["subtitle"] is None
    assert Path(job["artifacts"]["before_correction"]).read_bytes() == baseline
    subtitle_job.validate_job(job_path, job)
    assert generate_subtitle.generate_subtitle(job_path).is_file()
    assert transcript.reset_segments(job_path, "all").read_bytes() == baseline


@pytest.mark.parametrize("field,value", [("start", False), ("end", True)])
def test_reset_all_repairs_boolean_timestamps_when_text_is_unchanged(
    tmp_path, monkeypatch, field, value
):
    audio = tmp_path / "bool.wav"
    audio.write_bytes(b"bool audio")
    job_path = open_subtitle_job.open_subtitle_job(str(audio))
    manifest = tmp_path / "manifest.json"
    manifest.write_text("opaque")
    snapshot = TranscriptionInput(
        audio_id=subtitle_job.sha256_file(audio),
        provider="fake",
        language="zh",
        duration=2,
        segments=[{"id": 0, "start": 0, "end": 1, "text": "原始文本"}],
        items=[{"start": 0, "end": 1, "text": "原始文本", "probability": None}],
    )
    monkeypatch.setattr(bind_transcription, "load_transcription", lambda _: snapshot)
    normalized_path = bind_transcription.bind_transcription(job_path, manifest)
    baseline = Path(subtitle_job.load_job(job_path)["artifacts"]["before_correction"]).read_bytes()
    generate_subtitle.generate_subtitle(job_path)
    normalized = subtitle_job.read_json_object(normalized_path, decimal_numbers=True)
    normalized["segments"][0][field] = value
    subtitle_job.atomic_write_json(normalized_path, normalized)
    with pytest.raises(subtitle_job.SubtitleJobError, match="must be a JSON number"):
        generate_subtitle.generate_subtitle(job_path)

    restored = transcript.reset_segments(job_path, "all")

    assert restored.read_bytes() == baseline
    restored_job = subtitle_job.load_job(job_path)
    assert restored_job["changed_segment_ids"] == []
    assert restored_job["artifacts"]["subtitle"] is None
    subtitle_job.validate_job(job_path, restored_job)
    assert generate_subtitle.generate_subtitle(job_path).is_file()


def test_reset_all_rejects_damaged_baseline_without_publishing(task):
    job_path = task[0]
    job = subtitle_job.load_job(job_path)
    normalized_path = Path(job["artifacts"]["normalized_transcript"])
    before = job_path.read_bytes()
    normalized_bytes = normalized_path.read_bytes()
    Path(job["artifacts"]["before_correction"]).write_bytes(b"damaged")
    with pytest.raises(subtitle_job.SubtitleJobError, match="digest mismatch"):
        transcript.reset_segments(job_path, "all")
    assert job_path.read_bytes() == before
    assert normalized_path.read_bytes() == normalized_bytes


def test_reset_rejects_unbound_job_and_relative_path(tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    job_path = open_subtitle_job.open_subtitle_job(str(audio))
    with pytest.raises(subtitle_job.SubtitleJobError, match="no bound transcription"):
        transcript.reset_segments(job_path, "all")
    with pytest.raises(subtitle_job.SubtitleJobError, match="absolute"):
        transcript.reset_segments(Path("subtitle_job.json"), "all")


def test_reset_cli_outputs_current_path_and_keeps_log(task, capsys):
    job_path = task[0]
    assert transcript.main(["reset", str(job_path), "--id", "all"]) == 0
    output = capsys.readouterr()
    job = subtitle_job.load_job(job_path)
    assert output.out == f"normalized_transcript: {job['artifacts']['normalized_transcript']}\n"
    assert output.err == ""
    assert len(list((job_path.parents[2] / ".cache" / "logs").glob("transcript-*.log"))) == 1
