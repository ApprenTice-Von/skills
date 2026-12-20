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
    content = (subtitle_job.transcript_json(value) + "\n").encode("utf-8")
    subtitle_job.publish_transcript(job_path, subtitle_job.load_job(job_path), content)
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
    output = transcript.operate("show", job_path, target, context=context)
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
    transcript.operate("edit", job_path, 1, text="校正后的文字")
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
    current = transcript.operate("show", job_path, "all")["segments"]
    output = transcript.operate("show", job_path, start=start, end=end)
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
    first = transcript.operate("edit", job_path, 0, text=text)
    second = transcript.operate("edit", job_path, 2, text="校正二")
    assert second != first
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
    reset = transcript.operate("reset", job_path, 0)
    assert (
        subtitle_job.read_json_object(reset, decimal_numbers=True)["segments"][0]
        == original["segments"][0]
    )
    assert subtitle_job.load_job(job_path)["changed_segment_ids"] == [2]
    repeated = transcript.operate("reset", job_path, 0)
    assert repeated == reset
    generated = generate_subtitle.generate_subtitle(job_path)
    assert "校正二" in generated.read_text(encoding="utf-8-sig")
    assert transcript.operate("reset", job_path, "all").read_bytes() == baseline


@pytest.mark.parametrize(
    "command,id,text,context",
    [
        ("show", -1, None, None),
        ("show", 5, None, None),
        ("edit", "all", "x", None),
        ("edit", 0, "", None),
        ("edit", 0, " \n\t", None),
        ("show", "all", None, 0),
        ("show", 0, None, -1),
        ("reset", 5, None, None),
        ("edit", 5, "x", None),
    ],
)
def test_invalid_operation_preserves_job(task, command, id, text, context):
    job_path = task[0]
    before = job_path.read_bytes()
    with pytest.raises(subtitle_job.SubtitleJobError):
        transcript.operate(command, job_path, id, text=text, context=context)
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
        transcript.operate(command, job_path, 0, text="replacement")
    assert job_path.read_bytes() == before


@pytest.mark.parametrize("command", ["edit", "reset"])
@pytest.mark.parametrize("failure", ["write", "validation", "commit"])
def test_publish_failure_keeps_existing_results(task, monkeypatch, command, failure):
    job_path = task[0]
    if command == "reset":
        transcript.operate("edit", job_path, 0, text="changed")
    subtitle = generate_subtitle.generate_subtitle(job_path)
    normalized = Path(subtitle_job.load_job(job_path)["artifacts"]["normalized_transcript"])
    baseline = Path(subtitle_job.load_job(job_path)["artifacts"]["before_correction"])
    before = {p: p.read_bytes() for p in (job_path, normalized, baseline, subtitle)}
    directories = set(job_path.parent.glob("transcript-*/"))
    original_open = Path.open

    def fail(*args, **kwargs):
        raise OSError("injected publication failure")

    def fail_write(path, mode="r", *args, **kwargs):
        if mode == "wb":
            fail()
        return original_open(path, mode, *args, **kwargs)

    if failure == "commit":
        monkeypatch.setattr(subtitle_job, "atomic_write_json", fail)
    elif failure == "validation":
        original_validate = subtitle_job.validate_job

        def fail_validation(path, job, **kwargs):
            if Path(job["artifacts"]["normalized_transcript"]) != normalized:
                fail()
            return original_validate(path, job, **kwargs)

        monkeypatch.setattr(subtitle_job, "validate_job", fail_validation)
    else:
        monkeypatch.setattr(Path, "open", fail_write)
    with pytest.raises(OSError, match="publication failure"):
        transcript.operate(command, job_path, 0, text="changed")
    assert all(p.read_bytes() == content for p, content in before.items())
    assert set(job_path.parent.glob("transcript-*/")) == directories


@pytest.mark.parametrize("artifact", ["before_correction", "normalized_transcript"])
def test_versioned_local_transcript_is_rejected_without_modifying_corrections(task, artifact):
    job_path = task[0]
    transcript.operate("edit", job_path, 0, text="用户校正")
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
        transcript.operate("show", job_path, "all")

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
    transcript.operate("edit", job_path, 1, text="changed")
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
    assert transcript.operate("show", job_path, 0)["target_id"] == 0
    transcript.operate("edit", job_path, 0, text="校正")
    transcript.operate("reset", job_path, 0)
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

    output = transcript.operate(command, job_path, 0, text="校正")

    if command == "show":
        assert isinstance(output, dict)
        assert output["target_id"] == 0
    else:
        assert isinstance(output, Path)
        assert output.is_file()


@pytest.mark.parametrize("command,target", [("edit", 0), ("reset", 0), ("reset", "all")])
def test_unchanged_operation_keeps_paths_and_valid_subtitle(task, command, target):
    job_path = task[0]
    generate_subtitle.generate_subtitle(job_path)
    before = subtitle_job.load_job(job_path)
    before_bytes = job_path.read_bytes()
    path = transcript.operate(command, job_path, target, text=task[3]["segments"][0]["text"])
    assert str(path) == before["artifacts"]["normalized_transcript"]
    after = subtitle_job.load_job(job_path)
    assert after["changed_segment_ids"] == []
    assert after == before
    assert job_path.read_bytes() == before_bytes
    subtitle_job.validate_job(job_path, after)


def test_batch_edit_commits_once_and_reuses_baseline(task, monkeypatch, capsys, caplog):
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
    # 校验会读取基准，访问时间可改变；内容与写入时间必须保持不变。
    assert baseline_path.stat().st_mtime_ns == baseline_stat.st_mtime_ns
    assert (
        subtitle_job.sha256_file(baseline_path) == before["artifacts"]["before_correction_sha256"]
    )
    assert "cannot clean transcript directory" not in caplog.text
    segments = transcript.operate("show", job_path, "all")["segments"]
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


def test_failed_batch_commit_preserves_all_segments(task, monkeypatch):
    job_path = task[0]
    before = job_path.read_bytes()
    current = Path(subtitle_job.load_job(job_path)["artifacts"]["normalized_transcript"])
    content = current.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("batch commit failed")

    monkeypatch.setattr(subtitle_job, "atomic_write_json", fail)
    with pytest.raises(OSError, match="batch commit failed"):
        transcript.operate(
            "edit", job_path, edits=[{"id": 0, "text": "first"}, {"id": 2, "text": "second"}]
        )
    assert job_path.read_bytes() == before
    assert current.read_bytes() == content


@pytest.mark.parametrize("command", ["bind", "edit", "reset", "reset_all"])
def test_repeated_publication_reclaims_only_replaced_snapshot(task, monkeypatch, command):
    job_path, _, manifest, _, _ = task
    unrelated = job_path.parent / ("transcript-" + "f" * 32)
    unrelated.mkdir()
    user_file = unrelated / "notes.txt"
    user_file.write_text("keep")
    original_commit = subtitle_job.atomic_write_json

    def commit(path, job):
        old = subtitle_job.load_job(path)
        for field in ("before_correction", "normalized_transcript"):
            assert Path(old["artifacts"][field]).is_file()
            assert Path(job["artifacts"][field]).is_file()
        original_commit(path, job)

    monkeypatch.setattr(subtitle_job, "atomic_write_json", commit)
    baseline_dir = Path(subtitle_job.load_job(job_path)["artifacts"]["before_correction"]).parent
    for index in range(4):
        if command in {"reset", "reset_all"}:
            transcript.operate("edit", job_path, 0, text=f"replacement-{index}")
        old_dir = Path(subtitle_job.load_job(job_path)["artifacts"]["normalized_transcript"]).parent
        if command == "bind":
            current = bind_transcription.bind_transcription(job_path, manifest)
        elif command == "edit":
            current = transcript.operate("edit", job_path, 0, text=f"replacement-{index}")
        else:
            current = transcript.operate("reset", job_path, "all" if command == "reset_all" else 0)
        active_baseline = Path(subtitle_job.load_job(job_path)["artifacts"]["before_correction"])
        assert not (old_dir / subtitle_job.NORMALIZED_FILENAME).exists()
        assert set(job_path.parent.glob("transcript-*/")) == {
            current.parent,
            active_baseline.parent,
            unrelated,
        }
        if command != "bind":
            assert active_baseline.parent == baseline_dir
        assert user_file.read_text() == "keep"
        subtitle_job.validate_job(job_path, subtitle_job.load_job(job_path))


@pytest.mark.parametrize("failure", ["validation", "replace"])
def test_failed_reset_all_cleans_candidate_snapshot(task, monkeypatch, failure):
    job_path = task[0]
    transcript.operate("edit", job_path, 0, text="changed")
    before = job_path.read_bytes()
    directories = set(job_path.parent.glob("transcript-*/"))

    def fail(*args, **kwargs):
        raise OSError("injected publication failure")

    if failure == "validation":
        monkeypatch.setattr(subtitle_job, "validate_job", fail)
    else:
        monkeypatch.setattr(subtitle_job.os, "replace", fail)
    with pytest.raises(OSError, match="publication failure"):
        transcript.operate("reset", job_path, "all")
    assert job_path.read_bytes() == before
    assert set(job_path.parent.glob("transcript-*/")) == directories
    assert not list(job_path.parent.glob(".subtitle_job.json.*.tmp"))


@pytest.mark.parametrize("committed", [False, True])
def test_cleanup_failure_preserves_publication_outcome(task, monkeypatch, caplog, committed):
    job_path = task[0]
    before = job_path.read_bytes()
    old = subtitle_job.load_job(job_path)
    old_path = Path(old["artifacts"]["normalized_transcript"])
    original_unlink = Path.unlink

    def fail_unlink(path, *args, **kwargs):
        if path.name == subtitle_job.NORMALIZED_FILENAME:
            raise PermissionError("injected cleanup failure")
        return original_unlink(path, *args, **kwargs)

    def fail_commit(*args, **kwargs):
        raise OSError("injected commit failure")

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    if committed:
        current = transcript.operate("edit", job_path, 0, text="replacement")
        assert current != old_path
        subtitle_job.validate_job(job_path, subtitle_job.load_job(job_path))
    else:
        monkeypatch.setattr(subtitle_job, "atomic_write_json", fail_commit)
        with pytest.raises(OSError, match="commit failure"):
            transcript.operate("edit", job_path, 0, text="replacement")
        assert job_path.read_bytes() == before
        assert old_path.is_file()
        subtitle_job.validate_job(job_path, old)
    assert "cleanup failure" in caplog.text


def test_publication_keeps_user_files_in_replaced_snapshot(task):
    job_path = task[0]
    old_dir = Path(subtitle_job.load_job(job_path)["artifacts"]["normalized_transcript"]).parent
    notes = old_dir / "notes.txt"
    notes.write_text("keep")
    current = transcript.operate("edit", job_path, 0, text="changed")
    assert notes.read_text() == "keep"
    assert not (old_dir / subtitle_job.NORMALIZED_FILENAME).exists()
    assert (old_dir / subtitle_job.BEFORE_CORRECTION_FILENAME).is_file()
    assert current.is_file()


@pytest.mark.parametrize("stage", ["before_replace", "after_replace", "directory_sync"])
def test_interrupted_commit_keeps_persisted_snapshot(task, monkeypatch, stage):
    job_path = task[0]
    old_job = subtitle_job.load_job(job_path)
    old_dir = Path(old_job["artifacts"]["normalized_transcript"]).parent
    original_replace = subtitle_job.os.replace
    original_open = subtitle_job.os.open

    def interrupt_replace(source, destination):
        if stage == "after_replace":
            original_replace(source, destination)
        raise KeyboardInterrupt("injected commit interruption")

    def interrupt_sync(path, flags, *args, **kwargs):
        if Path(path) == job_path.parent:
            raise KeyboardInterrupt("injected commit interruption")
        return original_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as patch:
        if stage == "directory_sync":
            patch.setattr(subtitle_job.os, "open", interrupt_sync)
        else:
            patch.setattr(subtitle_job.os, "replace", interrupt_replace)
        with pytest.raises(KeyboardInterrupt, match="commit interruption"):
            transcript.operate("edit", job_path, 0, text="replacement")

    current_job = subtitle_job.load_job(job_path)
    current_dir = Path(current_job["artifacts"]["normalized_transcript"]).parent
    subtitle_job.validate_job(job_path, current_job)
    baseline_dir = Path(current_job["artifacts"]["before_correction"]).parent
    assert set(job_path.parent.glob("transcript-*/")) == {current_dir, baseline_dir}
    if stage == "before_replace":
        assert current_job == old_job
    else:
        assert current_dir != old_dir
        assert (old_dir / subtitle_job.BEFORE_CORRECTION_FILENAME).is_file()
        assert not (old_dir / subtitle_job.NORMALIZED_FILENAME).exists()
        assert transcript.operate("show", job_path, 0)["segments"][0]["text"] == "replacement"


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("uncertainty", ["unreadable", "invalid", "different"])
def test_uncertain_commit_keeps_both_snapshots(task, monkeypatch, caplog, committed, uncertainty):
    job_path = task[0]
    old_job = subtitle_job.load_job(job_path)
    old_dir = Path(old_job["artifacts"]["normalized_transcript"]).parent
    original_commit = subtitle_job.atomic_write_json
    original_load = subtitle_job.load_job
    candidate_job = None

    def fail_load(path):
        if path == job_path:
            raise subtitle_job.SubtitleJobError("injected unreadable job")
        return original_load(path)

    def interrupt_commit(path, job):
        nonlocal candidate_job
        candidate_job = job
        if committed:
            original_commit(path, job)
        if uncertainty == "unreadable":
            monkeypatch.setattr(subtitle_job, "load_job", fail_load)
        elif uncertainty == "invalid":
            path.write_bytes(b"invalid JSON")
        else:
            unexpected_job = {**original_load(path), "changed_segment_ids": [1]}
            original_commit(path, unexpected_job)
        raise KeyboardInterrupt("injected commit interruption")

    monkeypatch.setattr(subtitle_job, "atomic_write_json", interrupt_commit)
    with pytest.raises(KeyboardInterrupt, match="commit interruption"):
        transcript.operate("edit", job_path, 0, text="replacement")
    assert candidate_job is not None
    candidate_dir = Path(candidate_job["artifacts"]["normalized_transcript"]).parent
    assert set(job_path.parent.glob("transcript-*/")) == {old_dir, candidate_dir}
    for job in (old_job, candidate_job):
        subtitle_job.validate_job(job_path, job)
    assert "keeping both snapshots" in caplog.text


def test_show_edit_and_single_reset_avoid_redundant_reads_and_validations(task, monkeypatch):
    job_path = task[0]
    job = subtitle_job.load_job(job_path)
    baseline_path = Path(job["artifacts"]["before_correction"])
    normalized_path = Path(job["artifacts"]["normalized_transcript"])

    reads: list[Path] = []
    hashes: list[Path] = []
    original_read = subtitle_job.read_json_object
    original_hash = subtitle_job.sha256_file

    def record_read(path, **kwargs):
        reads.append(Path(path).resolve())
        return original_read(path, **kwargs)

    def record_hash(path):
        hashes.append(Path(path).resolve())
        return original_hash(path)

    monkeypatch.setattr(subtitle_job, "read_json_object", record_read)
    monkeypatch.setattr(transcript, "read_json_object", record_read)
    monkeypatch.setattr(subtitle_job, "sha256_file", record_hash)

    # show: reads job, baseline, normalized once; hashes baseline once.
    output = transcript.operate("show", job_path, 0)
    assert output["target_id"] == 0
    assert reads.count(job_path) == 1
    assert reads.count(baseline_path) == 1
    assert reads.count(normalized_path) == 1
    assert hashes == [baseline_path]

    # edit: reads old normalized once + candidate normalized once (no pre-validate_job extra reads).
    reads.clear()
    hashes.clear()
    edited_path = transcript.operate("edit", job_path, 0, text="单次读取校正")
    assert reads.count(job_path) == 1
    assert reads.count(normalized_path) == 1
    assert reads.count(edited_path) == 1
    assert reads.count(baseline_path) == 2  # once for initial validate_job, once for candidate
    assert hashes == [baseline_path, baseline_path]

    # single-segment reset: same single-pass behavior.
    reads.clear()
    hashes.clear()
    reset_path = transcript.operate("reset", job_path, 0)
    assert reads.count(job_path) == 1
    assert reads.count(edited_path) == 1
    assert reads.count(reset_path) == 1
    assert reads.count(baseline_path) == 2
    assert hashes == [baseline_path, baseline_path]
