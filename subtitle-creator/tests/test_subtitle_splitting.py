from __future__ import annotations

import copy
import json
from decimal import Decimal
from pathlib import Path

import pytest

from scripts import (
    bind_transcription,
    generate_subtitle,
    open_subtitle_job,
    subtitle_job,
    transcript,
)
from scripts.subtitle_job import SubtitleJobError
from scripts.subtitle_rendering import DEFAULT_SUBTITLE_OPTIONS, rendered_subtitle_segments
from scripts.transcript_validation import compare_normalized_correction
from scripts.transcription_input import TranscriptionInput


def payload(text="甲乙丙", times=None, *, start="0", end="3", duration="4"):
    if times is None:
        times = [("甲", "0", "0.8"), ("乙", "1", "1.8"), ("丙", "2", "2.8")]
    return {
        "source": "audio_transcribe",
        "provider": "fake",
        "language": "zh",
        "duration": Decimal(duration),
        "segments": [{"id": 0, "start": Decimal(start), "end": Decimal(end), "text": text}],
        "items": [
            {"text": item_text, "start": Decimal(first), "end": Decimal(last), "probability": None}
            for item_text, first, last in times
        ],
    }


def render(value, **overrides):
    return rendered_subtitle_segments(value, options={**DEFAULT_SUBTITLE_OPTIONS, **overrides})


@pytest.mark.parametrize(
    "options,expected",
    [
        ({"target_chars": 2}, [(0, 1800, "甲乙"), (2000, 3000, "丙")]),
        (
            {"target_chars": 99, "target_seconds": Decimal("1.8")},
            [(0, 1800, "甲乙"), (2000, 3000, "丙")],
        ),
        ({"target_chars": 1}, [(0, 800, "甲"), (1000, 1800, "乙"), (2000, 3000, "丙")]),
        ({"min_gap": Decimal("0.20001"), "target_chars": 1}, [(0, 3000, "甲乙丙")]),
    ],
)
def test_soft_targets_exact_gap_continuous_splits_and_short_tail(options, expected):
    assert render(payload(), **options) == expected


def test_waits_for_first_qualified_gap_after_target_and_never_splits_item():
    value = payload(
        "abcdefghij kl mn",
        [("abcdefghij", "0", "1"), ("kl", "1.1", "2"), ("mn", "2.2", "3")],
    )
    assert render(value, target_chars=2) == [(0, 2000, "abcdefghij kl"), (2200, 3000, "mn")]
    value = payload("verylongword", [("verylongword", "0", "3")])
    assert render(value, target_chars=1) == [(0, 3000, "verylongword")]


def test_english_multichar_items_and_punctuation_belong_to_previous_block():
    value = payload(
        " Hello,   world! Again. ",
        [(" Hello", "0.1", "0.8"), ("world!", "1", "1.8"), ("Again", "2", "2.8")],
    )
    assert render(value, target_chars=6) == [
        (0, 800, "Hello,"),
        (1000, 1800, "world!"),
        (2000, 3000, "Again."),
    ]
    assert render(payload("甲，乙！丙。"), target_chars=2) == [
        (0, 800, "甲，"),
        (1000, 1800, "乙！"),
        (2000, 3000, "丙。"),
    ]


def test_counts_unicode_codepoints_and_punctuation_but_not_spaces():
    value = payload("😀！ a b", [("😀", "0", "0.8"), ("a", "1", "1.8"), ("b", "2", "2.8")])
    assert render(value, target_chars=2)[0] == (0, 800, "😀！")


def test_default_targets_are_24_characters_or_6_seconds():
    value = payload("甲" * 24 + "乙", [("甲" * 24, "0", "1"), ("乙", "1.2", "2")], end="2")
    assert render(value) == [(0, 1000, "甲" * 24), (1200, 2000, "乙")]
    value = payload("甲乙", [("甲", "0", "6"), ("乙", "6.2", "7")], end="7", duration="8")
    assert render(value) == [(0, 6000, "甲"), (6200, 7000, "乙")]


def test_correction_uses_existing_whitespace_normalization_before_comparing_positions():
    baseline = payload("甲， 乙！ 丙。")
    normalized = copy.deepcopy(baseline)
    normalized["segments"][0]["text"] = " 假，\n乙！\t丙。  "
    assert rendered_subtitle_segments(
        normalized, baseline, {**DEFAULT_SUBTITLE_OPTIONS, "target_chars": 2}
    ) == [(0, 800, "假，"), (1000, 1800, "乙！"), (2000, 3000, "丙。")]


def test_equal_length_pure_replacement_uses_fast_path():
    baseline = payload("甲乙", [("甲", "0", "0.8"), ("乙", "1", "1.8")], end="2")
    normalized = copy.deepcopy(baseline)
    normalized["segments"][0]["text"] = "丙丁"
    assert rendered_subtitle_segments(
        normalized, baseline, {**DEFAULT_SUBTITLE_OPTIONS, "target_chars": 1}
    ) == [(0, 800, "丙"), (1000, 2000, "丁")]


@pytest.mark.parametrize(
    ("baseline_text", "corrected", "expected"),
    [
        # 等长替换（快速路径）
        (
            "甲，乙！丙。",
            "  假，乙！丙。  ",
            [(0, 800, "假，"), (1000, 1800, "乙！"), (2000, 3000, "丙。")],
        ),
        # 新增标点归属前一条字幕
        ("甲乙丙", "甲，乙！丙。", [(0, 800, "甲，"), (1000, 1800, "乙！"), (2000, 3000, "丙。")]),
        # 标点变更与空格变化
        (
            "甲，乙！丙。",
            "甲！乙！丙。",
            [(0, 800, "甲！"), (1000, 1800, "乙！"), (2000, 3000, "丙。")],
        ),
        (
            "甲，乙！丙。",
            "甲， 乙！丙。",
            [(0, 800, "甲，"), (1000, 1800, "乙！"), (2000, 3000, "丙。")],
        ),
        # 增字（末尾 / 开头）
        (
            "甲，乙！丙。",
            "甲，乙！丙。丁",
            [(0, 800, "甲，"), (1000, 1800, "乙！"), (2000, 3000, "丙。丁")],
        ),
        ("甲乙丙", "丁甲乙丙", [(0, 800, "丁甲"), (1000, 1800, "乙"), (2000, 3000, "丙")]),
        # 删去中间整项：边界无唯一对应，保守不猜时间
        ("甲，乙！丙。", "甲，丙。", [(0, 3000, "甲，丙。")]),
    ],
)
def test_relaxed_correction_splitting_and_text_completeness(baseline_text, corrected, expected):
    baseline = payload(baseline_text)
    normalized = copy.deepcopy(baseline)
    normalized["segments"][0]["text"] = corrected
    before = copy.deepcopy(baseline)
    blocks = rendered_subtitle_segments(
        normalized, baseline, {**DEFAULT_SUBTITLE_OPTIONS, "target_chars": 1}
    )
    assert blocks == expected
    assert "".join(block[2] for block in blocks).replace(" ", "") == "".join(corrected.split())
    assert baseline == before
    assert compare_normalized_correction(baseline, normalized) == [0]


def test_sparse_anchor_mapping_handles_local_insertions_deletions_and_ambiguity():
    # 局部插入：切点落在插入区内保守跳过，后续确定切点正常切分。
    baseline = payload(
        "今天天气很好",
        [("今天", "0", "0.8"), ("天气", "1", "1.8"), ("很好", "2", "2.8")],
    )
    normalized = copy.deepcopy(baseline)
    normalized["segments"][0]["text"] = "今天这个天气很好"
    assert rendered_subtitle_segments(
        normalized, baseline, {**DEFAULT_SUBTITLE_OPTIONS, "target_chars": 2}
    ) == [(0, 1800, "今天这个天气"), (2000, 3000, "很好")]

    # item 内删字：所有确定切点均保留。
    baseline_del = payload(
        "今天天气真好啊",
        [("今天", "0", "0.8"), ("天气", "1", "1.8"), ("真好啊", "2", "2.8")],
    )
    normalized_del = copy.deepcopy(baseline_del)
    normalized_del["segments"][0]["text"] = "今天天气真好"
    assert rendered_subtitle_segments(
        normalized_del, baseline_del, {**DEFAULT_SUBTITLE_OPTIONS, "target_chars": 2}
    ) == [(0, 800, "今天"), (1000, 1800, "天气"), (2000, 3000, "真好")]

    # 4 项删去第 2 项：跨越被删项的边界跳过，未受影响的后续边界正常切分。
    baseline_4 = payload(
        "甲乙丙丁",
        [("甲", "0", "0.8"), ("乙", "1", "1.8"), ("丙", "2", "2.8"), ("丁", "3", "3.8")],
        end="4",
        duration="5",
    )
    normalized_4 = copy.deepcopy(baseline_4)
    normalized_4["segments"][0]["text"] = "甲丙丁"
    assert rendered_subtitle_segments(
        normalized_4, baseline_4, {**DEFAULT_SUBTITLE_OPTIONS, "target_chars": 1}
    ) == [(0, 2800, "甲丙"), (3000, 4000, "丁")]


def test_ambiguous_repeated_characters_are_skipped_without_guessing_timestamps(caplog):
    # 纯重复字歧义：甲甲甲 -> 甲甲，两个切点均有歧义，保守跳过并保留完整文本。
    baseline = payload("甲甲甲", [("甲", "0", "0.8"), ("甲", "1", "1.8"), ("甲", "2", "2.8")])
    normalized = copy.deepcopy(baseline)
    normalized["segments"][0]["text"] = "甲甲"
    blocks = rendered_subtitle_segments(
        normalized, baseline, {**DEFAULT_SUBTITLE_OPTIONS, "target_chars": 2}, warn=True
    )
    assert blocks == [(0, 3000, "甲甲")]
    assert "segment IDs [0]" in caplog.text

    # 局部重复字歧义：你甲甲甲好 -> 你甲甲好，跳过重复区内部切点，保留外侧确定锚点。
    local_base = payload(
        "你甲甲甲好",
        [
            ("你", "0", "0.8"),
            ("甲", "1", "1.8"),
            ("甲", "2", "2.8"),
            ("甲", "3", "3.8"),
            ("好", "4", "4.8"),
        ],
        end="5",
        duration="6",
    )
    local_norm = copy.deepcopy(local_base)
    local_norm["segments"][0]["text"] = "你甲甲好"
    assert rendered_subtitle_segments(
        local_norm, local_base, {**DEFAULT_SUBTITLE_OPTIONS, "target_chars": 1}
    ) == [(0, 800, "你"), (1000, 3800, "甲甲"), (4000, 5000, "好")]


@pytest.mark.parametrize("kind", ["text", "crossing", "punctuation_only", "unowned"])
def test_legal_but_unmatched_items_warn_only_when_segment_reaches_threshold(kind, caplog):
    value = payload()
    if kind == "unowned":
        value["items"] = value["items"][1:]
    elif kind == "text":
        value["items"][1]["text"] = "丁"
    elif kind == "crossing":
        value["items"][0]["start"] = Decimal(0)
        value["segments"][0]["start"] = Decimal("0.1")
    else:
        value["items"][1]["text"] = "，"

    # 短段（3 字符 < 24 且 3 秒 < 6 秒）不触发无法细分告警。
    caplog.clear()
    assert len(rendered_subtitle_segments(value, options=DEFAULT_SUBTITLE_OPTIONS, warn=True)) == 1
    assert caplog.text == ""

    # 达到字符阈值时触发告警。
    caplog.clear()
    assert (
        len(
            rendered_subtitle_segments(
                value, options={**DEFAULT_SUBTITLE_OPTIONS, "target_chars": 3}, warn=True
            )
        )
        == 1
    )
    assert "segment IDs [0]" in caplog.text


@pytest.mark.parametrize(
    ("target_chars", "target_seconds", "should_warn"),
    [
        (4, Decimal("3.1"), False),  # 未达到字数与时长阈值
        (3, Decimal(99), True),  # 恰好达到字数阈值（3 >= 3）
        (99, Decimal(3), True),  # 恰好达到时长阈值（3 >= 3）
    ],
)
def test_fallback_warning_threshold_boundaries(target_chars, target_seconds, should_warn, caplog):
    value = payload("甲乙丙", [("丁", "0", "0.8")], end="3")
    options = {
        **DEFAULT_SUBTITLE_OPTIONS,
        "target_chars": target_chars,
        "target_seconds": target_seconds,
    }
    caplog.clear()
    assert rendered_subtitle_segments(value, options=options, warn=True) == [(0, 3000, "甲乙丙")]
    assert ("segment IDs [0]" in caplog.text) is should_warn


def test_keeps_segment_boundaries_and_does_not_apply_an_unowned_item():
    value = payload()
    value["segments"] = [
        {"id": 0, "start": Decimal(0), "end": Decimal("0.8"), "text": "甲"},
        {"id": 1, "start": Decimal(1), "end": Decimal(3), "text": "乙丙"},
    ]
    assert render(value, target_chars=99) == [(0, 800, "甲"), (1000, 3000, "乙丙")]


def test_preserves_transcription_timestamps_with_half_up_rounding():
    value = payload(
        "甲乙",
        [("甲", "0.0004", "1"), ("乙", "1.05", "2")],
        start="0.0004",
        end="2.0005",
        duration="2.0505",
    )
    assert render(value, target_chars=1, min_gap=Decimal("0.05")) == [
        (0, 1000, "甲"),
        (1050, 2001, "乙"),
    ]


@pytest.mark.parametrize(
    "times,expected",
    [
        (
            [("甲", "0", "0.0001"), ("乙", "0.2", "1"), ("丙", "1.2", "2")],
            [(0, 1000, "甲乙"), (1200, 2000, "丙")],
        ),
        (
            [("甲", "0", "1"), ("乙", "1.2", "1.2001"), ("丙", "1.4", "2")],
            [(0, 1200, "甲乙"), (1400, 2000, "丙")],
        ),
        (
            [("甲", "0", "1"), ("乙", "1.2", "2"), ("丙", "2.2", "2.2001")],
            [(0, 1000, "甲"), (1200, 2200, "乙丙")],
        ),
    ],
)
def test_zero_duration_split_merges_back_with_neighbor(times, expected):
    end = times[-1][2]
    value = payload(times=times, end=end)
    assert render(value, target_chars=1, min_gap=Decimal("0.19")) == expected


def test_original_segment_with_zero_duration_after_rounding_is_still_rejected():
    value = payload("甲", [("甲", "0", "0.0001")], end="0.0001")
    with pytest.raises(SubtitleJobError, match="millisecond rounding"):
        render(value)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("start", True),
        ("start", Decimal("NaN")),
        ("start", Decimal(-1)),
        ("end", 0),
        ("end", 5),
        ("probability", Decimal("1.1")),
        ("probability", False),
        ("text", ""),
        ("unexpected", 1),
    ],
)
def test_damaged_items_are_rejected(field, bad):
    value = payload()
    value["items"][0][field] = bad
    with pytest.raises(SubtitleJobError, match="items"):
        compare_normalized_correction(value, value)


def test_overlapping_empty_or_modified_items_are_rejected():
    value = payload()
    value["items"][1]["start"] = Decimal("0.7")
    with pytest.raises(SubtitleJobError, match="overlapping"):
        compare_normalized_correction(value, value)
    value["items"] = []
    with pytest.raises(SubtitleJobError, match="non-empty"):
        compare_normalized_correction(value, value)
    baseline = payload()
    normalized = copy.deepcopy(baseline)
    normalized["items"][0]["text"] = "假"
    with pytest.raises(SubtitleJobError, match="metadata"):
        compare_normalized_correction(baseline, normalized)


@pytest.fixture
def task(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    job_path = open_subtitle_job.open_subtitle_job(str(audio))
    manifest = tmp_path / "manifest.json"
    manifest.write_text("opaque")
    value = json.loads(subtitle_job.transcript_json(payload()))
    imported = TranscriptionInput(
        audio_id=subtitle_job.sha256_file(audio),
        provider="fake",
        language="zh",
        duration=value["duration"],
        segments=value["segments"],
        items=value["items"],
    )
    monkeypatch.setattr(bind_transcription, "load_transcription", lambda _: imported)
    normalized_path = bind_transcription.bind_transcription(job_path, manifest)
    return job_path, normalized_path, audio, manifest


def test_generation_resumes_options_and_corrections_without_upstream(task, capsys):
    job_path, normalized_path, audio, manifest = task
    baseline_path = Path(subtitle_job.load_job(job_path)["artifacts"]["before_correction"])
    baseline_bytes = baseline_path.read_bytes()
    transcript.edit_segments(job_path, [{"id": 0, "text": "假乙丙"}])
    manifest.unlink()
    custom = ["--target-chars", "1", "--target-seconds", "9", "--min-gap", "0.19"]
    assert generate_subtitle.main([str(job_path), *custom]) == 0
    assert capsys.readouterr().err == ""
    first = (job_path.parent / "subtitle.srt").read_bytes()
    assert first.count(b" --> ") == 3
    assert "假" in first.decode("utf-8-sig")
    assert open_subtitle_job.main([str(audio)]) == 0
    assert json.loads(capsys.readouterr().out)["subtitle"] is not None
    audio.unlink()
    assert generate_subtitle.main([str(job_path)]) == 0
    capsys.readouterr()
    assert (job_path.parent / "subtitle.srt").read_bytes() == first
    options = subtitle_job.load_job(job_path)["subtitle_options"]
    assert options == {
        **DEFAULT_SUBTITLE_OPTIONS,
        "target_chars": 1,
        "target_seconds": Decimal(9),
        "min_gap": Decimal("0.19"),
    }
    assert generate_subtitle.main([str(job_path), "--target-chars", "2"]) == 0
    capsys.readouterr()
    assert subtitle_job.load_job(job_path)["subtitle_options"] == {**options, "target_chars": 2}
    assert baseline_path.read_bytes() == baseline_bytes
    assert subtitle_job.load_job(job_path)["changed_segment_ids"] == [0]
    assert normalized_path == Path(
        subtitle_job.load_job(job_path)["artifacts"]["normalized_transcript"]
    )
    subtitle_job.validate_job(job_path, subtitle_job.load_job(job_path))


def test_validity_checks_use_saved_options_and_current_corrections(task, capsys):
    job_path, _, audio, _ = task
    subtitle = generate_subtitle.generate_subtitle(job_path, target_chars=1)
    job = subtitle_job.load_job(job_path)
    job["subtitle_options"]["target_chars"] = 99
    subtitle_job.atomic_write_json(job_path, job)
    with pytest.raises(SubtitleJobError, match="timeline or text"):
        subtitle_job.validate_job(job_path, subtitle_job.load_job(job_path))
    assert open_subtitle_job.main([str(audio)]) == 0
    assert json.loads(capsys.readouterr().out)["subtitle"] is None
    generate_subtitle.generate_subtitle(job_path)
    assert subtitle.read_bytes().count(b" --> ") == 1
    current = Path(subtitle_job.load_job(job_path)["artifacts"]["normalized_transcript"])
    value = subtitle_job.read_json_object(current, decimal_numbers=True)
    value["segments"][0]["text"] = "不同文字"
    subtitle_job.atomic_write_json(current, value)
    assert open_subtitle_job.main([str(audio)]) == 0
    assert json.loads(capsys.readouterr().out)["subtitle"] is None


@pytest.mark.parametrize("flag", ["--target-chars", "--target-seconds", "--min-gap"])
@pytest.mark.parametrize("value", ["0", "-1", "NaN", "Infinity", "abc"])
def test_invalid_cli_options_do_not_publish(task, flag, value, capsys):
    job_path = task[0]
    before = job_path.read_bytes()
    assert generate_subtitle.main([str(job_path), flag, value]) == 1
    assert capsys.readouterr().err
    assert job_path.read_bytes() == before
    assert not (job_path.parent / "subtitle.srt").exists()


@pytest.mark.parametrize("legacy_value", [Decimal("1.1"), Decimal("1.2")])
def test_invalid_saved_options_are_rejected(task, legacy_value):
    job_path = task[0]
    generate_subtitle.generate_subtitle(job_path)
    job = subtitle_job.load_job(job_path)
    job["subtitle_options"]["tail_factor"] = legacy_value
    subtitle_job.atomic_write_json(job_path, job)
    with pytest.raises(SubtitleJobError, match="invalid fields"):
        generate_subtitle.generate_subtitle(job_path)


@pytest.mark.parametrize("damage", ["old_version", "missing_items", "unknown_field"])
def test_rejects_old_or_incomplete_transcript(damage):
    value = payload()
    if damage == "old_version":
        value["schema_version"] = 3
    elif damage == "missing_items":
        del value["items"]
    elif damage == "unknown_field":
        value["extra"] = True
    with pytest.raises(SubtitleJobError, match="invalid fields"):
        rendered_subtitle_segments(value)


def test_default_rendering_splits_at_item_timestamps():
    value = payload("甲" * 24 + "乙", [("甲" * 24, "0", "1"), ("乙", "1.2", "2")], end="2")
    assert rendered_subtitle_segments(value) == [(0, 1000, "甲" * 24), (1200, 2000, "乙")]


def test_recorded_subtitle_requires_saved_options(task):
    job_path = task[0]
    generate_subtitle.generate_subtitle(job_path)
    job = subtitle_job.load_job(job_path)
    job["subtitle_options"] = None
    subtitle_job.atomic_write_json(job_path, job)
    before = job_path.read_bytes()
    with pytest.raises(SubtitleJobError, match="requires subtitle_options"):
        generate_subtitle.generate_subtitle(job_path)
    assert job_path.read_bytes() == before


def test_precise_options_survive_reload_and_text_reset(task, capsys):
    job_path = task[0]
    precise_gap = Decimal("0.20000000000000000000000000001")
    subtitle = generate_subtitle.generate_subtitle(job_path, target_chars=1, min_gap=precise_gap)
    assert subtitle.read_bytes().count(b" --> ") == 1
    transcript.edit_segments(job_path, [{"id": 0, "text": "假乙丙"}])
    transcript.reset_segments(job_path, 0)
    assert subtitle_job.load_job(job_path)["subtitle_options"]["min_gap"] == precise_gap
    assert generate_subtitle.main([str(job_path)]) == 0
    capsys.readouterr()
    assert subtitle.read_bytes().count(b" --> ") == 1
    assert subtitle_job.load_job(job_path)["subtitle_options"]["min_gap"] == precise_gap


def test_noninteger_target_chars_is_rejected(task, capsys):
    job_path = task[0]
    before = job_path.read_bytes()
    assert generate_subtitle.main([str(job_path), "--target-chars", "1.5"]) == 1
    assert "positive integer" in capsys.readouterr().err
    assert job_path.read_bytes() == before


def test_json_generation_restores_corrected_job_without_srt(task, capsys):
    job_path, _, audio, _ = task
    transcript.edit_segments(job_path, [{"id": 0, "text": "假乙丙"}])
    assert generate_subtitle.main([str(job_path), "--format", "json", "--target-chars", "1"]) == 0
    capsys.readouterr()
    subtitle = job_path.parent / "subtitle.json"
    assert not (job_path.parent / "subtitle.srt").exists()
    assert json.loads(subtitle.read_text(encoding="utf-8")) == {
        "version": 1,
        "cues": [
            {"id": "1", "text": "假", "startMs": 0, "endMs": 800},
            {"id": "2", "text": "乙", "startMs": 1000, "endMs": 1800},
            {"id": "3", "text": "丙", "startMs": 2000, "endMs": 3000},
        ],
    }
    assert open_subtitle_job.main([str(audio)]) == 0
    assert json.loads(capsys.readouterr().out)["subtitle"] == str(subtitle)
    subtitle.write_text("damaged", encoding="utf-8")
    assert open_subtitle_job.main([str(audio)]) == 0
    assert json.loads(capsys.readouterr().out)["subtitle"] is None
    restored = generate_subtitle.generate_subtitle(job_path)
    assert restored == subtitle
    subtitle_job.validate_job(job_path, subtitle_job.load_job(job_path))
    srt = generate_subtitle.generate_subtitle(job_path, output_format="srt")
    assert srt.suffix == ".srt"
    assert "00:00:00,000 --> 00:00:00,800" in srt.read_text(encoding="utf-8-sig")
