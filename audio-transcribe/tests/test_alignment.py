from __future__ import annotations

import unicodedata

import pytest

from scripts.asr.alignment import (
    AlignedTranscript,
    AlignmentContractError,
    AlignmentItem,
    CleanupReport,
    accept_provider_transcript,
    source_character_owners,
    validate_alignment,
)
from scripts.asr.segmentation import build_sentence_segments


def aligned(
    text: str,
    ends: list[float],
    *,
    item_texts: list[str] | None = None,
    starts: list[float] | None = None,
) -> list[AlignmentItem]:
    item_texts = item_texts or [
        char
        for char in text
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    ]
    starts = starts or [0.0, *ends[:-1]]
    return [
        AlignmentItem(item_text, start, end)
        for item_text, start, end in zip(item_texts, starts, ends, strict=True)
    ]


def segmented(text: str, items: list[AlignmentItem]) -> list[dict[str, object]]:
    return build_sentence_segments(AlignedTranscript(text, tuple(items)))


@pytest.mark.parametrize(
    ("text", "item_texts"),
    [
        ("Hello world", ["Hello", "world"]),
        ("Hello,world", ["Helloworld"]),
        ("don't", ["don't"]),
        ("你好 A股", ["你好", "A股"]),
        ("state-of-the-art", ["stateoftheart"]),
        ("3.14", ["314"]),
        ("\tHello \n world\r\n", ["Hello", "world"]),
        ("，。!? --", []),
    ],
)
def test_alignment_items_validate_strictly_without_reproducing_tokenizer(
    text: str,
    item_texts: list[str],
) -> None:
    items = [
        AlignmentItem(item_text, index / 10, (index + 1) / 10)
        for index, item_text in enumerate(item_texts)
    ]

    assert (
        validate_alignment(
            AlignedTranscript(text, tuple(items)),
            duration=len(items) / 10,
            chunk_index=0,
            language="en",
        )
        is None
    )


@pytest.mark.parametrize(
    "items",
    [
        [AlignmentItem("hello", 0.0, 1.0)],
        [AlignmentItem("Hello", 0.0, 1.0)],
        [AlignmentItem("Hello", 0.0, 1.0), AlignmentItem("there", 1.0, 2.0)],
        [AlignmentItem("world", 0.0, 1.0), AlignmentItem("Hello", 1.0, 2.0)],
        [
            AlignmentItem("Hello", 0.0, 1.0),
            AlignmentItem("world", 1.0, 2.0),
            AlignmentItem("again", 2.0, 3.0),
        ],
        [AlignmentItem("", 0.0, 1.0)],
        [AlignmentItem("Hello", 0.0, 1.0), AlignmentItem("world", 0.5, 2.0)],
        [AlignmentItem("Hello", float("nan"), 1.0), AlignmentItem("world", 1.0, 2.0)],
        [AlignmentItem("Hello", 0.0, 1.0), AlignmentItem("world", 1.0, 3.1)],
        [AlignmentItem("Hello", 0.0, 1.0, 1.01), AlignmentItem("world", 1.0, 2.0)],
    ],
)
def test_validate_alignment_rejects_text_coverage_order_and_time(
    items: list[AlignmentItem],
) -> None:
    with pytest.raises(AlignmentContractError) as exc_info:
        validate_alignment(
            AlignedTranscript("Hello world", tuple(items)),
            duration=3.0,
            chunk_index=7,
            language="en",
        )

    message = str(exc_info.value)
    assert "chunk=7" in message
    assert "language=en" in message
    assert "item_index=" in message
    assert "expected=" in message
    assert "actual=" in message


def test_all_configured_punctuation_creates_sentence_boundaries() -> None:
    text = "甲，乙,丙；丁;戊。己.庚！辛!壬？癸?"
    segments = segmented(
        text,
        aligned(text, [float(index) for index in range(1, 11)]),
    )

    assert [segment["text"] for segment in segments] == [
        "甲，",
        "乙,",
        "丙；",
        "丁;",
        "戊。",
        "己.",
        "庚！",
        "辛!",
        "壬？",
        "癸?",
    ]
    assert [(segment["start"], segment["end"]) for segment in segments] == [
        (float(index), float(index + 1)) for index in range(10)
    ]


def test_short_sentences_are_not_merged() -> None:
    text = "你。好。"
    segments = segmented(text, aligned(text, [1.0, 2.0]))

    assert segments == [
        {"id": 0, "start": 0.0, "end": 1.0, "text": "你。"},
        {"id": 1, "start": 1.0, "end": 2.0, "text": "好。"},
    ]


def test_punctuation_inside_one_alignment_item_is_not_a_cut_point() -> None:
    text = "Hello.world"
    segments = segmented(
        text,
        [AlignmentItem("Helloworld", 0.0, 12.0)],
    )

    assert segments == [{"id": 0, "start": 0.0, "end": 12.0, "text": text}]


def test_punctuation_at_end_of_alignment_item_is_a_cut_point() -> None:
    text = "Hello, world."
    segments = segmented(
        text,
        [
            AlignmentItem("Hello,", 0.0, 1.0),
            AlignmentItem(" world.", 1.0, 2.0),
        ],
    )

    assert segments == [
        {"id": 0, "start": 0.0, "end": 1.0, "text": "Hello,"},
        {"id": 1, "start": 1.0, "end": 2.0, "text": "world."},
    ]


def test_punctuation_only_cuts_after_the_alignment_item_is_fully_consumed() -> None:
    text = "Meet at a.m. Then leave."
    segments = segmented(
        text,
        aligned(
            text,
            [1.0, 2.0, 3.0, 4.0, 5.0],
            item_texts=["Meet", "at", "am", "Then", "leave"],
        ),
    )

    assert segments == [
        {"id": 0, "start": 0.0, "end": 3.0, "text": "Meet at a.m."},
        {"id": 1, "start": 3.0, "end": 5.0, "text": "Then leave."},
    ]


def test_unpunctuated_text_is_one_segment_regardless_of_length() -> None:
    words = [f"word{index}" for index in range(80)]
    text = " ".join(words)
    segments = segmented(
        text,
        aligned(
            text,
            [float(index) for index in range(1, 81)],
            item_texts=words,
        ),
    )

    assert segments == [{"id": 0, "start": 0.0, "end": 80.0, "text": text}]


def test_trailing_text_without_punctuation_stays_in_one_segment() -> None:
    text = "第一句。没有标点的尾段"
    segments = segmented(
        text,
        aligned(text, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
    )

    assert segments == [
        {"id": 0, "start": 0.0, "end": 3.0, "text": "第一句。"},
        {"id": 1, "start": 3.0, "end": 10.0, "text": "没有标点的尾段"},
    ]


def test_consecutive_punctuation_does_not_create_empty_segments() -> None:
    text = "Really?! “Yes.”"
    segments = segmented(
        text,
        aligned(
            text,
            [1.0, 2.0],
            item_texts=["Really", "Yes"],
        ),
    )

    assert segments == [
        {"id": 0, "start": 0.0, "end": 1.0, "text": "Really?!"},
        {"id": 1, "start": 1.0, "end": 2.0, "text": "“Yes.”"},
    ]


def test_punctuation_only_text_has_no_segments() -> None:
    assert segmented("，。!? --", []) == []


def test_source_character_owners_locate_repeated_text_in_order() -> None:
    alignment = AlignedTranscript(
        "echo, echo echo",
        (
            AlignmentItem("echo", 0.0, 0.5),
            AlignmentItem("echo", 0.5, 1.0),
            AlignmentItem("echo", 1.0, 1.5),
        ),
    )

    assert source_character_owners(alignment) == (
        0,
        0,
        0,
        0,
        None,
        None,
        1,
        1,
        1,
        1,
        None,
        2,
        2,
        2,
        2,
    )


def test_acceptance_merges_repeated_english_text_with_spaces() -> None:
    candidate = AlignedTranscript(
        "echo, echo echo",
        (
            AlignmentItem("echo", 0.0, 0.4996, 0.9),
            AlignmentItem("echo", 0.5004, 0.5004, 0.8),
            AlignmentItem("echo", 0.5004, 1.0, 0.7),
        ),
    )

    accepted, report = accept_provider_transcript(
        candidate,
        duration=1.0,
        chunk_index=3,
        language="en",
    )

    assert accepted == AlignedTranscript(
        "echo, echo echo",
        (
            AlignmentItem("echo", 0.0, 0.4996, 0.9),
            AlignmentItem("echo echo", 0.5004, 1.0, 0.7),
        ),
    )
    assert report.merged_zero_duration_items == 1
    assert report.first_start == 0.5004
    assert report.last_end == 0.5004
    assert [segment["text"] for segment in build_sentence_segments(accepted)] == [
        "echo,",
        "echo echo",
    ]


def test_acceptance_normalizes_punctuation_only_remainder_to_empty_chunk() -> None:
    accepted, report = accept_provider_transcript(
        AlignedTranscript(" word!? ", (AlignmentItem("word", 0.1004, 0.1004),)),
        duration=1.0,
        chunk_index=0,
        language="en",
    )

    assert accepted == AlignedTranscript("", ())
    assert report.dropped_zero_duration_items == 1


def test_acceptance_preserves_positive_submillisecond_item() -> None:
    candidate = AlignedTranscript("词", (AlignmentItem("词", 0.1001, 0.1004),))
    accepted, report = accept_provider_transcript(
        candidate, duration=1.0, chunk_index=0, language="zh"
    )
    assert accepted == candidate
    assert report == CleanupReport()


def test_acceptance_aggregates_many_zero_duration_items_without_text_in_report() -> (
    None
):
    zero_times = [155.740 + index * (0.160 / 31) for index in range(32)]
    accepted, report = accept_provider_transcript(
        AlignedTranscript(
            "嗯" * 32 + "保留",
            (
                *(
                    AlignmentItem("嗯", timestamp, timestamp, 0.5)
                    for timestamp in zero_times
                ),
                AlignmentItem("保留", 155.900, 156.0, 0.9),
            ),
        ),
        duration=200.0,
        chunk_index=3,
        language="zh",
    )

    assert accepted.text == "保留"
    assert report == CleanupReport(
        dropped_zero_duration_items=32,
        first_start=155.740,
        last_end=155.900,
    )
    assert "嗯" not in repr(report)


@pytest.mark.parametrize(
    "item",
    [
        AlignmentItem("word", False, 0.1),
        AlignmentItem("word", 0.2, 0.1),
        AlignmentItem("word", 0.0, float("inf")),
        AlignmentItem("word", float("inf"), float("inf")),
        AlignmentItem("word", float("nan"), 0.5),
        AlignmentItem("word", 0.0, 0.5, True),
        AlignmentItem("word", 0.0, 0.5, 1.01),
        AlignmentItem("word", 0.0, 0.5, -0.01),
        AlignmentItem("word", 0.0, 0.5, float("nan")),
        AlignmentItem("word", 0.5, 0.5, float("nan")),
    ],
)
def test_acceptance_rejects_nonrecoverable_timestamp_damage(
    item: AlignmentItem,
) -> None:
    with pytest.raises(AlignmentContractError):
        accept_provider_transcript(
            AlignedTranscript("word", (item,)),
            duration=1.0,
            chunk_index=0,
            language="en",
        )


@pytest.mark.parametrize("length", [1, 2, 3, 4])
def test_fast_chinese_syllables_keep_text_and_minimum_probability(length: int) -> None:
    text = "我" + "的" * length + "书"
    candidate = AlignedTranscript(
        text,
        (
            AlignmentItem("我", 0.0, 0.08, 0.9),
            *(AlignmentItem("的", 0.08, 0.08, 0.5) for _ in range(length)),
            AlignmentItem("书", 0.08, 0.16),
        ),
    )
    accepted, report = accept_provider_transcript(
        candidate, duration=1.0, chunk_index=0, language="zh"
    )
    assert accepted == AlignedTranscript(
        text,
        (AlignmentItem(text[:-1], 0.0, 0.08, 0.5), candidate.items[-1]),
    )
    assert report == CleanupReport(
        merged_zero_duration_items=length, first_start=0.08, last_end=0.08
    )


@pytest.mark.parametrize(
    ("text", "time", "expected"),
    [("你好吗。再", 0.3, ["你好吗", "再"]), ("你好，吗再", 0.09, ["你好", "吗再"])],
)
def test_zero_duration_merge_prefers_same_clause(
    text: str, time: float, expected: list[str]
) -> None:
    candidate = AlignedTranscript(
        text,
        (
            AlignmentItem("你好", 0.0, 0.08),
            AlignmentItem("吗", time, time),
            AlignmentItem("再", 0.4, 0.5),
        ),
    )
    accepted, _ = accept_provider_transcript(
        candidate, duration=1.0, chunk_index=0, language="zh"
    )
    assert [item.text for item in accepted.items] == expected
    assert all(item.probability is None for item in accepted.items)
    assert len(build_sentence_segments(accepted)) == 2


def test_reconciliation_clamps_and_removes_only_out_of_bounds_owned_text() -> None:
    candidate = AlignedTranscript(
        "前我了噪的书尾",
        (
            AlignmentItem("前", -0.3, 0.0),
            AlignmentItem("我", -0.1, 0.3),
            AlignmentItem("了", 0.2, 0.2),
            AlignmentItem("噪", 101.36, 101.36),
            AlignmentItem("的", 0.25, 0.29),
            AlignmentItem("书", 0.8, 1.07),
            AlignmentItem("尾", 1.0, 1.0),
        ),
    )
    accepted, report = accept_provider_transcript(
        candidate, duration=1, chunk_index=0, language="zh"
    )
    assert accepted == AlignedTranscript(
        "我了的书", (AlignmentItem("我了的", 0.0, 0.3), AlignmentItem("书", 0.8, 1))
    )
    assert report == CleanupReport(
        merged_zero_duration_items=2,
        clamped_items=4,
        dropped_out_of_bounds_items=3,
        first_start=-0.3,
        last_end=101.36,
    )


def test_structural_checks_precede_out_of_bounds_cleanup() -> None:
    items = (
        AlignmentItem("说", 0.0, 1.0),
        AlignmentItem("可", 87.88, 90.95),
    )
    settings = dict(duration=86.24, chunk_index=7, language="zh")
    accepted, _ = accept_provider_transcript(
        AlignedTranscript("说可", items), **settings
    )
    assert accepted.text == "说"
    with pytest.raises(AlignmentContractError, match="source text has unmatched"):
        accept_provider_transcript(AlignedTranscript("说可漏", items), **settings)
    with pytest.raises(AlignmentContractError, match="invalid provider timestamp"):
        accept_provider_transcript(
            AlignedTranscript(
                "说可漏", (*items, AlignmentItem("漏", 0.0, float("nan")))
            ),
            **settings,
        )


@pytest.mark.parametrize("duration", [float("inf"), float("nan"), -1, True])
def test_reconciliation_rejects_invalid_duration(duration: float) -> None:
    with pytest.raises(AlignmentContractError, match="duration"):
        accept_provider_transcript(
            AlignedTranscript("", ()), duration=duration, chunk_index=0, language="en"
        )


def test_chunk_start_zero_duration_item_merges_forward_instead_of_dropping() -> None:
    candidate = AlignedTranscript(
        "嗯你好",
        (
            AlignmentItem("嗯", 0.0, 0.0),
            AlignmentItem("你", 0.0, 0.16),
            AlignmentItem("好", 0.16, 0.32),
        ),
    )

    accepted, report = accept_provider_transcript(
        candidate, duration=1.0, chunk_index=0, language="zh"
    )

    assert accepted == AlignedTranscript(
        "嗯你好",
        (
            AlignmentItem("嗯你", 0.0, 0.16),
            AlignmentItem("好", 0.16, 0.32),
        ),
    )
    assert report == CleanupReport(
        merged_zero_duration_items=1,
        first_start=0.0,
        last_end=0.0,
    )


def test_unchanged_normalization_keeps_ownership_without_diff(monkeypatch):
    from scripts.asr import alignment

    def unexpected_diff(*args, **kwargs):
        pytest.fail("Unchanged text should not require a diff")

    monkeypatch.setattr(alignment, "SequenceMatcher", unexpected_diff)
    value = AlignedTranscript("甲，乙", tuple(aligned("甲，乙", [1, 2])))
    assert alignment.project_normalized_text(value, value.text) == value
    with pytest.raises(AlignmentContractError):
        alignment.project_normalized_text(AlignedTranscript("丙", value.items), "丙")
