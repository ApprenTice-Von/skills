from __future__ import annotations

import hashlib
import io
import json
import subprocess
from collections.abc import Iterator
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from scripts import generate_subtitle, open_subtitle_job, subtitle_job, subtitle_rendering

SKILL_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = SKILL_DIR / "results"


def run_create(audio_path: Path) -> subprocess.CompletedProcess[str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        returncode = open_subtitle_job.main([str(audio_path)])
    return subprocess.CompletedProcess(
        args=[str(audio_path)],
        returncode=returncode,
        stdout=stdout.getvalue(),
        stderr=stderr.getvalue(),
    )


@pytest.fixture
def audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, str]]:
    path = tmp_path / "sample.wav"
    content = b"test audio content"
    path.write_bytes(content)
    audio_id = hashlib.sha256(content).hexdigest()
    results_dir = tmp_path / "results"
    monkeypatch.setenv("SUBTITLE_CREATOR_DATA_DIR", str(results_dir.parent))
    monkeypatch.setitem(globals(), "RESULTS_DIR", results_dir)
    yield path, audio_id


def test_create_publishes_content_addressed_job(audio: tuple[Path, str]) -> None:
    audio_path, audio_id = audio

    result = run_create(audio_path)

    job_path = (RESULTS_DIR / audio_id / "subtitle_job.json").resolve()
    assert result.returncode == 0
    assert json.loads(result.stdout) == {
        "status": "transcription_unbound",
        "subtitle_job": str(job_path),
        "audio_path": str(audio_path.resolve()),
        "normalized_transcript": None,
        "subtitle": None,
    }
    assert len(result.stdout.splitlines()) == 1
    assert result.stderr == ""
    logs = list((job_path.parents[2] / ".cache" / "logs").glob("open-subtitle-job-*.log"))
    assert len(logs) == 1
    assert result.stdout.strip() in logs[0].read_text(encoding="utf-8")
    assert json.loads(job_path.read_text(encoding="utf-8")) == {
        "job_id": audio_id,
        "status": "transcription_unbound",
        "audio": {"path": str(audio_path.resolve()), "id": audio_id},
        "artifacts": None,
        "changed_segment_ids": [],
        "subtitle_options": None,
    }


def test_create_reuses_job_and_rebinds_same_content_to_new_path(
    audio: tuple[Path, str], tmp_path: Path
) -> None:
    audio_path, audio_id = audio
    assert run_create(audio_path).returncode == 0
    job_path = RESULTS_DIR / audio_id / "subtitle_job.json"
    original_mtime = job_path.stat().st_mtime_ns

    unchanged = run_create(audio_path)
    assert unchanged.returncode == 0
    assert job_path.stat().st_mtime_ns == original_mtime

    moved_path = tmp_path / "renamed.wav"
    moved_path.write_bytes(audio_path.read_bytes())
    rebound = run_create(moved_path)

    assert rebound.returncode == 0
    assert json.loads(job_path.read_text(encoding="utf-8"))["audio"]["path"] == str(
        moved_path.resolve()
    )


def seed_transcription_bound_job(
    audio: tuple[Path, str], stale_artifact: str
) -> tuple[Path, Path, Path]:
    audio_path, audio_id = audio
    job_dir = RESULTS_DIR / audio_id
    job_dir.mkdir(parents=True)
    baseline = {
        "source": "audio_transcribe",
        "provider": "faster-whisper",
        "language": "zh",
        "duration": 1,
        "items": [{"text": "原始文本", "start": 0, "end": 1, "probability": None}],
        "segments": [{"id": 0, "start": 0, "end": 1, "text": "原始文本"}],
    }
    baseline_path = (job_dir / "normalized_transcript.before_correction.json").resolve()
    normalized_path = (job_dir / "normalized_transcript.json").resolve()
    subtitle_path = (job_dir / "subtitle.srt").resolve()
    baseline_path.write_text(json.dumps(baseline, ensure_ascii=False), encoding="utf-8")
    normalized_path.write_text(json.dumps(baseline, ensure_ascii=False), encoding="utf-8")
    subtitle_path.write_bytes(subtitle_rendering.expected_srt_bytes(baseline))
    job_path = (job_dir / "subtitle_job.json").resolve()
    job = {
        "job_id": audio_id,
        "status": "transcription_bound",
        "audio": {"path": str(audio_path.resolve()), "id": audio_id},
        "artifacts": {
            "normalized_transcript": str(normalized_path),
            "before_correction": str(baseline_path),
            "before_correction_sha256": subtitle_job.sha256_file(baseline_path),
            "subtitle": str(subtitle_path),
        },
        "changed_segment_ids": [],
        "subtitle_options": {
            "target_chars": 24,
            "target_seconds": 6,
            "min_gap": 0.2,
        },
    }
    job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    if stale_artifact == "normalized_transcript":
        corrected = {**baseline, "segments": [{**baseline["segments"][0], "text": "修正文本"}]}
        normalized_path.write_text(json.dumps(corrected, ensure_ascii=False), encoding="utf-8")
    elif stale_artifact == "subtitle":
        subtitle_path.write_bytes(b"damaged")
    elif stale_artifact == "missing":
        subtitle_path.unlink()
    elif stale_artifact == "unfinalized":
        job["artifacts"]["subtitle"] = None
        job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")

    return job_path, normalized_path, subtitle_path


@pytest.mark.parametrize(
    "stale_artifact", ["normalized_transcript", "subtitle", "missing", "valid", "unfinalized"]
)
def test_create_recovers_existing_transcription_bound_job_from_audio(
    audio: tuple[Path, str], stale_artifact: str
) -> None:
    audio_path, _ = audio
    job_path, normalized_path, subtitle_path = seed_transcription_bound_job(audio, stale_artifact)
    original_job = job_path.read_bytes()
    original_normalized = normalized_path.read_bytes()
    original_subtitle = subtitle_path.read_bytes() if subtitle_path.exists() else None

    result = run_create(audio_path)

    assert result.returncode == 0
    assert json.loads(result.stdout) == {
        "status": "transcription_bound",
        "subtitle_job": str(job_path),
        "audio_path": str(audio_path.resolve()),
        "normalized_transcript": str(normalized_path),
        "subtitle": str(subtitle_path) if stale_artifact == "valid" else None,
    }
    assert len(result.stdout.splitlines()) == 1
    assert job_path.read_bytes() == original_job
    assert normalized_path.read_bytes() == original_normalized
    assert (subtitle_path.read_bytes() if subtitle_path.exists() else None) == original_subtitle
    assert json.loads(job_path.read_text(encoding="utf-8"))["status"] == "transcription_bound"
    assert generate_subtitle.generate_subtitle(job_path) == subtitle_path
    normalized = subtitle_job.read_json_object(normalized_path, decimal_numbers=True)
    assert subtitle_path.read_bytes() == subtitle_rendering.expected_srt_bytes(
        normalized, options=subtitle_job.load_job(job_path)["subtitle_options"]
    )


def test_open_reuses_validated_sources_and_renders_subtitle_once(audio, monkeypatch):
    audio_path, _ = audio
    job_path, normalized_path, subtitle_path = seed_transcription_bound_job(audio, "valid")
    baseline_path = Path(subtitle_job.load_job(job_path)["artifacts"]["before_correction"])
    reads = []
    renders = []
    original_read = subtitle_job.read_json_object
    original_render = subtitle_rendering.rendered_subtitle_segments

    def record_read(path, **kwargs):
        reads.append(path)
        return original_read(path, **kwargs)

    def record_render(*args, **kwargs):
        renders.append(True)
        return original_render(*args, **kwargs)

    monkeypatch.setattr(subtitle_job, "read_json_object", record_read)
    monkeypatch.setattr(subtitle_rendering, "rendered_subtitle_segments", record_render)

    result = run_create(audio_path)

    assert result.returncode == 0
    assert json.loads(result.stdout)["subtitle"] == str(subtitle_path)
    assert reads.count(job_path) == 1
    assert reads.count(baseline_path) == 1
    assert reads.count(normalized_path) == 1
    assert len(renders) == 1


@pytest.mark.parametrize("damage", ["timeline", "baseline"])
def test_create_summary_rejects_invalid_transcription_bound_sources(audio, damage):
    audio_path, _ = audio
    job_path, _, _ = seed_transcription_bound_job(audio, "valid")
    job = subtitle_job.read_json_object(job_path)
    if damage == "timeline":
        path = Path(job["artifacts"]["normalized_transcript"])
        normalized = subtitle_job.read_json_object(path)
        normalized["segments"][0]["end"] = 2
        path.write_text(json.dumps(normalized), encoding="utf-8")
    else:
        Path(job["artifacts"]["before_correction"]).write_bytes(b"damaged")
    original_job = job_path.read_bytes()

    result = run_create(audio_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr
    assert job_path.read_bytes() == original_job


def test_create_rejects_invalid_existing_job_without_overwriting(
    audio: tuple[Path, str],
) -> None:
    audio_path, audio_id = audio
    job_path = RESULTS_DIR / audio_id / "subtitle_job.json"
    job_path.parent.mkdir(parents=True)
    invalid_content = '{"schema_version": 99}\n'
    job_path.write_text(invalid_content, encoding="utf-8")

    result = run_create(audio_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr
    assert job_path.read_text(encoding="utf-8") == invalid_content


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_create_rejects_non_file_audio(tmp_path: Path, kind: str) -> None:
    audio_path = tmp_path / "not-a-file"
    if kind == "directory":
        audio_path.mkdir()

    result = run_create(audio_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.startswith("Error: ")
    assert "Full log:" in result.stderr
    logs = list((tmp_path / ".cache" / "logs").glob("open-subtitle-job-*.log"))
    assert len(logs) == 1
    assert "Traceback (most recent call last)" in logs[0].read_text(encoding="utf-8")


def test_create_keeps_job_unpublished_when_atomic_replace_fails(
    audio: tuple[Path, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    audio_path, audio_id = audio

    def fail_replace(_source: Path, _target: Path) -> None:
        raise OSError("fail")

    monkeypatch.setattr(subtitle_job.os, "replace", fail_replace)

    assert open_subtitle_job.main([str(audio_path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err
    job_dir = RESULTS_DIR / audio_id
    assert not (job_dir / "subtitle_job.json").exists()
    assert list(job_dir.glob("*.tmp")) == []


@pytest.mark.parametrize("version", [2, 3, 4])
@pytest.mark.parametrize("bound", [False, True])
def test_open_rejects_old_job_without_modifying_artifacts(audio, version, bound):
    audio_path, _ = audio
    if bound:
        job_path, _, _ = seed_transcription_bound_job(audio, "valid")
    else:
        job_path = open_subtitle_job.open_subtitle_job(str(audio_path))
    job = subtitle_job.read_json_object(job_path)
    job["schema_version"] = version
    subtitle_job.atomic_write_json(job_path, job)
    before = {path: path.read_bytes() for path in job_path.parent.iterdir() if path.is_file()}

    result = run_create(audio_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert {path: path.read_bytes() for path in before} == before
