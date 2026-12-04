import argparse
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from scripts import fetch_audio, subtitle_transcript
from scripts.config import SUMMARY_LANGUAGES
from scripts.continue_summary import _continue_summary_unlocked
from scripts.prepare_audio import _prepare_job_audio_unlocked
from scripts.process_logging import (
    LoggingSession,
    create_timestamped_log_path,
    filesystem_cli,
    get_logger,
    result,
    status,
)
from scripts.runtime_options import FetchOptions, PipelineOptions
from scripts.runtime_paths import add_data_dir_argument
from scripts.summary_job import (
    JOB_FILENAME,
    job_lock,
    load_job,
    publish_job,
    relative_path,
    resolve_local_path,
)
from scripts.summary_prompt import write_summary_prompt
from scripts.utils import (
    normalize_bilibili_video_url,
    path_to_posix,
    read_json,
)

logger = get_logger(__name__)


def format_duration(seconds: float) -> str:
    rounded_seconds = round(seconds, 2)
    if rounded_seconds < 60:
        return f"{rounded_seconds:.2f}s"

    minutes, remaining_seconds = divmod(rounded_seconds, 60)
    if rounded_seconds < 3600:
        return f"{int(minutes)}m {remaining_seconds:05.2f}s"

    hours, remaining_minutes = divmod(int(minutes), 60)
    return f"{hours}h {remaining_minutes}m {remaining_seconds:05.2f}s"


def make_fetch_args(options: PipelineOptions) -> FetchOptions:
    return FetchOptions(
        url=options.url,
        output_dir=options.paths.results_dir,
        paths=options.paths,
        cookies=options.cookies,
        playlist=False,
        skip_audio=True,
        skip_subtitles=options.skip_subtitles,
        language=options.language,
        write_auto_subs=True,
        subtitle_langs=[],
        subtitle_format="srt/best",
        audio_selector=fetch_audio.DEFAULT_AUDIO_SELECTOR,
        audio_format=fetch_audio.DEFAULT_AUDIO_CODEC,
        audio_quality="0",
        retries=10,
        socket_timeout=30,
        quiet=False,
    )


def select_usable_subtitle(
    subtitle_files: list[Path],
    preferred_languages: list[str],
    *,
    parsed_subtitles: dict[Path, list[dict[str, Any]]] | None = None,
) -> tuple[Path, list[dict[str, Any]]] | None:
    sorted_subtitle_files = fetch_audio.sort_subtitle_files(
        subtitle_files,
        preferred_languages,
    )
    resolved_cache = (
        {Path(path).resolve(): segments for path, segments in parsed_subtitles.items()}
        if parsed_subtitles
        else {}
    )
    for candidate_path in sorted_subtitle_files:
        if parsed_subtitles and candidate_path in parsed_subtitles:
            return candidate_path, parsed_subtitles[candidate_path]
        resolved_candidate = candidate_path.resolve()
        if resolved_candidate in resolved_cache:
            return candidate_path, resolved_cache[resolved_candidate]
        segments, error = subtitle_transcript.probe_srt(
            candidate_path,
            report_zero_duration=False,
        )
        if segments is not None:
            return candidate_path, segments
        logger.warning(
            "Subtitle is unusable: %s (%s)",
            path_to_posix(candidate_path),
            error,
        )
    return None


def _job_base(
    fetch_result: dict[str, Any],
    result_dir: Path,
    options: PipelineOptions,
) -> dict[str, Any]:
    manifest = read_json(fetch_result["manifest_path"])
    metadata = read_json(fetch_result["metadata_path"])
    audio_files = [
        Path(path).resolve() for path in fetch_result.get("audio_files") or []
    ]
    return {
        "status": "preparing",
        "video": {
            "bvid": str(fetch_result["video_id"]),
            "title": str(manifest.get("title") or fetch_result["video_id"]),
            "url": str(manifest.get("url") or options.url),
            "uploader": metadata.get("uploader"),
            "summary_language": options.summary_language,
        },
        "resources": {
            "fetch_manifest": relative_path(
                Path(fetch_result["manifest_path"]), result_dir
            ),
            "subtitle": None,
            "audio": (
                relative_path(audio_files[0], result_dir) if audio_files else None
            ),
            "subtitle_skipped": bool(options.skip_subtitles),
        },
        "transcript": None,
        "prompt": None,
        "error": None,
    }


def _video_id_from_normalized_url(normalized_url: str) -> str:
    match = re.search(r"/video/(BV[0-9A-Za-z]+)", normalized_url)
    if match is None:
        raise ValueError(
            "A canonical Bilibili BV video URL is required to create the summary job."
        )

    video_id = match.group(1)
    page_values = parse_qs(urlsplit(normalized_url).query).get("p", [])
    if page_values:
        page = page_values[-1]
        if not re.fullmatch(r"[1-9][0-9]*", page):
            raise ValueError("Bilibili page must be a positive integer.")
        return f"{video_id}_p{page}"
    return video_id


def _preparing_job(
    options: argparse.Namespace | PipelineOptions,
) -> tuple[Path, dict[str, Any]]:
    options = PipelineOptions.from_args(options)
    normalized_url = normalize_bilibili_video_url(options.url)
    video_id = _video_id_from_normalized_url(normalized_url)
    results_root = options.paths.results_dir
    result_dir = (results_root / video_id).resolve()
    try:
        result_dir.relative_to(results_root)
    except ValueError as exc:
        raise ValueError("Video result path escapes the results directory.") from exc
    return result_dir / JOB_FILENAME, {
        "status": "preparing",
        "video": {
            "bvid": video_id,
            "title": video_id,
            "url": normalized_url,
            "uploader": None,
            "summary_language": options.summary_language,
        },
        "resources": {
            "fetch_manifest": "resource/fetch_manifest.json",
            "subtitle": None,
            "audio": None,
            "subtitle_skipped": bool(options.skip_subtitles),
        },
        "transcript": None,
        "prompt": None,
        "error": None,
    }


def _failed_job(payload: dict[str, Any], stage: str, exc: Exception) -> dict[str, Any]:
    safe_messages = {"No usable audio file is available for external transcription."}
    message = (
        str(exc)
        if str(exc) in safe_messages
        else "Bilibili resource preparation failed."
        if stage == "fetch"
        else "Summary preparation failed."
    )
    return {
        **payload,
        "status": "failed",
        "transcript": None,
        "prompt": None,
        "error": {
            "stage": stage,
            "type": type(exc).__name__,
            "message": message,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a resumable Bilibili summary job from subtitles and audio."
    )
    parser.add_argument("url", help="Bilibili video URL.")
    parser.add_argument(
        "--cookies", type=Path, help="Path to a Netscape-format cookies.txt file."
    )
    parser.add_argument(
        "--language",
        choices=("zh", "en"),
        required=True,
        help="Language used only to select Bilibili subtitles.",
    )
    parser.add_argument(
        "--summary-language",
        choices=SUMMARY_LANGUAGES,
        help="Language for the final summary. Defaults to Chinese for a new job.",
    )
    parser.add_argument(
        "--skip-subtitles",
        action="store_true",
        help="Skip subtitle reuse/download and prepare a transcription job.",
    )
    add_data_dir_argument(parser)
    return parser.parse_args()


def _run_pipeline_unlocked(
    options: PipelineOptions,
) -> dict[str, Any]:
    pipeline_started_at = time.perf_counter()
    fetch_args = make_fetch_args(options)
    job_path, job = _preparing_job(options)
    preparing_job_path = job_path
    if job_path.exists():
        existing_job = load_job(job_path)
        if existing_job["status"] in {
            "needs_transcription",
            "prompt_ready",
            "complete",
        }:
            transcript = existing_job["transcript"]
            if transcript is not None and transcript["source"] == "bilibili_subtitle":
                if options.skip_subtitles:
                    raise ValueError(
                        "Existing job uses Bilibili subtitles. To replace them, run "
                        "scripts.prepare_audio if needed, then transcribe "
                        "resources.audio and pass --transcription-manifest to continue_summary."
                    )
                payload = read_json(
                    resolve_local_path(job_path, transcript["path"], "transcript.path")
                )
                language = (
                    payload.get("language") if isinstance(payload, dict) else None
                )
                if language not in fetch_audio.resolve_subtitle_langs(fetch_args):
                    raise ValueError(
                        "Existing subtitle language does not match --language. "
                        "Use continue_summary to restore this input or change summary language; "
                        "replace input explicitly with --transcription-manifest."
                    )
            elif transcript is not None:
                status(
                    logger,
                    "Existing transcription retained; subtitle selection does not apply.",
                )
            existing_job = _continue_summary_unlocked(
                job_path, summary_language=options.summary_language
            )
            result(logger, "Summary Job: %s", path_to_posix(job_path))
            return {
                "fetch": None,
                "job": existing_job,
                "job_path": job_path,
                "log_path": None,
            }
    publish_job(job_path, job)

    fetch_started_at = time.perf_counter()
    try:
        fetch_result = fetch_audio.run_fetch(fetch_args)
    except Exception as exc:
        publish_job(job_path, _failed_job(job, "fetch", exc))
        raise
    status(
        logger,
        "[Stage] Fetch completed in %s",
        format_duration(time.perf_counter() - fetch_started_at),
    )

    result_dir = Path(fetch_result["paths"]["result"]).resolve()
    fetched_job_path = result_dir / JOB_FILENAME
    if fetched_job_path != job_path and fetched_job_path.exists():
        existing_job = load_job(fetched_job_path)
        if existing_job["status"] in {"prompt_ready", "complete"}:
            raise RuntimeError(
                f"Refusing to overwrite existing {existing_job['status']} job: {fetched_job_path}"
            )
    job_path = fetched_job_path
    job = _job_base(fetch_result, result_dir, options)
    publish_job(job_path, job)
    if preparing_job_path != job_path and preparing_job_path.is_file():
        os.unlink(preparing_job_path)
    stage = "prepare_transcript"
    try:
        selected_subtitle = None
        if not options.skip_subtitles:
            subtitle_files = [
                Path(path)
                for path in (fetch_result.get("subtitle_files") or [])
                if fetch_audio.is_usable_subtitle(Path(path))
            ]
            selected_subtitle = select_usable_subtitle(
                subtitle_files,
                fetch_audio.resolve_subtitle_langs(fetch_args),
                parsed_subtitles=fetch_result.get("parsed_subtitles"),
            )

        if selected_subtitle is None:
            stage = "prepare_audio"
            job = _prepare_job_audio_unlocked(
                job_path, job, paths=options.paths, cookies=options.cookies
            )
            fetch_result["audio_files"] = [
                resolve_local_path(
                    job_path, job["resources"]["audio"], "resources.audio"
                )
            ]
            job = {**job, "status": "needs_transcription"}
        else:
            subtitle_path, subtitle_segments = selected_subtitle
            transcript_result = subtitle_transcript.subtitle_to_transcript(
                subtitle_path=subtitle_path,
                manifest=read_json(fetch_result["manifest_path"]),
                metadata=read_json(fetch_result["metadata_path"]),
                output_dir=result_dir,
                report_zero_duration=False,
                segments=subtitle_segments,
            )
            stage = "build_prompt"
            status(logger, "[Stage] Build summary prompt")
            prompt_result = write_summary_prompt(
                result_dir=result_dir,
                video_id=fetch_result["video_id"],
                transcript_markdown_path=transcript_result["markdown_path"],
                summary_language=options.summary_language,
            )
            job = {
                **job,
                "status": "prompt_ready",
                "resources": {
                    **job["resources"],
                    "subtitle": relative_path(subtitle_path, result_dir),
                },
                "transcript": {
                    "source": "bilibili_subtitle",
                    "path": relative_path(transcript_result["json_path"], result_dir),
                },
                "prompt": {
                    "path": relative_path(prompt_result["prompt_path"], result_dir),
                    "summary_path": relative_path(
                        prompt_result["summary_path"], result_dir
                    ),
                },
            }
        publish_job(job_path, job)
    except Exception as exc:
        publish_job(job_path, _failed_job(job, stage, exc))
        raise

    status(
        logger,
        "Pipeline prepared in %s",
        format_duration(time.perf_counter() - pipeline_started_at),
    )
    result(logger, "Summary Job: %s", path_to_posix(job_path))
    if job["status"] == "needs_transcription":
        result(
            logger,
            "Transcription required for audio: %s",
            job["resources"]["audio"],
        )
    else:
        result(
            logger,
            "Summary Prompt: %s",
            path_to_posix(result_dir / job["prompt"]["path"]),
        )

    session = LoggingSession.current()
    return {
        "fetch": fetch_result,
        "job": job,
        "job_path": job_path,
        "log_path": session.log_path if session is not None else None,
    }


def run_pipeline(args: argparse.Namespace | PipelineOptions) -> dict[str, Any]:
    options = PipelineOptions.from_args(args)
    preparing_job_path, _ = _preparing_job(options)
    with job_lock(preparing_job_path):
        try:
            return _run_pipeline_unlocked(options)
        except Exception as exc:
            if preparing_job_path.is_file():
                try:
                    preparing = load_job(preparing_job_path)
                except (OSError, ValueError):
                    preparing = None
                if preparing is not None and preparing["status"] == "preparing":
                    publish_job(
                        preparing_job_path,
                        _failed_job(preparing, "prepare", exc),
                    )
            raise


@filesystem_cli
def main() -> int:
    options = PipelineOptions.from_args(parse_args())
    paths = options.paths
    log_path = create_timestamped_log_path(
        paths.logs_dir,
        "pipeline",
    )
    with LoggingSession(log_path) as session:
        try:
            run_pipeline(options)
        except Exception as exc:
            session.report_failure(exc)
            return 2 if isinstance(exc, fetch_audio.CookieRequiredError) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
