from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from scripts.asr.alignment import AlignmentContractError
from scripts.asr.cohere import add_execution_arguments
from scripts.asr.errors import NoSpeechDetectedError as NoSpeechDetectedError
from scripts.batch import BatchReport, run_folder
from scripts.pipeline import SUPPORTED_PROVIDERS, run_transcribe
from scripts.pipeline import TranscribeOutcome as TranscribeOutcome
from scripts.process_logging import (
    configure_file_logging,
    create_timestamped_log_path,
    filesystem_cli,
    get_logger,
)
from scripts.runtime_paths import RuntimePaths, add_data_dir_argument

EXIT_CODE_NO_SPEECH = 3
_FILTERED_MESSAGE_PREFIXES = {
    "transformers.generation.utils": "Setting `pad_token_id` to `eos_token_id`",
}


@contextmanager
def filtered_log_messages() -> Iterator[None]:
    installed: list[tuple[logging.Logger, Callable[[logging.LogRecord], bool]]] = []
    for name, prefix in _FILTERED_MESSAGE_PREFIXES.items():
        target = logging.getLogger(name)
        predicate = lambda record, p=prefix: not record.getMessage().startswith(p)  # noqa: E731
        target.addFilter(predicate)
        installed.append((target, predicate))
    try:
        yield
    finally:
        for target, predicate in reversed(installed):
            target.removeFilter(predicate)


def _progress(
    index: int, total: int, path: Path, status: str, elapsed: float | None
) -> None:
    duration = "" if elapsed is None else f"  {_format_elapsed(elapsed)}"
    print(f"[{index}/{total}] {status}  {path}{duration}", file=sys.stderr, flush=True)


def _print_report(report: BatchReport, log_path: Path) -> int:
    print(json.dumps(report))
    counts = report["counts"]
    for item in report["items"]:
        if item["status"] == "failed" and "reason" in item:
            print(
                f"Transcription failed: {item['path']} — {item['reason']}",
                file=sys.stderr,
            )
    if report["error"]:
        print(f"Batch stopped: {counts['unprocessed']} unprocessed", file=sys.stderr)
    if report["error"] or counts["failed"] or counts["no_speech"]:
        print(f"Full log: {log_path}", file=sys.stderr)
    if report["error"] or counts["failed"]:
        return 1
    return EXIT_CODE_NO_SPEECH if counts["no_speech"] == len(report["items"]) else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe a local audio file or folder."
    )
    parser.add_argument("audio_path", type=Path)
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Include subfolders of an input directory.",
    )
    parser.add_argument("--provider", choices=SUPPORTED_PROVIDERS)
    add_execution_arguments(parser)
    add_data_dir_argument(parser)
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args(argv)
    if args.recursive and not args.audio_path.is_dir():
        parser.error("--recursive requires a directory")
    return args


def _format_elapsed(seconds: float) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours >= 1:
        return f"{int(hours)}h {int(minutes)}m {seconds:05.2f}s"
    if minutes >= 1:
        return f"{int(minutes)}m {seconds:05.2f}s"
    return f"{seconds:.2f}s"


@filesystem_cli
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = RuntimePaths.resolve(args.data_dir)
    paths.configure_uv(os.environ)
    startup_path = create_timestamped_log_path(paths.logs_dir, "transcribe")
    started = time.perf_counter()
    with configure_file_logging(startup_path):
        try:
            with filtered_log_messages():
                results_dir = (args.results_dir or paths.results_dir).resolve()
                if args.audio_path.is_dir():
                    root = args.audio_path.absolute()
                    report = run_folder(
                        root,
                        recursive=args.recursive,
                        provider=args.provider,
                        batch_size=args.batch_size,
                        cpu_threads=args.cpu_threads,
                        results_dir=results_dir,
                        log_path=startup_path,
                        progress=lambda i, total, path, status, seconds: _progress(
                            i, total, path.relative_to(root), status, seconds
                        ),
                    )
                    return _print_report(report, startup_path)
                outcome = run_transcribe(
                    args.audio_path,
                    provider=args.provider,
                    batch_size=args.batch_size,
                    cpu_threads=args.cpu_threads,
                    results_dir=results_dir,
                    log_path=startup_path,
                )
        except AlignmentContractError as exc:
            get_logger(__name__).error("%s: %s", args.audio_path, exc)
            print(
                f"Transcription failed: {args.audio_path} — {exc.user_message()}",
                file=sys.stderr,
            )
            if startup_path.is_file():
                print(f"Full log: {startup_path}", file=sys.stderr)
            return 1
        except NoSpeechDetectedError as exc:
            print(f"Transcription skipped (no speech): {exc}", file=sys.stderr)
            if startup_path.is_file():
                print(f"Full log: {startup_path}", file=sys.stderr)
            return EXIT_CODE_NO_SPEECH
        except Exception as exc:
            print(f"Transcription failed: {exc}", file=sys.stderr)
            if startup_path.is_file():
                print(f"Full log: {startup_path}", file=sys.stderr)
            return 1
    elapsed = time.perf_counter() - started
    print(f"[Stage] Transcribe completed in {_format_elapsed(elapsed)}")
    print(f"manifest: {outcome.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
