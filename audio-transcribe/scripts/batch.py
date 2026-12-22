from __future__ import annotations

import errno
from pathlib import Path
from time import perf_counter
from typing import Callable, NotRequired, TypedDict

from scripts import pipeline
from scripts.asr.alignment import AlignmentContractError
from scripts.asr.errors import NoSpeechDetectedError
from scripts.process_logging import get_logger

logger = get_logger(__name__)
Progress = Callable[[int, int, Path, str, float | None], None]


class BatchItem(TypedDict):
    path: str
    status: str
    elapsed_seconds: float | None
    manifest: NotRequired[str]
    reason: NotRequired[str]


class BatchReport(TypedDict):
    counts: dict[str, int]
    items: list[BatchItem]
    error: str | None
    elapsed_seconds: float


AUDIO_SUFFIXES = frozenset(
    ".wav .mp3 .m4a .aac .flac .ogg .oga .opus .wma .aif .aiff .alac .mka .amr .ac3 .m4b".split()
)


def _audio_files(root: Path, recursive: bool) -> list[Path]:
    if root.is_symlink() or root.is_junction():
        raise ValueError(f"Linked input directory: {root}")
    pending = [root.absolute()]
    files = []
    while pending:
        for path in pending.pop().iterdir():
            if path.is_symlink() or path.is_junction():
                continue
            if recursive and path.is_dir():
                pending.append(path)
            elif path.suffix.lower() in AUDIO_SUFFIXES and path.is_file():
                files.append(path)
    return sorted(files, key=lambda path: (str(path).casefold(), str(path)))


_FATAL_CUDA_MESSAGES = (
    "CUDA error: an illegal memory access was encountered",
    "CUDA error: device-side assert triggered",
    "CUDA error: unspecified launch failure",
    "CUDA error: context is destroyed",
    "CUDA error: the context is destroyed",
)


def _shared_failure(exc: BaseException, *, cuda: bool) -> bool:
    seen: set[int] = set()
    while id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, pipeline.RuntimeLoadError):
            return True
        if isinstance(exc, OSError) and (
            exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) in (39, 112)
        ):
            return True
        if (
            cuda
            and isinstance(exc, RuntimeError)
            and str(exc).startswith(_FATAL_CUDA_MESSAGES)
        ):
            return True
        if exc.__cause__ is None:
            break
        exc = exc.__cause__
    return False


def run_folder(
    root: Path,
    *,
    results_dir: Path,
    log_path: Path | None = None,
    recursive: bool = False,
    provider: str | None = None,
    cpu_threads: int | None = None,
    batch_size: int | None = None,
    progress: Progress | None = None,
) -> BatchReport:
    started = perf_counter()
    counts: dict[str, int] = dict.fromkeys(
        ("published", "cached", "restored", "no_speech", "failed", "unprocessed"), 0
    )
    items: list[BatchItem] = []
    engine = pipeline.LazyEngine()
    files: list[Path] = []
    stopped = None
    try:
        files = _audio_files(root, recursive)
        if not files:
            raise ValueError(f"No matching audio files in {root.absolute()}")
        request = pipeline.resolve_request(provider, cpu_threads, batch_size)
    except Exception as exc:
        logger.exception("Folder setup failed")
        stopped = f"{type(exc).__name__}: {exc}"

    for index, path in enumerate(files, 1):
        item = BatchItem(path=str(path), status="unprocessed", elapsed_seconds=None)
        if stopped is not None:
            item["reason"] = stopped
        else:
            if progress:
                progress(index, len(files), path, "processing", None)
            before = perf_counter()
            try:
                outcome = pipeline.run_file(
                    path, request, results_dir, log_path, engine
                )
            except NoSpeechDetectedError as exc:
                item.update(status="no_speech", reason=str(exc))
            except AlignmentContractError as exc:
                logger.error("%s: %s", path, exc)
                item.update(status="failed", reason=exc.user_message())
            except Exception as exc:
                logger.exception("Transcription failed for %s", path)
                reason = f"{type(exc).__name__}: {exc}"
                item.update(status="failed", reason=reason)
                if _shared_failure(
                    exc, cuda=request["execution_policy"]["device"] == "cuda"
                ):
                    stopped = reason
            else:
                item.update(status=outcome.status, manifest=str(outcome.manifest_path))
            item["elapsed_seconds"] = perf_counter() - before
            if progress:
                progress(
                    index, len(files), path, item["status"], item["elapsed_seconds"]
                )
        counts[item["status"]] += 1
        items.append(item)
    return BatchReport(
        counts=counts,
        items=items,
        error=stopped,
        elapsed_seconds=perf_counter() - started,
    )
