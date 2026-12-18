from __future__ import annotations

import argparse
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable, Protocol

from audio_transcribe_contract import ResultValidationError

from scripts.artifacts import (
    load_verified_result,
    load_workspace_result,
    matching_manifest,
    publish_result,
    result_lock,
    write_workspace_result,
)
from scripts.asr.alignment import (
    ALIGNMENT_POLICY,
    AlignedTranscript,
    accept_provider_transcript,
    log_cleanup_report,
)
from scripts.asr.cohere import COMMIT, MODELS, CohereRuntime, pinned_transformers
from scripts.asr.decode import SAMPLE_RATE, decode_audio
from scripts.asr.errors import NoSpeechDetectedError as NoSpeechDetectedError
from scripts.input_cache import audio_preparation_identity, load_input, save_input
from scripts.io_utils import canonical_sha256, sha256_file
from scripts.model_identity import MODEL_REVISIONS, MODELS_DIR, validate_model
from scripts.process_logging import (
    LoggingSession,
    create_timestamped_log_path,
    filesystem_cli,
    filtered_log_messages,
    get_logger,
)
from scripts.runtime_paths import RuntimePaths, add_data_dir_argument
from scripts.text_normalization import TEXT_NORMALIZATION_POLICY

SUPPORTED_PROVIDERS = tuple(MODELS)
LANGUAGES = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)
EXIT_CODE_NO_SPEECH = 2
logger = get_logger(__name__)


class Engine(Protocol):
    def __call__(
        self, samples: Any, request: dict[str, Any], execution: dict[str, Any]
    ) -> AlignedTranscript: ...


@dataclass(frozen=True)
class TranscribeOutcome:
    manifest_path: Path


def select_provider(requested: str | None) -> str:
    if requested is not None and requested not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported transcription provider: {requested}")
    for name in [requested] if requested else SUPPORTED_PROVIDERS:
        try:
            validate_model(name, MODELS_DIR / MODEL_REVISIONS[name]["logical_id"])
            if name == "cohere":
                import torch

                if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                    raise RuntimeError("Cohere requires a BF16-capable CUDA device.")
            return name
        except RuntimeError:
            if requested:
                raise
    raise RuntimeError("No Cohere model is ready. Run scripts/check_dependencies.bat.")


def run_transcribe(
    audio_path: Path,
    *,
    language: str | None = None,
    provider: str | None = None,
    cpu_threads: int | None = None,
    results_dir: Path | None = None,
    log_path: Path | None = None,
    decoder: Callable[[Path], Any] = decode_audio,
    engine: Engine | None = None,
) -> TranscribeOutcome:
    results_dir = (results_dir or RuntimePaths.resolve().results_dir).resolve()
    audio_path = audio_path.resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Hashing is streamed, so audio identity does not depend on the input path or
    # require loading the whole source file into a second memory buffer.
    audio_id = sha256_file(audio_path)
    size = audio_path.stat().st_size
    if language is not None:
        language = language.strip().lower()
        if language not in LANGUAGES:
            raise ValueError("Unsupported language. Choose " + ", ".join(LANGUAGES))
    provider = select_provider(provider)
    resolved_language = language or "und"
    if not pinned_transformers():
        raise RuntimeError("Transformers revision mismatch. Run setup.")
    if cpu_threads is not None and (type(cpu_threads) is not int or cpu_threads < 1):
        raise ValueError("cpu_threads must be a positive integer.")
    gpu = provider == "cohere"
    model = MODEL_REVISIONS[provider]
    execution = {
        "device": "cuda" if gpu else "cpu",
        "dtype": "bfloat16" if gpu else "float32",
        "batch_size": 8 if gpu else 4,
        "cpu_threads": cpu_threads or min(24, os.cpu_count() or 1),
        "seed": 0,
    }
    preparation = audio_preparation_identity()
    canonical_request: dict[str, Any] = {
        "provider": provider,
        "language": resolved_language,
        "provider_identity": {
            "model": model,
            "language": language or "auto",
            "transformers_commit": COMMIT,
            "dependencies": {
                name: version(name)
                for name in (
                    "torch",
                    "torchaudio",
                    "tokenizers",
                    "transformers",
                    "OpenCC",
                )
            },
            "audio_preparation": preparation,
        },
        "execution_policy": execution,
        "vad_parameters": {},
        "planning_parameters": {
            "mode": "native-energy",
            "offset": "samples",
            "join": "processor-script",
        },
        "text_normalization": TEXT_NORMALIZATION_POLICY,
        "alignment_policy": dict(ALIGNMENT_POLICY),
    }
    input_identity = {"audio_id": audio_id, "size": size, "decoder": preparation}
    input_path = results_dir / audio_id / "input.json"
    cacheable = decoder is decode_audio
    sample_count = load_input(input_path, input_identity) if cacheable else None
    samples = None
    if sample_count is None:
        samples = decoder(audio_path)
        sample_count = len(samples)
        if not sample_count:
            raise ValueError("Decoded audio is empty.")
        if cacheable:
            save_input(input_path, input_identity, sample_count)
    config_digest = canonical_sha256(canonical_request)
    request = {"config_digest": config_digest, **canonical_request}
    result_dir = (
        results_dir / audio_id / (f"{provider}-{resolved_language}-{config_digest}")
    )
    manifest_path = result_dir / "manifest.json"
    audio = {
        "id": audio_id,
        "size": size,
        "sample_count": sample_count,
        "sample_rate": SAMPLE_RATE,
        "duration": sample_count / SAMPLE_RATE,
    }

    with result_lock(result_dir):
        previous_manifest = matching_manifest(
            manifest_path, audio=audio, request=request
        )
        if previous_manifest is not None:
            try:
                load_verified_result(manifest_path, previous_manifest)
            except ResultValidationError:
                pass
            else:
                return TranscribeOutcome(manifest_path.resolve())

        current_session = LoggingSession.current()
        session_context = (
            nullcontext(current_session)
            if current_session is not None and log_path == current_session.log_path
            else LoggingSession(
                log_path or result_dir / "transcribe.log",
                mode="a" if log_path is not None or manifest_path.exists() else "w",
            )
        )
        with session_context:
            logger.info(
                "Transcription invocation: input=%s audio_id=%s config_digest=%s",
                audio_path,
                audio_id,
                config_digest,
            )
            workspace_path = result_dir / "workspace" / "result.json"
            workspace_result = None
            if workspace_path.exists():
                try:
                    workspace_result = load_workspace_result(
                        workspace_path,
                        expected_audio_id=audio_id,
                        expected_config_digest=config_digest,
                        expected_provider=provider,
                        expected_language=resolved_language,
                        expected_duration=audio["duration"],
                    )
                except ResultValidationError:
                    logger.warning(
                        "Workspace result invalid: rebuilding from pipeline state."
                    )
            if workspace_result is None:
                if samples is None:
                    samples = decoder(audio_path)
                    if len(samples) != sample_count:
                        input_path.unlink(missing_ok=True)
                        raise ValueError(
                            "Decoded audio changed; input cache invalidated. Retry transcription."
                        )
                if engine is None:
                    path = MODELS_DIR / model["logical_id"]
                    validate_model(provider, path)
                    candidate = CohereRuntime(path, execution, language).transcribe(
                        samples
                    )
                else:
                    candidate = engine(samples, canonical_request, execution)
                result, report = accept_provider_transcript(
                    candidate,
                    duration=audio["duration"],
                    chunk_index="whole_audio",
                    language=resolved_language,
                )
                log_cleanup_report(logger, provider, "whole_audio", report)
                if not result.text.strip() or not result.items:
                    raise NoSpeechDetectedError(
                        "No recognizable speech remained after transcription."
                    )
                workspace_result = write_workspace_result(
                    workspace_path,
                    audio_id=audio_id,
                    config_digest=config_digest,
                    text=result.text,
                    items=list(result.items),
                    duration=audio["duration"],
                    provider=provider,
                    language=resolved_language,
                )
            manifest = publish_result(
                result_dir,
                audio=audio,
                request=request,
                replace_existing=True,
                previous_manifest=previous_manifest,
                existing_bundle_checked=True,
                workspace_result=workspace_result,
            ).resolve()
            return TranscribeOutcome(manifest)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe a local audio file.")
    parser.add_argument("audio_path", type=Path)
    parser.add_argument("--language", choices=LANGUAGES, type=str.lower)
    parser.add_argument("--provider", choices=SUPPORTED_PROVIDERS)
    parser.add_argument("--cpu-threads", type=int)
    add_data_dir_argument(parser)
    parser.add_argument("--results-dir", type=Path)
    return parser.parse_args(argv)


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
    session = LoggingSession(startup_path).start()
    try:
        with session, filtered_log_messages():
            outcome = run_transcribe(
                args.audio_path,
                language=args.language,
                provider=args.provider,
                cpu_threads=args.cpu_threads,
                results_dir=(args.results_dir or paths.results_dir).resolve(),
                log_path=startup_path,
            )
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
