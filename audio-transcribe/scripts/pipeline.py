from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

from audio_transcribe_contract import ResultValidationError

from scripts.artifacts import (
    WorkspaceResult,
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
    accept_transcription,
)
from scripts.asr.cohere import (
    COMMIT,
    MODELS,
    CohereRuntime,
    execution_policy,
    pinned_transformers,
)
from scripts.asr.decode import SAMPLE_RATE, decode_audio
from scripts.dependency_policy import (
    pytorch_capabilities,
    supports_cohere,
    verify_contract,
)
from scripts.input_cache import audio_preparation_identity, load_input, save_input
from scripts.io_utils import canonical_sha256, sha256_file
from scripts.language_detection import detection_policy
from scripts.model_identity import MODEL_REVISIONS, MODELS_DIR, validate_model
from scripts.process_logging import (
    LoggingSession,
    get_logger,
)
from scripts.runtime_paths import RuntimePaths

SUPPORTED_PROVIDERS = tuple(MODELS)
logger = get_logger(__name__)


class Engine(Protocol):
    def __call__(
        self, samples: Any, request: dict[str, Any], execution: dict[str, Any]
    ) -> AlignedTranscript: ...


@dataclass(frozen=True)
class TranscribeOutcome:
    manifest_path: Path
    status: Literal["published", "cached", "restored"] = "published"


class RuntimeLoadError(RuntimeError):
    pass


class LazyEngine:
    def __init__(self) -> None:
        self.runtime: CohereRuntime | None = None

    def __call__(
        self, samples: Any, request: dict[str, Any], execution: dict[str, Any]
    ) -> AlignedTranscript:
        if self.runtime is None:
            provider = request["provider"]
            path = MODELS_DIR / MODEL_REVISIONS[provider]["logical_id"]
            try:
                validate_model(provider, path)
                self.runtime = CohereRuntime(path, execution)
            except Exception as exc:
                raise RuntimeLoadError(f"Cannot load {provider}: {exc}") from exc
        return self.runtime.transcribe(samples)


def select_provider(requested: str | None) -> str:
    if requested is not None and requested not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported transcription provider: {requested}")
    for name in [requested] if requested else SUPPORTED_PROVIDERS:
        try:
            validate_model(name, MODELS_DIR / MODEL_REVISIONS[name]["logical_id"])
            if name == "cohere" and not supports_cohere(pytorch_capabilities()):
                raise RuntimeError("Cohere requires a BF16-capable CUDA device.")
            return name
        except RuntimeError:
            if requested:
                raise
    raise RuntimeError("No Cohere model is ready. Run scripts/check_dependencies.bat.")


def _canonical_request(
    provider: str,
    cpu_threads: int | None,
    preparation: dict[str, Any],
    *,
    batch_size: int | None,
) -> dict[str, Any]:
    execution = execution_policy(provider, cpu_threads, batch_size=batch_size)
    model = MODEL_REVISIONS[provider]
    return {
        "provider": provider,
        "language_detection": detection_policy(),
        "provider_identity": {
            "model": model,
            "transformers_commit": COMMIT,
            "dependencies": {
                name: version(name)
                for name in (
                    "torch",
                    "torchaudio",
                    "tokenizers",
                    "transformers",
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
        "alignment_policy": dict(ALIGNMENT_POLICY),
    }


def _transcribe_to_workspace(
    samples: Any,
    workspace_path: Path,
    *,
    audio: dict[str, Any],
    request: dict[str, Any],
    config_digest: str,
    engine: Engine,
) -> WorkspaceResult:
    provider = request["provider"]
    candidate = engine(samples, request, request["execution_policy"])
    result = accept_transcription(candidate, audio["duration"], provider, logger)
    return write_workspace_result(
        workspace_path,
        audio_id=audio["id"],
        config_digest=config_digest,
        text=result.text,
        items=list(result.items),
        duration=audio["duration"],
        provider=provider,
    )


def run_transcribe(
    audio_path: Path,
    *,
    provider: str | None = None,
    batch_size: int | None = None,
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

    request = resolve_request(provider, cpu_threads, batch_size)
    return run_file(
        audio_path,
        request,
        results_dir,
        log_path,
        engine if engine is not None else LazyEngine(),
        decoder,
    )


def resolve_request(
    provider: str | None, cpu_threads: int | None, batch_size: int | None
) -> dict[str, Any]:
    verify_contract()
    provider = select_provider(provider)
    if not pinned_transformers():
        raise RuntimeError("Transformers revision mismatch. Run setup.")
    preparation = audio_preparation_identity()
    return _canonical_request(provider, cpu_threads, preparation, batch_size=batch_size)


def run_file(
    audio_path: Path,
    canonical_request: dict[str, Any],
    results_dir: Path,
    log_path: Path | None,
    engine: Engine,
    decoder: Callable[[Path], Any] = decode_audio,
) -> TranscribeOutcome:
    provider = canonical_request["provider"]
    preparation = canonical_request["provider_identity"]["audio_preparation"]
    # Hashing is streamed, so audio identity does not depend on the input path or
    # require loading the whole source file into a second memory buffer.
    audio_id = sha256_file(audio_path)
    size = audio_path.stat().st_size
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
    result_dir = results_dir / audio_id / (f"{provider}-{config_digest}")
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
                return TranscribeOutcome(manifest_path.resolve(), "cached")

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
                        expected_duration=audio["duration"],
                    )
                except ResultValidationError:
                    logger.warning(
                        "Workspace result invalid: rebuilding from pipeline state."
                    )
            restored = workspace_result is not None
            if workspace_result is None:
                if samples is None:
                    samples = decoder(audio_path)
                    if len(samples) != sample_count:
                        input_path.unlink(missing_ok=True)
                        raise ValueError(
                            "Decoded audio changed; input cache invalidated. Retry transcription."
                        )
                workspace_result = _transcribe_to_workspace(
                    samples,
                    workspace_path,
                    audio=audio,
                    request=canonical_request,
                    config_digest=config_digest,
                    engine=engine,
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
            return TranscribeOutcome(manifest, "restored" if restored else "published")
