from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

from audio_transcribe_contract import (
    ResultManifest,
    ResultValidationError,
    load_manifest,
    load_result,
)

from scripts.artifacts import publish_result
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
from scripts.asr.decode import SAMPLE_RATE, audio_preparation_identity, decode_audio
from scripts.dependency_policy import pytorch_capabilities, supports_cohere
from scripts.io_utils import canonical_sha256, sha256_file
from scripts.language_detection import detect_language, detection_policy
from scripts.model_identity import MODEL_REVISIONS, MODELS_DIR, validate_model
from scripts.process_logging import configure_file_logging, get_logger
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
    status: Literal["published", "cached"] = "published"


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
    provider = select_provider(provider)
    if not pinned_transformers():
        raise RuntimeError("Transformers revision mismatch. Run setup.")
    preparation = audio_preparation_identity()
    return _canonical_request(provider, cpu_threads, preparation, batch_size=batch_size)


def _matching_source_manifest(
    manifest_path: Path,
    *,
    audio_id: str,
    size: int,
    request: dict[str, Any],
) -> ResultManifest | None:
    try:
        manifest = load_manifest(manifest_path)
    except ResultValidationError:
        return None
    audio = manifest["audio"]
    if (
        audio["id"] != audio_id
        or audio["size"] != size
        or audio["sample_rate"] != SAMPLE_RATE
        or manifest["request"] != request
    ):
        raise ResultValidationError(
            "Published result identity does not match current request."
        )
    return manifest


def run_file(
    audio_path: Path,
    canonical_request: dict[str, Any],
    results_dir: Path,
    log_path: Path | None,
    engine: Engine,
    decoder: Callable[[Path], Any] = decode_audio,
) -> TranscribeOutcome:
    provider = canonical_request["provider"]
    audio_id = sha256_file(audio_path)
    size = audio_path.stat().st_size
    config_digest = canonical_sha256(canonical_request)
    request = {"config_digest": config_digest, **canonical_request}
    result_dir = results_dir / audio_id / f"{provider}-{config_digest}"
    manifest_path = result_dir / "manifest.json"

    existing_manifest = _matching_source_manifest(
        manifest_path, audio_id=audio_id, size=size, request=request
    )
    if existing_manifest is not None:
        try:
            load_result(manifest_path, manifest=existing_manifest)
        except ResultValidationError:
            pass
        else:
            return TranscribeOutcome(manifest_path.resolve(), "cached")

    active_log = log_path or result_dir / "transcribe.log"
    mode = "a" if log_path is not None or manifest_path.exists() else "w"
    with configure_file_logging(active_log, mode=mode):
        logger.info(
            "Transcription invocation: input=%s audio_id=%s config_digest=%s",
            audio_path,
            audio_id,
            config_digest,
        )
        samples = decoder(audio_path)
        sample_count = len(samples)
        if not sample_count:
            raise ValueError("Decoded audio is empty.")
        duration = sample_count / SAMPLE_RATE
        audio = {
            "id": audio_id,
            "size": size,
            "sample_count": sample_count,
            "sample_rate": SAMPLE_RATE,
            "duration": duration,
        }
        if existing_manifest is not None and existing_manifest["audio"] != audio:
            raise ResultValidationError(
                "Published result identity does not match current request."
            )
        candidate = engine(
            samples, canonical_request, canonical_request["execution_policy"]
        )
        alignment = accept_transcription(candidate, duration, provider, logger)
        language = detect_language(alignment.text)
        manifest = publish_result(
            result_dir,
            audio=audio,
            request=request,
            alignment=alignment,
            language=language,
            replace_existing=True,
            existing_bundle_checked=True,
        ).resolve()
        return TranscribeOutcome(manifest, "published")
