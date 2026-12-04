from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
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
)
from scripts.asr.pipeline_types import PipelineOutcome, validate_production_request
from scripts.asr.prepared_model import validate_prepared_model
from scripts.import_compat import clear_optional_aliases, describe_import_error
from scripts.input_cache import audio_preparation_identity, load_input, save_input
from scripts.io_utils import canonical_sha256, sha256_file
from scripts.model_identity import validate_model
from scripts.process_logging import (
    LoggingSession,
    create_timestamped_log_path,
    filesystem_cli,
    filtered_log_messages,
    get_logger,
)
from scripts.runtime_paths import RuntimePaths, add_data_dir_argument
from scripts.text_normalization import TEXT_NORMALIZATION_POLICY

# 采样率 16kHz
SAMPLE_RATE = 16_000
SKILL_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = SKILL_ROOT / "models"
SUPPORTED_PROVIDERS = ("faster-whisper", "qwen3-asr")
QWEN3_ASR_LANGUAGES = frozenset(
    {"de", "en", "es", "fr", "it", "ja", "ko", "pt", "ru", "yue", "zh"}
)
logger = get_logger(__name__)


class Engine(Protocol):
    def __call__(
        self, samples: Any, request: dict[str, Any], execution: dict[str, Any]
    ) -> AlignedTranscript: ...


@dataclass(frozen=True)
class TranscribeOutcome:
    manifest_path: Path
    pipeline_outcome: PipelineOutcome | None


def _decode_audio(path: Path) -> Any:
    try:
        from faster_whisper.audio import decode_audio
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is required to decode local audio. Run setup first."
        ) from exc
    return decode_audio(str(path), sampling_rate=SAMPLE_RATE)


def _detect_language(samples: Any) -> str:
    model_dir = MODELS_DIR / "lang-id-voxlingua107-ecapa"
    validate_model("language-id", model_dir)
    clear_optional_aliases()
    try:
        import torch
        from speechbrain.inference.classifiers import EncoderClassifier
    except ImportError as exc:
        raise RuntimeError(
            describe_import_error("speechbrain.inference.classifiers", exc)
        ) from exc
    clear_optional_aliases()
    classifier = EncoderClassifier.from_hparams(
        source=str(model_dir),
        overrides={"pretrained_path": str(model_dir)},
        run_opts={"device": "cpu"},
    )
    if classifier is None:
        raise RuntimeError("Language identification model could not be loaded.")
    signal = torch.from_numpy(samples[: 60 * SAMPLE_RATE]).unsqueeze(0)
    _posterior, score, _index, labels = classifier.classify_batch(signal)
    probability = float(score.reshape(-1)[0].exp().item())
    if not labels or not math.isfinite(probability):
        raise RuntimeError("Language identification returned an invalid result.")
    language = str(labels[0]).split(":", 1)[0].strip().lower()
    if not language:
        raise RuntimeError("Language identification returned an empty language.")
    if probability < 0.8:
        logger.warning(
            "Language detection confidence is low: language=%s probability=%.3f; "
            "continuing with the highest-scoring language.",
            language,
            probability,
        )
    else:
        logger.info(
            "Language detected: language=%s probability=%.3f",
            language,
            probability,
        )
    return language


def _language_detection_samples(
    samples: Any,
    speech_intervals: list[tuple[int, int]],
) -> np.ndarray:
    remaining = 30 * SAMPLE_RATE
    selected: list[np.ndarray] = []
    source = np.asarray(samples, dtype=np.float32)
    for start, end in speech_intervals:
        if remaining <= 0:
            break
        take = min(max(0, end - start), remaining)
        if take:
            selected.append(source[start : start + take])
            remaining -= take
    if not selected:
        raise RuntimeError("Language detection requires usable speech.")
    return np.concatenate(selected)


def _qwen3_asr_ready() -> bool:
    if (
        importlib.util.find_spec("qwen_asr") is None
        or importlib.util.find_spec("torch") is None
    ):
        return False
    try:
        validate_model(
            "qwen3-asr",
            MODELS_DIR / "qwen3-asr-0.6b",
            MODELS_DIR / "qwen3-forcedaligner-0.6b",
        )
    except RuntimeError:
        return False
    import torch

    return bool(torch.cuda.is_available())


def _whisper_ready() -> bool:
    if importlib.util.find_spec("faster_whisper") is None:
        return False
    try:
        validate_model("faster-whisper", MODELS_DIR / "faster-whisper-small")
    except RuntimeError:
        return False
    return True


def _select_provider(requested: str | None, language: str) -> str:
    if requested is not None:
        if requested not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported transcription provider: {requested}")
        if requested == "qwen3-asr" and language not in QWEN3_ASR_LANGUAGES:
            supported = ", ".join(sorted(QWEN3_ASR_LANGUAGES))
            raise ValueError(
                f"Qwen3-ASR does not support language '{language}'. Supported: {supported}."
            )
        return requested
    if language in QWEN3_ASR_LANGUAGES and _qwen3_asr_ready():
        return "qwen3-asr"
    if _whisper_ready():
        return "faster-whisper"
    raise RuntimeError(
        "No transcription Provider is ready. Install Qwen3-ASR or faster-whisper first."
    )


def run_transcribe(
    audio_path: Path,
    *,
    language: str | None = None,
    provider: str | None = None,
    beam_size: int = 5,
    compute_type: str = "float32",
    cpu_threads: int | None = None,
    num_workers: int | None = None,
    results_dir: Path | None = None,
    log_path: Path | None = None,
    decoder: Callable[[Path], Any] = _decode_audio,
    vad_detector: Callable[[Any], list[tuple[int, int]]] | None = None,
    language_detector: Callable[[Any], str] = _detect_language,
    engine: Engine | None = None,
    prepared_model: Any | None = None,
) -> TranscribeOutcome:
    results_dir = (results_dir or RuntimePaths.resolve().results_dir).resolve()
    audio_path = audio_path.resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Hashing is streamed, so audio identity does not depend on the input path or
    # require loading the whole source file into a second memory buffer.
    audio_id = sha256_file(audio_path)
    size = audio_path.stat().st_size
    from scripts.asr.chunking import (
        DEFAULT_VAD_PARAMETERS,
        NormalizedAudio,
        detect_speech_samples,
    )

    # 自定义解码/检测函数不能借用生产解析缓存。
    cacheable = (
        decoder is _decode_audio
        and vad_detector is None
        and language_detector is _detect_language
    )
    input_identity: dict[str, Any] = (
        {
            "audio_id": audio_id,
            "size": size,
            "sample_rate": SAMPLE_RATE,
            "decoder": audio_preparation_identity(),
            "language_detection": None,
        }
        if cacheable
        else {}
    )
    if cacheable and language is None:
        input_identity["language_detection"] = {
            "model": validate_model(
                "language-id", MODELS_DIR / "lang-id-voxlingua107-ecapa"
            ),
            "dependencies": {
                name: version(name) for name in ("speechbrain", "torch", "torchaudio")
            },
            "vad_parameters": asdict(DEFAULT_VAD_PARAMETERS),
            "speech_samples": 30 * SAMPLE_RATE,
        }
    input_path = (
        results_dir
        / audio_id
        / ("input-auto.json" if language is None else "input.json")
    )
    cached_input = load_input(input_path, input_identity) if cacheable else None
    samples: Any = None
    normalized_audio: NormalizedAudio | None = None
    speech_intervals: list[tuple[int, int]] | None = None
    if cached_input is not None:
        sample_count, detected_language = cached_input
    else:
        samples = decoder(audio_path)
        sample_count = int(len(samples))
        if sample_count <= 0:
            raise ValueError("Decoded audio is empty.")
        normalized_audio = NormalizedAudio(
            np.asarray(samples, dtype=np.float32), SAMPLE_RATE
        )
        detected_language = None
        if language is None:
            speech_intervals = (
                vad_detector(normalized_audio)
                if vad_detector is not None
                else detect_speech_samples(normalized_audio, DEFAULT_VAD_PARAMETERS)
            )
            detected_language = (
                language_detector(
                    _language_detection_samples(samples, speech_intervals)
                )
                .strip()
                .lower()
            )
        if cacheable:
            save_input(input_path, input_identity, sample_count, detected_language)
    resolved_language = (language or detected_language or "").strip().lower()
    if not resolved_language:
        raise ValueError("Resolved language must not be empty.")
    provider = _select_provider(provider, resolved_language)
    from scripts.asr.execution import Qwen3AsrCudaPolicy, WhisperCpuPolicy
    from scripts.asr.providers import Qwen3AsrProvider, WhisperProvider
    from scripts.runtime_options import TranscribeOptions

    if provider == "faster-whisper":
        options = TranscribeOptions(
            language=resolved_language,
            compute_type=compute_type,
            beam_size=beam_size,
            cpu_threads=cpu_threads,
            num_workers=num_workers,
        )
        provider_strategy = WhisperProvider(options)
        policy = WhisperCpuPolicy(options)
    else:
        provider_strategy = Qwen3AsrProvider(resolved_language)
        policy = Qwen3AsrCudaPolicy()
    execution = policy.execution_identity(sample_count)
    canonical_request = {
        "provider": provider,
        "language": resolved_language,
        "provider_identity": {
            **provider_strategy.request_identity(),
            "audio_preparation": audio_preparation_identity(),
        },
        "execution_policy": execution,
        "vad_parameters": asdict(DEFAULT_VAD_PARAMETERS),
        "planning_parameters": asdict(policy.planning_parameters),
        "text_normalization": TEXT_NORMALIZATION_POLICY,
        "alignment_policy": dict(ALIGNMENT_POLICY),
    }
    validate_production_request(
        {
            **canonical_request["provider_identity"],
            "alignment_policy": dict(ALIGNMENT_POLICY),
        },
        execution,
        DEFAULT_VAD_PARAMETERS,
        policy.planning_parameters,
    )
    if prepared_model is not None:
        validate_prepared_model(
            prepared_model, canonical_request["provider_identity"], execution
        )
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
                return TranscribeOutcome(manifest_path.resolve(), None)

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
            pipeline_outcome: PipelineOutcome | None = None
            if workspace_result is None:
                if normalized_audio is None:
                    samples = decoder(audio_path)
                    if len(samples) != sample_count:
                        input_path.unlink(missing_ok=True)
                        raise ValueError(
                            "Decoded audio changed; input cache invalidated. Retry transcription."
                        )
                    normalized_audio = NormalizedAudio(
                        np.asarray(samples, dtype=np.float32), SAMPLE_RATE
                    )
                if engine is None:
                    from scripts.asr.pipeline import run_asr_pipeline

                    if provider == "faster-whisper":
                        assert isinstance(provider_strategy, WhisperProvider)
                        assert isinstance(policy, WhisperCpuPolicy)
                        pipeline_outcome = run_asr_pipeline(
                            audio_path,
                            result_dir / "workspace",
                            provider_strategy,
                            policy,
                            audio_id=audio_id,
                            audio_size=size,
                            config_digest=config_digest,
                            prepared_audio=normalized_audio,
                            prepared_vad=speech_intervals,
                            prepared_model=prepared_model,
                            vad_detector=vad_detector,
                        )
                    else:
                        assert isinstance(provider_strategy, Qwen3AsrProvider)
                        assert isinstance(policy, Qwen3AsrCudaPolicy)
                        pipeline_outcome = run_asr_pipeline(
                            audio_path,
                            result_dir / "workspace",
                            provider_strategy,
                            policy,
                            audio_id=audio_id,
                            audio_size=size,
                            config_digest=config_digest,
                            prepared_audio=normalized_audio,
                            prepared_vad=speech_intervals,
                            prepared_model=prepared_model,
                            vad_detector=vad_detector,
                        )
                else:
                    candidate = engine(samples, canonical_request, execution)
                    result, report = accept_provider_transcript(
                        candidate,
                        duration=audio["duration"],
                        chunk_index="whole_audio",
                        language=resolved_language,
                    )
                    if report.dropped_zero_duration_items:
                        logger.warning(
                            "ASR timestamp cleanup: provider=%s chunk=whole_audio "
                            "action=drop_zero_duration_items dropped=%d "
                            "first_start=%.3f last_end=%.3f",
                            provider,
                            report.dropped_zero_duration_items,
                            report.first_start,
                            report.last_end,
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
            return TranscribeOutcome(manifest, pipeline_outcome)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe a local audio file.")
    parser.add_argument("audio_path", type=Path)
    parser.add_argument("--language")
    parser.add_argument("--provider", choices=SUPPORTED_PROVIDERS)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--compute-type", default="float32")
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--num-workers", type=int)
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
                beam_size=args.beam_size,
                compute_type=args.compute_type,
                cpu_threads=args.cpu_threads,
                num_workers=args.num_workers,
                results_dir=(args.results_dir or paths.results_dir).resolve(),
                log_path=startup_path,
            )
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
