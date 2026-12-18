from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from scripts.artifacts import (
    publish_result,
)
from scripts.asr.alignment import (
    ALIGNMENT_POLICY,
)
from scripts.asr.chunking.types import SAMPLE_RATE
from scripts.asr.pipeline_types import validate_production_request
from scripts.asr.prepared_model import validate_prepared_model
from scripts.input_cache import audio_preparation_identity
from scripts.io_utils import canonical_sha256, sha256_file
from scripts.text_normalization import TEXT_NORMALIZATION_POLICY
from scripts.transcribe import TranscribeOutcome


def run_project(
    audio_path: Path,
    *,
    language: str,
    provider: str,
    results_dir: Path,
    prepared_model: Any = None,
) -> TranscribeOutcome:
    from benchmark.worker import provider_runtime
    from scripts.asr.chunking import DEFAULT_VAD_PARAMETERS, decode_normalized_audio
    from scripts.asr.pipeline import run_asr_pipeline

    audio_id = sha256_file(audio_path)
    size = audio_path.stat().st_size
    normalized_audio = decode_normalized_audio(audio_path)
    sample_count = normalized_audio.sample_count
    provider_strategy, policy, execution, _ = provider_runtime(
        provider, language, sample_count, "project-slicing"
    )
    canonical_request = {
        "provider": provider,
        "language": language,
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
    result_dir = results_dir / audio_id / (f"{provider}-{language}-{config_digest}")

    audio = {
        "id": audio_id,
        "size": size,
        "sample_count": sample_count,
        "sample_rate": SAMPLE_RATE,
        "duration": sample_count / SAMPLE_RATE,
    }

    outcome = run_asr_pipeline(
        audio_path,
        result_dir / "workspace",
        provider_strategy,
        policy,
        audio_id=audio_id,
        audio_size=size,
        config_digest=config_digest,
        prepared_audio=normalized_audio,
        prepared_model=prepared_model,
    )
    manifest = publish_result(
        result_dir, audio=audio, request=request, replace_existing=True
    )
    return TranscribeOutcome(manifest, outcome)
