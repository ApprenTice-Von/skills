from __future__ import annotations

import json
from typing import Any

BASE_IMPORTS = (
    "audio_transcribe_contract",
    "av",
    "numpy",
    "lingua",
)

TORCH_IMPORTS = (
    "torch",
    "torchaudio",
)

COHERE_IMPORTS = (
    "transformers",
    "huggingface_hub",
    "transformers.models.cohere_asr_v2.processing_cohere_asr_v2",
    "transformers.models.cohere_asr_v2.modeling_cohere_asr_v2",
)


def verify_contract() -> None:
    import tomllib
    from importlib.metadata import version
    from pathlib import Path

    import audio_transcribe_contract as contract

    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    requirements = tomllib.loads(project.read_text(encoding="utf-8"))["project"][
        "dependencies"
    ]
    installed = version("audio-transcribe-contract")
    if f"audio-transcribe-contract=={installed}" not in requirements:
        raise RuntimeError(
            f"Installed audio-transcribe-contract {installed} does not match pyproject.toml. Run setup."
        )
    schema = getattr(contract, "PUBLIC_SCHEMA_VERSION", None)
    if (
        type(schema) is not int
        or schema != 6
        or not all(
            callable(getattr(contract, name, None))
            for name in (
                "load_manifest",
                "load_result",
                "ResultManifest",
                "TranscriptionResult",
                "ResultValidationError",
            )
        )
    ):
        raise RuntimeError(
            "Expected audio-transcribe-contract public schema 6 and producer API. Run setup."
        )


def pytorch_capabilities() -> dict[str, str | bool | None]:
    import torch

    available = torch.cuda.is_available()
    return {
        "version": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "cuda_available": available,
        "bf16_supported": available and torch.cuda.is_bf16_supported(),
    }


def supports_cohere(probe: dict[str, str | bool | None]) -> bool:
    return (
        probe.get("cuda_build") is not None
        and probe.get("cuda_available") is True
        and probe.get("bf16_supported") is True
    )


PYTORCH_PROBE = """
import json
from scripts.dependency_policy import pytorch_capabilities
print(json.dumps(pytorch_capabilities()))
"""


def parse_pytorch_probe(output: str) -> dict[str, str | bool | None]:
    try:
        payload: Any = json.loads(output.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise ValueError("PyTorch probe did not return valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("PyTorch probe must return an object")
    version = payload.get("version")
    cuda_build = payload.get("cuda_build")
    cuda_available = payload.get("cuda_available")
    bf16 = payload.get("bf16_supported")
    if (
        not isinstance(version, str)
        or (cuda_build is not None and not isinstance(cuda_build, str))
        or not isinstance(cuda_available, bool)
        or not isinstance(bf16, bool)
    ):
        raise ValueError("PyTorch probe returned invalid fields")
    return {
        "version": version,
        "cuda_build": cuda_build,
        "cuda_available": cuda_available,
        "bf16_supported": bf16,
    }
