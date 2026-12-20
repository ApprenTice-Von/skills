from __future__ import annotations

from pathlib import Path
from typing import Mapping

from scripts.dependency_policy import (
    BASE_IMPORTS,
    COHERE_IMPORTS,
    PYTORCH_PROBE,
    TORCH_IMPORTS,
    parse_pytorch_probe,
)
from scripts.process_logging import ProcessLogger, SetupError


def verify_core_imports(
    python: Path,
    logger: ProcessLogger,
    env: Mapping[str, str],
) -> None:
    statement = "; ".join(
        f"import {module}" for module in BASE_IMPORTS + TORCH_IMPORTS + COHERE_IMPORTS
    )
    statement += (
        "; from scripts.dependency_policy import verify_contract; verify_contract()"
    )
    logger.run(
        [python, "-c", statement],
        "Verify core imports",
        env=env,
    )


def verify_cpu_pytorch_build(
    python: Path,
    logger: ProcessLogger,
    env: Mapping[str, str],
) -> None:
    result = logger.run(
        [python, "-c", PYTORCH_PROBE],
        "Verify CPU PyTorch build",
        env=env,
    )
    try:
        probe = parse_pytorch_probe(result.output)
    except ValueError as exc:
        raise SetupError("Unable to inspect the installed PyTorch build.") from exc
    if probe["cuda_build"] is not None:
        raise SetupError(
            "Default setup requires the CPU PyTorch build, but found "
            f"torch {probe['version']} with CUDA {probe['cuda_build']}. "
            r"Run uv sync --python 3.12 --no-dev --extra cpu."
        )
