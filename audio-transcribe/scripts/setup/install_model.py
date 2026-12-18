from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from scripts.dependency_policy import (
    COHERE_IMPORTS,
    PYTORCH_PROBE,
    TORCH_IMPORTS,
    parse_pytorch_probe,
)
from scripts.import_compat import probe_statement
from scripts.model_identity import MODEL_FILES, MODEL_REVISIONS
from scripts.process_logging import ProcessLogger, SetupError, filesystem_cli
from scripts.runtime_paths import add_data_dir_argument
from scripts.setup.download_models import download_model
from scripts.setup.environment import (
    SetupPaths,
    assert_python_312,
    configure_environment,
    create_log_path,
    read_python_version,
)


def verify_cuda_environment(python: Path, logger: ProcessLogger) -> None:
    imports = TORCH_IMPORTS + COHERE_IMPORTS
    try:
        logger.run(
            [python, "-c", probe_statement(imports)],
            "Verify Cohere imports",
            env=os.environ,
        )
    except SetupError as exc:
        raise SetupError(
            f"Cohere import verification failed: {exc}. Inspect the full log; "
            "only repair missing required dependencies with "
            r"uv sync --python 3.12 --no-dev --extra cuda "
            "before installing Cohere models."
        ) from exc
    result = logger.run(
        [python, "-c", PYTORCH_PROBE],
        "Verify Cohere CUDA environment",
        env=os.environ,
    )
    try:
        probe = parse_pytorch_probe(result.output)
    except ValueError as exc:
        raise SetupError("Unable to inspect the installed PyTorch build.") from exc
    if probe["cuda_build"] is None:
        raise SetupError(
            "Cohere requires a CUDA-enabled PyTorch build. Run "
            r"uv sync --python 3.12 --no-dev --extra cuda."
        )
    if not probe["cuda_available"]:
        raise SetupError(
            "Cohere requires an available CUDA GPU with BF16 support and compatible driver; "
            f"the installed PyTorch build targets CUDA {probe['cuda_build']}."
        )


def run_model_setup(
    model: str, root: Path | None = None, *, data_dir: Path | None = None
) -> Path:
    root = root or Path(__file__).resolve().parents[2]
    paths = SetupPaths.from_root(root, data_dir)
    configure_environment(paths, os.environ)
    logger = ProcessLogger(create_log_path(paths))
    python = Path(sys.executable).resolve()
    print(f"Full log: {logger.log_path}")
    try:
        if python != paths.venv_python.resolve():
            raise SetupError(
                "Run model setup with "
                rf"uv run --no-sync python -m scripts.setup.install_model --model {model}"
            )

        if model not in MODEL_REVISIONS:
            raise SetupError(f"Unsupported model: {model}")
        identity = MODEL_REVISIONS[model]
        logger.step(1, 2, "Verify Cohere environment")
        assert_python_312(read_python_version(python, logger), "Existing .venv")
        if model == "cohere":
            verify_cuda_environment(python, logger)
        else:
            logger.run(
                [python, "-c", probe_statement(TORCH_IMPORTS + COHERE_IMPORTS)],
                "Verify Cohere imports",
                env=os.environ,
            )
        logger.step(2, 2, f"Download and verify {model}")
        download_model(
            python,
            identity["repo"],
            identity["revision"],
            paths.models_dir / identity["logical_id"],
            MODEL_FILES,
            logger,
            os.environ,
            require_all=True,
        )

        print(f"{model} model setup completed.")
        return logger.log_path
    except Exception:
        logger.logger.exception("Model setup failed")
        raise
    finally:
        logger.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download local ASR models.")
    parser.add_argument(
        "--model",
        required=True,
        choices=tuple(MODEL_REVISIONS),
        help="Model family to download.",
    )
    add_data_dir_argument(parser)
    return parser.parse_args()


@filesystem_cli
def main() -> int:
    args = parse_args()
    try:
        run_model_setup(args.model, data_dir=args.data_dir)
    except SetupError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
