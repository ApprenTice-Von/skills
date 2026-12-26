from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, MutableMapping

from scripts.dependency_policy import (
    BASE_IMPORTS,
    COHERE_IMPORTS,
    PYTORCH_PROBE,
    TORCH_IMPORTS,
    parse_pytorch_probe,
    supports_cohere,
)
from scripts.import_compat import probe_statement
from scripts.process_logging import (
    SetupError,
    configure_file_logging,
    create_timestamped_log_path,
    filesystem_cli,
    get_logger,
    run_logged,
)
from scripts.runtime_paths import RuntimePaths, add_data_dir_argument

PYTHON_VERSION = (3, 12)


@dataclass(frozen=True)
class SetupPaths:
    root: Path
    cache_dir: Path
    logs_dir: Path
    uv_cache_dir: Path
    results_dir: Path
    models_dir: Path
    venv_dir: Path
    venv_python: Path

    @classmethod
    def from_root(cls, root: Path, data_dir: Path | None = None) -> SetupPaths:
        root = root.resolve()
        runtime = RuntimePaths.resolve(data_dir, root=root)
        cache_dir = runtime.data_dir / ".cache"
        venv_dir = root / ".venv"
        return cls(
            root=root,
            cache_dir=cache_dir,
            logs_dir=cache_dir / "logs",
            uv_cache_dir=cache_dir / "uv",
            results_dir=runtime.results_dir,
            models_dir=root / "models",
            venv_dir=venv_dir,
            venv_python=venv_dir / "Scripts" / "python.exe",
        )


def configure_environment(paths: SetupPaths, environ: MutableMapping[str, str]) -> None:
    environ.setdefault("UV_CACHE_DIR", str(paths.uv_cache_dir))


def assert_python_312(version: tuple[int, int, int], context: str) -> None:
    if version[:2] != PYTHON_VERSION:
        version_text = ".".join(str(part) for part in version)
        raise SetupError(
            f"{context} uses Python {version_text}; this setup requires Python 3.12."
        )


def read_python_version(
    python: Path, *, logger: logging.Logger, log_path: Path
) -> tuple[int, int, int]:
    result = run_logged(
        [python, "-c", "import sys; print('.'.join(map(str, sys.version_info[:3])))"],
        f"Check Python version for {python}",
        logger=logger,
        log_path=log_path,
    )
    try:
        major, minor, patch = (result.stdout or "").strip().splitlines()[-1].split(".")
        return int(major), int(minor), int(patch)
    except (IndexError, ValueError) as exc:
        raise SetupError(f"Unable to read Python version from {python}.") from exc


def verify_core_imports(
    python: Path, *, logger: logging.Logger, log_path: Path, env: Mapping[str, str]
) -> None:
    statement = "; ".join(
        f"import {module}" for module in BASE_IMPORTS + TORCH_IMPORTS + COHERE_IMPORTS
    )
    statement += (
        "; from scripts.dependency_policy import verify_contract; verify_contract()"
    )
    run_logged(
        [python, "-c", statement],
        "Verify core imports",
        logger=logger,
        log_path=log_path,
        env=env,
    )


def verify_cpu_pytorch_build(
    python: Path, *, logger: logging.Logger, log_path: Path, env: Mapping[str, str]
) -> None:
    result = run_logged(
        [python, "-c", PYTORCH_PROBE],
        "Verify CPU PyTorch build",
        logger=logger,
        log_path=log_path,
        env=env,
    )
    try:
        probe = parse_pytorch_probe(result.stdout or "")
    except ValueError as exc:
        raise SetupError("Unable to inspect the installed PyTorch build.") from exc
    if probe["cuda_build"] is not None:
        raise SetupError(
            "Default setup requires the CPU PyTorch build, but found "
            f"torch {probe['version']} with CUDA {probe['cuda_build']}. "
            r"Run uv sync --python 3.12 --no-dev --extra cpu."
        )


def verify_cuda_environment(
    python: Path, *, logger: logging.Logger, log_path: Path
) -> None:
    imports = TORCH_IMPORTS + COHERE_IMPORTS
    try:
        run_logged(
            [python, "-c", probe_statement(imports)],
            "Verify Cohere imports",
            logger=logger,
            log_path=log_path,
            env=os.environ,
        )
    except SetupError as exc:
        raise SetupError(
            f"Cohere import verification failed: {exc}. Inspect the full log; "
            "only repair missing required dependencies with "
            r"uv sync --python 3.12 --no-dev --extra cuda "
            "before installing Cohere models."
        ) from exc
    result = run_logged(
        [python, "-c", PYTORCH_PROBE],
        "Verify Cohere CUDA environment",
        logger=logger,
        log_path=log_path,
        env=os.environ,
    )
    try:
        probe = parse_pytorch_probe(result.stdout or "")
    except ValueError as exc:
        raise SetupError("Unable to inspect the installed PyTorch build.") from exc
    if probe["cuda_build"] is None:
        raise SetupError(
            "Cohere requires a CUDA-enabled PyTorch build. Run "
            r"uv sync --python 3.12 --no-dev --extra cuda."
        )
    if not supports_cohere(probe):
        raise SetupError(
            "Cohere requires an available CUDA GPU with BF16 support and compatible driver; "
            f"the installed PyTorch build targets CUDA {probe['cuda_build']}."
        )


def _step(logger: logging.Logger, current: int, total: int, message: str) -> None:
    text = f"[{current}/{total}] {message}"
    logger.info("%s", text)
    print(text)


def run_setup(
    root: Path | None = None, *, data_dir: Path | None = None, environment: str = "cpu"
) -> Path:
    if environment not in {"cpu", "cuda"}:
        raise SetupError(f"Unsupported setup environment: {environment}")
    root = root or Path(__file__).resolve().parents[2]
    paths = SetupPaths.from_root(root, data_dir)
    log_path = create_timestamped_log_path(paths.logs_dir, "setup")
    logger = get_logger("setup")
    launcher_python = Path(sys.executable).resolve()
    venv_python = paths.venv_python
    with configure_file_logging(log_path) as active_log:
        print(f"Full log: {active_log}")
        try:
            configure_environment(paths, os.environ)
            _step(logger, 1, 3, "Verify setup Python 3.12")
            assert_python_312(
                read_python_version(
                    launcher_python, logger=logger, log_path=active_log
                ),
                "Setup launcher",
            )

            _step(logger, 2, 3, f"Sync {environment} dependencies")
            run_logged(
                ["uv", "sync", "--python", "3.12", "--no-dev", "--extra", environment],
                f"Sync {environment} dependencies",
                logger=logger,
                log_path=active_log,
                env=os.environ,
                cwd=root,
            )
            assert_python_312(
                read_python_version(venv_python, logger=logger, log_path=active_log),
                "Existing .venv",
            )

            _step(logger, 3, 3, "Verify core imports and PyTorch build")
            verify_core_imports(
                venv_python, logger=logger, log_path=active_log, env=os.environ
            )
            if environment == "cpu":
                verify_cpu_pytorch_build(
                    venv_python, logger=logger, log_path=active_log, env=os.environ
                )
            else:
                verify_cuda_environment(venv_python, logger=logger, log_path=active_log)
            print("Setup completed.")
            return active_log
        except Exception as exc:
            if not isinstance(exc, SetupError):
                raise SetupError(f"Setup failed. See {active_log}") from exc
            raise


@filesystem_cli
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set up the Skill environment.")
    add_data_dir_argument(parser)
    parser.add_argument("--environment", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    try:
        run_setup(data_dir=args.data_dir, environment=args.environment)
    except SetupError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
