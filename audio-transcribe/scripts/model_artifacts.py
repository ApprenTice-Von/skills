from pathlib import Path
from typing import Sequence


def model_has_required_files(model_dir: Path, filenames: Sequence[str]) -> bool:
    return model_dir.is_dir() and all(
        _nonempty_file(model_dir / filename) for filename in filenames
    )


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False
