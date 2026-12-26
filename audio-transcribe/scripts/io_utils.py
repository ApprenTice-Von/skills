from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4


def create_staging_directory(parent: Path, *, prefix: str) -> Path:
    for _ in range(10):
        path = parent / f"{prefix}{uuid4().hex}"
        try:
            # Windows 继承父目录 ACL，避免 0o700 排除沙箱身份；POSIX 保持私有权限。
            path.mkdir(mode=0o777 if os.name == "nt" else 0o700)
        except FileExistsError:
            continue
        return path
    raise FileExistsError(f"cannot create a unique staging directory under {parent}")


@contextmanager
def staging_directory(parent: Path, *, prefix: str) -> Iterator[Path]:
    path = create_staging_directory(parent, prefix=prefix)
    try:
        yield path
    finally:
        shutil.rmtree(path)


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize identity input without platform- or whitespace-dependent bytes."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json_atomic(path: Path, value: Any) -> None:
    write_bytes_atomic(path, pretty_json_bytes(value) + b"\n")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)
