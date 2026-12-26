import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlsplit, urlunsplit

WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_filename(value: str, max_length: int = 120) -> str:
    value = value.strip()
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    value = re.sub(r"\s+", " ", value)
    value = value.rstrip(" .")

    if not value:
        value = "untitled"

    if value.upper() in WINDOWS_RESERVED_NAMES:
        value = f"_{value}"

    if len(value) > max_length:
        value = value[:max_length].rstrip(" .")

    return value or "untitled"


def normalize_bilibili_video_url(value: str) -> str:
    parts = urlsplit(value)
    query = parse_qs(parts.query)
    page_values = query.get("p", [])
    page = page_values[-1] if page_values else ""
    normalized_query = f"p={page}" if re.fullmatch(r"[1-9]\d*", page) else ""

    if parts.path.rstrip("/") == "/list/watchlater":
        bvid_values = query.get("bvid", [])
        if bvid_values and re.fullmatch(r"BV[0-9A-Za-z]+", bvid_values[0]):
            return urlunsplit(
                (
                    "https",
                    "www.bilibili.com",
                    f"/video/{bvid_values[0]}/",
                    normalized_query,
                    "",
                )
            )

    match = re.search(r"/video/(BV[0-9A-Za-z]+)(?:/|$)", parts.path)
    if not match:
        return value

    normalized_path = f"/video/{match.group(1)}/"
    return urlunsplit(
        (
            parts.scheme or "https",
            parts.netloc or "www.bilibili.com",
            normalized_path,
            normalized_query,
            "",
        )
    )


def write_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text_atomic(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    temporary_path = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_json_atomic(path: Path, data: Any) -> None:
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def path_to_posix(path: Path) -> str:
    # 把 Path 对象转换成使用 / 分隔的字符串路径
    return path.as_posix()


def list_media_files(path: Path) -> list[Path]:
    if not path.exists():
        return []

    ignored_suffixes = {".part", ".ytdl", ".tmp"}
    return sorted(
        (
            item
            for item in path.iterdir()
            if item.is_file() and item.suffix.lower() not in ignored_suffixes
        ),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )


def resolve_ffmpeg_binaries() -> Optional[tuple[Path, Path, Path]]:
    try:
        import ffmpeg_binaries as ffmpeg
    except ImportError:
        return None

    ffmpeg.init()
    raw_path = getattr(ffmpeg, "FFMPEG_PATH", None)
    if not raw_path:
        return None
    ffmpeg_path = Path(str(raw_path))
    bin_dir = ffmpeg_path.parent if ffmpeg_path.is_file() else ffmpeg_path
    exe_suffix = ".exe" if os.name == "nt" else ""
    return bin_dir, bin_dir / f"ffmpeg{exe_suffix}", bin_dir / f"ffprobe{exe_suffix}"


def resolve_ffmpeg_binaries_location() -> Optional[str]:
    resolved = resolve_ffmpeg_binaries()
    if resolved is None:
        return None
    bin_dir, ffmpeg_exe, ffprobe_exe = resolved
    if ffmpeg_exe.is_file() and ffprobe_exe.is_file():
        return path_to_posix(bin_dir)
    return None


def resolve_ffmpeg_location() -> Optional[str]:
    return resolve_ffmpeg_binaries_location()
