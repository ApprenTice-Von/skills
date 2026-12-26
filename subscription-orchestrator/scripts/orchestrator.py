"""Probe and cross-harness runner for ChatGPT Plus (Codex) and Google AI Pro (Antigravity)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

ToolName = Literal["codex", "agy"]
ProbeStatus = Literal["ready", "not_installed", "unauthenticated", "error"]
ProbeRunner = Callable[
    [Sequence[str], int, Mapping[str, str] | None],
    tuple[int, str, str],
]

EXIT_OK = 0
EXIT_EXEC_ERROR = 1
EXIT_USAGE_OR_POLICY = 2
EXIT_QUOTA_EXHAUSTED = 3

DEFAULT_CODEX_MODEL = "gpt-6.3-astra"
DEFAULT_CODEX_EFFORT = "low"
DEFAULT_CODEX_SANDBOX = "read-only"
CODEX_TARGET_MODELS: tuple[str, ...] = (DEFAULT_CODEX_MODEL,)
CODEX_MODEL_ALIASES: dict[str, str] = {
    "astra": DEFAULT_CODEX_MODEL,
    "6.3-astra": DEFAULT_CODEX_MODEL,
    "gpt-6.3-astra": DEFAULT_CODEX_MODEL,
}
CODEX_EFFORTS = ("low", "medium", "high", "xhigh")
NEON_EFFORTS = ("low", "medium", "high", "xhigh")
OPUS_EFFORTS = ("low", "medium", "high")
AGY_EFFORTS = ("low", "medium", "high", "xhigh", "max")
AGY_EFFORT_SUFFIXES = AGY_EFFORTS

LONG_PROMPT_THRESHOLD = 8000
QUOTA_TAIL_LINES = 25
QUOTA_TAIL_CHARS = 4000
TIMEOUT_OUTPUT_MAX_CHARS = 2000

ANTI_RECURSION_GUARD = (
    "[Orchestrator Guard] You are running as a delegated child harness. "
    "Do not invoke external agent CLIs (such as `codex` or `agy`) or recursively "
    "delegate back to another harness. Complete the requested task directly within "
    "your current workspace permissions."
)

# Tightened patterns to recognize genuine CLI/API quota or rate-limit failures
# without false positives from code, line numbers, or prose mentioning "429",
# bare "rate limit", or bare "quota exceeded".
QUOTA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:http(?:/\d(?:\.\d)?)?|status(?:[\s_-]*code)?|error|err|code)\s*[:=#]?\s*429\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b429\b[^\n]{0,30}\btoo many requests\b", re.IGNORECASE),
    re.compile(
        r"\b(?:http|status|error|err)\b[^\n]{0,40}\btoo many requests\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bresource_exhausted\b", re.IGNORECASE),
    re.compile(r"\binsufficient_quota\b", re.IGNORECASE),
    re.compile(
        r"\b(?:error|err|failed|denied|429|http|status|code)\b[^\n]{0,40}"
        r"\brate[\s_-]*limit(?:ed|[\s_-]*(?:exceeded|reached|error))?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\brate\s+limit\s+(?:exceeded|reached)\s+(?:for|on)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:error\s*:\s*)?(?:rate|usage)\s+limit\s+(?:exceeded|reached)\b",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(
        r"\b(?:you\s+(?:have\s+|'ve\s+)?(?:hit|reached|exceeded)|"
        r"(?:exceeded|reached|hit)\s+your)\s+"
        r"(?:the\s+)?(?:(?:daily|weekly|hourly|five[- ]hour|current|api|usage|message|rate)\s+){1,2}"
        r"limit\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:error|err|failed|denied|429|resource_exhausted)\b[^\n]{0,40}"
        r"\bquota[\s_-]*(?:exceeded|exhausted|reached)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:your|current|subscription|plan|model|daily|weekly|hourly)\s+quota\s+"
        r"(?:is\s+|has\s+been\s+)?(?:exceeded|exhausted|depleted|reached)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:exceeded|exhausted|reached)\s+(?:your\s+|the\s+)?"
        r"(?:current\s+|daily\s+|weekly\s+|monthly\s+)?quota\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:(?:your|account|subscription|ai)\s+credits?\s+"
        r"(?:are\s+|have\s+been\s+)?(?:exhausted|depleted)|"
        r"insufficient\s+(?:ai\s+)?credits?)\b",
        re.IGNORECASE,
    ),
)

BILLING_ENV_KEYS = ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


class OrchestratorError(Exception):
    """Error carrying a structured CLI exit code."""

    def __init__(self, message: str, exit_code: int = EXIT_USAGE_OR_POLICY) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class AgyModelInfo:
    slug: str
    display_name: str


@dataclass(frozen=True)
class AgyQuotaEntry:
    pool: str
    window: str
    remaining: str
    reset_at: str | None = None


@dataclass(frozen=True)
class HarnessProbe:
    name: str
    status: ProbeStatus
    executable: str | None
    version: str | None
    auth_summary: str | None
    target_models: dict[str, list[str]]
    notes: list[str]
    quota: list[AgyQuotaEntry] = field(default_factory=list)


@dataclass(frozen=True)
class ProbeReport:
    codex: HarnessProbe
    agy: HarnessProbe
    billing_risk_env: list[str]
    nested_child_env: bool


def _get_env_ci(env_map: Mapping[str, str], key: str) -> str | None:
    if key in env_map:
        return env_map[key]
    target = key.lower()
    for k, v in env_map.items():
        if k.lower() == target:
            return v
    return None


def find_executable(
    tool: ToolName,
    *,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] | None = None,
    home: Path | None = None,
) -> Path | None:
    """Locate `codex` or `agy`, checking explicit override, PATH, and common install paths."""
    env_map = os.environ if env is None else env
    user_home = Path.home() if home is None else home

    override_key = f"ORCHESTRATOR_{tool.upper()}_BIN"
    env_override = (_get_env_ci(env_map, override_key) or "").strip()
    if env_override:
        override_path = Path(env_override)
        if not override_path.is_file():
            raise OrchestratorError(
                f"{override_key} points to a non-existent file: {override_path}",
                EXIT_USAGE_OR_POLICY,
            )
        return override_path

    if which is None or which is shutil.which:
        path_val = _get_env_ci(env_map, "PATH")
        search_path = path_val if env is None else (path_val or "")
        found = shutil.which(tool, path=search_path)
    else:
        found = which(tool)
    if found:
        return Path(found)

    candidates: list[Path] = []
    local_app_data = _get_env_ci(env_map, "LOCALAPPDATA")
    app_data = _get_env_ci(env_map, "APPDATA")

    if tool == "agy":
        if local_app_data:
            candidates.append(Path(local_app_data) / "agy" / "bin" / "agy.exe")
        candidates.extend(
            [
                user_home / ".local" / "bin" / "agy",
                Path("/usr/local/bin/agy"),
            ]
        )
    else:
        if local_app_data:
            candidates.append(
                Path(local_app_data) / "Programs" / "OpenAI" / "Codex" / "bin" / "codex.exe"
            )
        if app_data:
            candidates.append(Path(app_data) / "npm" / "codex.cmd")
        candidates.extend(
            [
                user_home / ".local" / "bin" / "codex",
                Path("/usr/local/bin/codex"),
            ]
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def parse_agy_models(output: str) -> list[AgyModelInfo]:
    """Parse tab-separated `agy models` output into structured model entries."""
    models: list[AgyModelInfo] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("fetching "):
            continue
        if "\t" in line:
            slug, display_name = line.split("\t", 1)
            slug = slug.strip()
            display_name = display_name.strip()
            if slug and re.fullmatch(r"[a-z0-9][a-z0-9._-]*", slug):
                models.append(AgyModelInfo(slug=slug, display_name=display_name))
    return models


def parse_agy_usage(output: str) -> list[AgyQuotaEntry]:
    """Parse tab-separated `agy usage` output into structured quota entries."""
    entries: list[AgyQuotaEntry] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or "\t" not in line:
            continue
        parts = [part.strip() for part in line.split("\t")]
        if len(parts) < 3:
            continue
        pool, window, remaining = parts[0], parts[1], parts[2]
        if not (pool and window and re.fullmatch(r"\d+(?:\.\d+)?%", remaining)):
            continue
        raw_reset = parts[3] if len(parts) >= 4 and parts[3] else None
        reset_at = None if raw_reset in (None, "1970-01-01T00:00:00Z") else raw_reset
        entries.append(
            AgyQuotaEntry(
                pool=pool,
                window=window,
                remaining=remaining,
                reset_at=reset_at,
            )
        )
    return entries


def load_codex_models_cache(cache_path: Path) -> dict[str, list[str]]:
    """Read `~/.codex/models_cache.json` to extract model slugs and reasoning levels."""
    if not cache_path.is_file():
        return {}
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    models = payload.get("models")
    if not isinstance(models, list):
        return {}
    result: dict[str, list[str]] = {}
    for item in models:
        if not isinstance(item, dict):
            continue
        slug = item.get("slug")
        if not isinstance(slug, str) or not slug:
            continue
        levels_raw = item.get("supported_reasoning_levels")
        levels: list[str] = []
        if isinstance(levels_raw, list):
            for level in levels_raw:
                if isinstance(level, dict) and isinstance(level.get("effort"), str):
                    levels.append(level["effort"])
        result[slug] = levels
    return result


def detect_billing_risk_env(env: Mapping[str, str]) -> list[str]:
    """Return canonical billing API key names that are currently non-empty (case-insensitive)."""
    lower_non_empty = {k.lower() for k, v in env.items() if v.strip()}
    return [key for key in BILLING_ENV_KEYS if key.lower() in lower_non_empty]


def _tail_segment(
    text: str,
    *,
    max_lines: int = QUOTA_TAIL_LINES,
    max_chars: int = QUOTA_TAIL_CHARS,
) -> str:
    if not text:
        return ""
    tail = "\n".join(text.splitlines()[-max_lines:])
    if len(tail) > max_chars:
        tail = tail[-max_chars:]
    return tail


def _match_quota_pattern(text: str) -> str | None:
    if not text:
        return None
    for pattern in QUOTA_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


def classify_quota_error(stderr: str = "", *, stdout: str = "") -> str | None:
    """Return the matched quota/rate-limit snippet if failure output indicates exhausted quota.

    Prioritizes `stderr` (tail segment first, then full `stderr`) and falls back to the tail
    error segment of `stdout` so genuine stdout-reported quota errors are still detected without
    false positives from earlier body output.
    """
    if stderr:
        hit = _match_quota_pattern(_tail_segment(stderr)) or _match_quota_pattern(stderr)
        if hit is not None:
            return hit
    if stdout:
        return _match_quota_pattern(_tail_segment(stdout))
    return None


def build_child_env(
    base_env: Mapping[str, str],
    *,
    strip_keys: Sequence[str] = BILLING_ENV_KEYS,
) -> dict[str, str]:
    """Create a child environment with paid-API keys stripped (case-insensitively) and child marker set."""
    blocked = {key.lower() for key in strip_keys}
    env = {k: v for k, v in base_env.items() if k.lower() not in blocked}
    env["ORCHESTRATOR_CHILD_HARNESS"] = "1"
    return env


def decorate_prompt(prompt: str, *, include_guard: bool) -> str:
    """Prepend the anti-recursion guard unless disabled."""
    cleaned = prompt.strip()
    if not cleaned:
        raise OrchestratorError("Prompt must not be empty.", EXIT_USAGE_OR_POLICY)
    if not include_guard:
        return cleaned
    return f"{ANTI_RECURSION_GUARD}\n\n{cleaned}"


def resolve_codex_model(model: str) -> str:
    """Resolve a Codex shortcut alias (`astra`) or raw model slug."""
    raw = model.strip()
    if not raw:
        raise OrchestratorError("Codex model must not be empty.", EXIT_USAGE_OR_POLICY)
    return CODEX_MODEL_ALIASES.get(raw.lower(), raw)


def resolve_agy_model(profile_or_model: str, effort: str) -> tuple[str, bool]:
    """Resolve an Antigravity shortcut profile or raw model ID.

    Returns `(model_slug, pass_effort_flag)`.
    """
    key = profile_or_model.strip().lower()
    if key in {"neon", "gemini-4-neon"}:
        if effort not in NEON_EFFORTS:
            raise OrchestratorError(
                f"Gemini 4 Neon supports efforts {', '.join(NEON_EFFORTS)}; got '{effort}'.",
                EXIT_USAGE_OR_POLICY,
            )
        return (f"gemini-4-neon-{effort}", False)

    if key in {"opus", "opus-5.5", "claude-opus-5-5"}:
        if effort not in OPUS_EFFORTS:
            raise OrchestratorError(
                f"Claude Opus 5.5 supports efforts {', '.join(OPUS_EFFORTS)}; got '{effort}'.",
                EXIT_USAGE_OR_POLICY,
            )
        return (f"claude-opus-5-5-{effort}", False)

    raw = profile_or_model.strip()
    if not raw:
        raise OrchestratorError(
            "Antigravity profile/model must not be empty.", EXIT_USAGE_OR_POLICY
        )
    has_effort_suffix = any(raw.lower().endswith(f"-{tier}") for tier in AGY_EFFORT_SUFFIXES)
    return (raw, not has_effort_suffix)


def _has_cli_flag(args: Sequence[str], *flags: str) -> bool:
    for arg in args:
        if arg in flags or any(arg.startswith(f"{flag}=") for flag in flags):
            return True
    return False


def _normalize_extra_args(raw_extra: Sequence[str]) -> list[str]:
    if not raw_extra:
        return []
    if raw_extra[0] != "--":
        raise OrchestratorError(
            f"Unexpected arguments without '--' pass-through separator: {' '.join(raw_extra)}",
            EXIT_USAGE_OR_POLICY,
        )
    return list(raw_extra[1:])


def build_codex_command(
    executable: Path,
    *,
    prompt: str | None,
    model: str = DEFAULT_CODEX_MODEL,
    effort: str = DEFAULT_CODEX_EFFORT,
    sandbox: str | None = None,
    cwd: Path | None = None,
    review: bool = False,
    uncommitted: bool = False,
    base: str | None = None,
    commit: str | None = None,
    images: Sequence[Path] = (),
    include_guard: bool = True,
    extra_args: Sequence[str] = (),
) -> tuple[list[str], str | None]:
    """Construct a Codex CLI command and optional stdin payload."""
    resolved_model = resolve_codex_model(model)
    if effort not in CODEX_EFFORTS:
        raise OrchestratorError(
            f"Codex effort must be one of {', '.join(CODEX_EFFORTS)}; got '{effort}'.",
            EXIT_USAGE_OR_POLICY,
        )

    cmd: list[str] = [str(executable), "exec"]
    if review:
        if sandbox is not None or _has_cli_flag(extra_args, "-s", "--sandbox"):
            raise OrchestratorError(
                "`codex exec review` does not support `--sandbox`.",
                EXIT_USAGE_OR_POLICY,
            )
        if images or _has_cli_flag(extra_args, "-i", "--image"):
            raise OrchestratorError(
                "`codex exec review` does not support `--image`.",
                EXIT_USAGE_OR_POLICY,
            )
        if _has_cli_flag(extra_args, "--output-schema"):
            raise OrchestratorError(
                "`codex exec review` does not support `--output-schema`.",
                EXIT_USAGE_OR_POLICY,
            )
        cmd.append("review")
        cmd.extend(["-m", resolved_model, "-c", f"model_reasoning_effort={effort}"])
        if uncommitted:
            cmd.append("--uncommitted")
        if base:
            cmd.extend(["--base", base])
        if commit:
            cmd.extend(["--commit", commit])
        cmd.extend(extra_args)

        if prompt is not None and prompt.strip():
            stdin_payload = decorate_prompt(prompt, include_guard=include_guard)
            cmd.append("-")
            return (cmd, stdin_payload)

        if not (uncommitted or base or commit):
            cmd.append("--uncommitted")
        return (cmd, None)

    if uncommitted or base or commit:
        raise OrchestratorError(
            "`--uncommitted`, `--base`, and `--commit` require `--review`.",
            EXIT_USAGE_OR_POLICY,
        )
    if prompt is None:
        raise OrchestratorError("Codex exec requires a prompt.", EXIT_USAGE_OR_POLICY)

    resolved_sandbox = DEFAULT_CODEX_SANDBOX if sandbox is None else sandbox
    cmd.extend(
        ["-m", resolved_model, "-c", f"model_reasoning_effort={effort}", "-s", resolved_sandbox]
    )
    if cwd is not None:
        cmd.extend(["-C", str(cwd)])
    for image_path in images:
        cmd.extend(["-i", str(image_path)])
    cmd.extend(extra_args)
    cmd.append("-")

    stdin_payload = decorate_prompt(prompt, include_guard=include_guard)
    return (cmd, stdin_payload)


def format_imagegen_prompt(
    prompt: str,
    *,
    output: Path,
    size: str | None = None,
    ref_images: Sequence[Path] = (),
    include_guard: bool = True,
) -> str:
    """Format a Codex `$imagegen` prompt with target output path and anti-recursion guard."""
    cleaned = prompt.strip()
    if not cleaned:
        raise OrchestratorError("Image generation prompt must not be empty.", EXIT_USAGE_OR_POLICY)
    if not cleaned.startswith("$imagegen"):
        cleaned = f"$imagegen {cleaned}"

    lines = [cleaned, f"Save the generated image to: {output}"]
    if size and size.strip():
        lines.append(f"Target size / aspect ratio: {size.strip()}")
    if ref_images:
        lines.append("Use the attached reference image(s) to preserve style and consistency.")
    if include_guard:
        lines.append("")
        lines.append(ANTI_RECURSION_GUARD)
    return "\n".join(lines)


def build_codex_imagegen_command(
    executable: Path,
    *,
    prompt: str,
    output: Path,
    ref_images: Sequence[Path] = (),
    size: str | None = None,
    model: str = DEFAULT_CODEX_MODEL,
    effort: str = DEFAULT_CODEX_EFFORT,
    cwd: Path | None = None,
    include_guard: bool = True,
    extra_args: Sequence[str] = (),
) -> tuple[list[str], str | None]:
    """Construct a Codex CLI `$imagegen` command using `workspace-write`."""
    formatted_prompt = format_imagegen_prompt(
        prompt,
        output=output,
        size=size,
        ref_images=ref_images,
        include_guard=include_guard,
    )
    return build_codex_command(
        executable,
        prompt=formatted_prompt,
        model=model,
        effort=effort,
        sandbox="workspace-write",
        cwd=cwd,
        images=ref_images,
        include_guard=False,
        extra_args=extra_args,
    )


def build_agy_command(
    executable: Path,
    *,
    prompt: str,
    profile_or_model: str = "neon",
    effort: str = "high",
    mode: str = "accept-edits",
    include_guard: bool = True,
    extra_args: Sequence[str] = (),
) -> tuple[list[str], str | None]:
    """Construct an Antigravity CLI (`agy`) command."""
    model_slug, pass_effort_flag = resolve_agy_model(profile_or_model, effort)

    final_prompt = decorate_prompt(prompt, include_guard=include_guard)
    stdin_payload: str | None = None
    if len(final_prompt) > LONG_PROMPT_THRESHOLD:
        prompt_arg = "Execute the complete task instructions provided on stdin."
        stdin_payload = final_prompt
    else:
        prompt_arg = final_prompt

    cmd: list[str] = [
        str(executable),
        "-p",
        prompt_arg,
        "--model",
        model_slug,
        "--mode",
        mode,
    ]
    if pass_effort_flag:
        cmd.extend(["--effort", effort])
    cmd.extend(extra_args)
    return (cmd, stdin_payload)


def _coerce_timeout_output(
    data: str | bytes | None,
    *,
    max_chars: int = TIMEOUT_OUTPUT_MAX_CHARS,
) -> str:
    """Decode and truncate partial stdout/stderr attached to subprocess.TimeoutExpired."""
    if data is None:
        return ""
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    text = text.strip()
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"...[truncated {omitted} chars]\n{text[-max_chars:]}"


def _run_capture(
    cmd: Sequence[str],
    *,
    timeout: int = 15,
    env: Mapping[str, str] | None = None,
) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=dict(env) if env is not None else None,
            check=False,
        )
        return (completed.returncode, completed.stdout.strip(), completed.stderr.strip())
    except subprocess.TimeoutExpired as exc:
        partial_out = _coerce_timeout_output(exc.stdout)
        partial_err = _coerce_timeout_output(exc.stderr)
        timeout_note = f"command timed out after {timeout}s"
        err_msg = f"{timeout_note}: {partial_err}" if partial_err else timeout_note
        return (124, partial_out, err_msg)
    except OSError as exc:
        return (127, "", str(exc))


def _prepare_probe(
    tool: ToolName,
    *,
    env: Mapping[str, str] | None,
    home: Path | None,
    not_installed_note: str,
    runner: ProbeRunner | None,
) -> tuple[
    Mapping[str, str],
    Path,
    Path | None,
    str | None,
    list[str],
    ProbeRunner,
    HarnessProbe | None,
]:
    env_map = os.environ if env is None else env
    user_home = Path.home() if home is None else home

    def _exec(
        cmd: Sequence[str], timeout: int, run_env: Mapping[str, str] | None
    ) -> tuple[int, str, str]:
        if runner is not None:
            return runner(cmd, timeout, run_env)
        return _run_capture(cmd, timeout=timeout, env=run_env)

    exe = find_executable(tool, env=env_map, home=user_home)
    if exe is None:
        return (
            env_map,
            user_home,
            None,
            None,
            [],
            _exec,
            HarnessProbe(
                name=tool,
                status="not_installed",
                executable=None,
                version=None,
                auth_summary=None,
                target_models={},
                notes=[not_installed_note],
            ),
        )

    notes: list[str] = []
    ver_rc, ver_out, ver_err = _exec([str(exe), "--version"], 10, None)
    version = ver_out.splitlines()[0].strip() if ver_rc == 0 and ver_out else None
    if ver_rc != 0 and ver_err:
        notes.append(f"version check failed: {ver_err}")
    return (env_map, user_home, exe, version, notes, _exec, None)


def probe_codex(
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    runner: ProbeRunner | None = None,
) -> HarnessProbe:
    """Probe Codex CLI installation, ChatGPT subscription login, and cached target model."""
    env_map, user_home, exe, version, notes, _exec, missing = _prepare_probe(
        "codex",
        env=env,
        home=home,
        not_installed_note="Codex CLI not found on PATH or standard Windows/POSIX locations.",
        runner=runner,
    )
    if missing is not None or exe is None:
        assert missing is not None
        return missing

    safe_env = build_child_env(env_map)
    auth_rc, auth_out, auth_err = _exec([str(exe), "login", "status"], 10, safe_env)
    auth_text = auth_out or auth_err
    status: ProbeStatus
    if auth_rc == 0 and "chatgpt" in auth_text.lower():
        status = "ready"
    elif auth_rc == 0:
        status = "unauthenticated"
        notes.append("Codex is logged in, but not confirmed as ChatGPT subscription auth.")
    else:
        status = "unauthenticated"
        if auth_text:
            notes.append(f"login status: {auth_text}")

    codex_home = Path(_get_env_ci(env_map, "CODEX_HOME") or str(user_home / ".codex"))
    cached_models = load_codex_models_cache(codex_home / "models_cache.json")
    target_models: dict[str, list[str]] = {}
    missing_targets: list[str] = []
    for target_slug in CODEX_TARGET_MODELS:
        if target_slug in cached_models:
            target_models[target_slug] = cached_models[target_slug]
        else:
            missing_targets.append(target_slug)
    if cached_models and missing_targets:
        notes.append(
            f"{', '.join(missing_targets)} not found in local models_cache.json "
            "(cache may need a fresh Codex session to refresh)."
        )

    return HarnessProbe(
        name="codex",
        status=status,
        executable=str(exe),
        version=version,
        auth_summary=auth_text or None,
        target_models=target_models,
        notes=notes,
    )


def probe_agy(
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    skip_network: bool = False,
    runner: ProbeRunner | None = None,
) -> HarnessProbe:
    """Probe Antigravity CLI (`agy`) installation, auth, models, and live quota usage."""
    env_map, user_home, exe, version, notes, _exec, missing = _prepare_probe(
        "agy",
        env=env,
        home=home,
        not_installed_note=(
            "Antigravity CLI (`agy`) not found on PATH or standard install locations."
        ),
        runner=runner,
    )
    if missing is not None or exe is None:
        assert missing is not None
        return missing

    if skip_network:
        cli_dir = user_home / ".gemini" / "antigravity-cli"
        has_state = cli_dir.is_dir()
        return HarnessProbe(
            name="agy",
            status="ready" if has_state else "unauthenticated",
            executable=str(exe),
            version=version,
            auth_summary="local state present (--fast skipped live model/usage checks)"
            if has_state
            else "no local ~/.gemini/antigravity-cli state found",
            target_models={},
            notes=notes,
        )

    safe_env = build_child_env(env_map)
    mod_rc, mod_out, mod_err = _exec([str(exe), "models"], 20, safe_env)
    combined = "\n".join(part for part in (mod_out, mod_err) if part)
    models = parse_agy_models(combined)
    neon_slugs = [m.slug for m in models if m.slug.startswith("gemini-4-neon-")]
    opus_slugs = [m.slug for m in models if m.slug.startswith("claude-opus-5-5-")]

    target_models: dict[str, list[str]] = {}
    if neon_slugs:
        target_models["neon"] = neon_slugs
    if opus_slugs:
        target_models["opus"] = opus_slugs

    status: ProbeStatus
    if mod_rc == 0 and models:
        status = "ready"
        auth_summary = f"authenticated ({len(models)} models available)"
    elif any(token in combined.lower() for token in ("login", "auth", "sign in", "credential")):
        status = "unauthenticated"
        auth_summary = mod_err or mod_out or "authentication required"
    else:
        status = "error"
        auth_summary = mod_err or mod_out or f"agy models exited with {mod_rc}"

    if status == "ready" and not neon_slugs:
        notes.append("No gemini-4-neon-* model found in `agy models` output.")
    if status == "ready" and not opus_slugs:
        notes.append("No claude-opus-5-5-* model found in `agy models` output.")

    quota: list[AgyQuotaEntry] = []
    if status == "ready":
        usage_rc, usage_out, usage_err = _exec([str(exe), "usage"], 15, safe_env)
        if usage_rc == 0:
            quota = parse_agy_usage(usage_out)
        else:
            detail = usage_err or usage_out or f"exit {usage_rc}"
            notes.append(f"usage check unavailable: {detail}")

    return HarnessProbe(
        name="agy",
        status=status,
        executable=str(exe),
        version=version,
        auth_summary=auth_summary,
        target_models=target_models,
        notes=notes,
        quota=quota,
    )


def format_probe_text(report: ProbeReport) -> str:
    """Render a compact, Agent-readable status summary."""
    lines: list[str] = ["=== Subscription Harness Probe ==="]
    for probe in (report.codex, report.agy):
        version_part = f" ({probe.version})" if probe.version else ""
        lines.append(f"[{probe.name}] status={probe.status}{version_part}")
        if probe.executable:
            lines.append(f"  exe: {probe.executable}")
        if probe.auth_summary:
            lines.append(f"  auth: {probe.auth_summary}")
        if probe.target_models:
            summary = "; ".join(
                f"{group}=[{', '.join(values)}]" for group, values in probe.target_models.items()
            )
            lines.append(f"  target_models: {summary}")
        if probe.quota:
            grouped: dict[str, list[str]] = {}
            for entry in probe.quota:
                reset_suffix = f" (resets {entry.reset_at})" if entry.reset_at else ""
                grouped.setdefault(entry.pool, []).append(
                    f"{entry.window} {entry.remaining}{reset_suffix}"
                )
            lines.append("  quota:")
            for pool, items in grouped.items():
                lines.append(f"    {pool}: {'; '.join(items)}")
        for note in probe.notes:
            lines.append(f"  note: {note}")

    if report.billing_risk_env:
        lines.append(
            "WARN billing_risk_env: "
            + ", ".join(report.billing_risk_env)
            + " (stripped automatically by run-codex / codex-imagegen / run-agy to avoid paid API billing)"
        )
    if report.nested_child_env:
        lines.append(
            "WARN nested_child_env: ORCHESTRATOR_CHILD_HARNESS=1 detected; "
            "do not recursively delegate to another harness."
        )
    return "\n".join(lines)


def _read_prompt(
    prompt: str | None,
    prompt_file: Path | None,
    *,
    required: bool,
) -> str | None:
    if prompt is not None and prompt_file is not None:
        raise OrchestratorError("Specify either --prompt or --prompt-file, not both.")
    if prompt_file is not None:
        try:
            return prompt_file.read_text(encoding="utf-8")
        except OSError as exc:
            raise OrchestratorError(f"Failed to read prompt file: {exc}") from exc
    if prompt == "-":
        return sys.stdin.read()
    if prompt is not None:
        return prompt
    if required:
        raise OrchestratorError(
            "A prompt is required (--prompt TEXT, --prompt -, or --prompt-file PATH)."
        )
    return None


def _execute_delegated(
    tool_label: str,
    cmd: Sequence[str],
    *,
    stdin_payload: str | None,
    cwd: Path | None,
    child_env: Mapping[str, str],
    timeout: int | None,
    dry_run: bool,
) -> int:
    if dry_run:
        payload = {
            "tool": tool_label,
            "cwd": str(cwd) if cwd else None,
            "command": list(cmd),
            "stdin_bytes": len(stdin_payload.encode("utf-8")) if stdin_payload else 0,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return EXIT_OK

    if os.environ.get("ORCHESTRATOR_CHILD_HARNESS") == "1":
        raise OrchestratorError(
            "Blocked recursive harness call: ORCHESTRATOR_CHILD_HARNESS=1 is already set.",
            EXIT_USAGE_OR_POLICY,
        )

    try:
        completed = subprocess.run(
            list(cmd),
            input=stdin_payload,
            cwd=str(cwd) if cwd else None,
            env=dict(child_env),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        partial_out = _coerce_timeout_output(exc.stdout)
        partial_err = _coerce_timeout_output(exc.stderr)
        if partial_out:
            sys.stdout.write(partial_out)
            if not partial_out.endswith("\n"):
                sys.stdout.write("\n")
        print(
            f"[orchestrator] {tool_label} timed out after {timeout}s.",
            file=sys.stderr,
        )
        if partial_err:
            print(partial_err, file=sys.stderr)
        return EXIT_EXEC_ERROR
    except OSError as exc:
        print(f"[orchestrator] Failed to launch {tool_label}: {exc}", file=sys.stderr)
        return EXIT_USAGE_OR_POLICY

    if completed.stdout:
        sys.stdout.write(completed.stdout)
        if not completed.stdout.endswith("\n"):
            sys.stdout.write("\n")

    if completed.returncode != 0:
        quota_hit = classify_quota_error(completed.stderr, stdout=completed.stdout)
        if quota_hit is not None:
            print(
                f"[orchestrator] QUOTA_EXHAUSTED ({tool_label}): detected '{quota_hit}'. "
                "Stop using this harness for the remainder of the task and fall back.",
                file=sys.stderr,
            )
            if completed.stderr.strip():
                print(completed.stderr.strip(), file=sys.stderr)
            return EXIT_QUOTA_EXHAUSTED
        if completed.stderr.strip():
            print(completed.stderr.strip(), file=sys.stderr)
        return EXIT_EXEC_ERROR

    return EXIT_OK


def _add_common_delegation_args(parser: argparse.ArgumentParser, *, prompt_help: str) -> None:
    parser.add_argument("--prompt", help=prompt_help)
    parser.add_argument("--prompt-file", type=Path, help="Read prompt from a UTF-8 file.")
    parser.add_argument("--cwd", type=Path, help="Working directory for the delegated task.")
    parser.add_argument("--timeout", type=int, help="Optional subprocess timeout in seconds.")
    parser.add_argument("--no-guard", action="store_true", help="Omit anti-recursion prompt guard.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved command only.")
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Optional upstream CLI flags forwarded verbatim after `--`.",
    )


def _add_codex_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=DEFAULT_CODEX_MODEL,
        help="Codex model slug or alias ('astra' -> gpt-6.3-astra; default: gpt-6.3-astra).",
    )
    parser.add_argument(
        "--effort",
        choices=CODEX_EFFORTS,
        default=DEFAULT_CODEX_EFFORT,
        help="Reasoning effort (default: low).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.orchestrator",
        description="Probe and invoke Codex / Antigravity CLIs across subscriptions.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    probe_p = sub.add_parser(
        "probe", help="Check codex and agy availability, auth, models, and live quota."
    )
    probe_p.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    probe_p.add_argument(
        "--fast",
        action="store_true",
        help="Skip live `agy models` and `agy usage` network queries.",
    )

    codex_p = sub.add_parser("run-codex", help="Delegate a task or code review to Codex CLI.")
    _add_codex_model_args(codex_p)
    codex_p.add_argument(
        "--sandbox",
        choices=("read-only", "workspace-write", "danger-full-access"),
        default=None,
        help="Sandbox mode for `codex exec` (default: read-only; not supported with --review).",
    )
    codex_p.add_argument("--review", action="store_true", help="Run `codex exec review`.")
    codex_p.add_argument("--uncommitted", action="store_true", help="Review uncommitted changes.")
    codex_p.add_argument("--base", help="Review changes against base branch.")
    codex_p.add_argument("--commit", help="Review changes in a specific commit SHA.")
    codex_p.add_argument("--image", type=Path, action="append", default=[], help="Attach image(s).")
    _add_common_delegation_args(codex_p, prompt_help="Task prompt text, or '-' to read from stdin.")

    img_p = sub.add_parser(
        "codex-imagegen",
        help="Generate or edit local image files via Codex built-in `$imagegen` skill.",
    )
    img_p.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Target output image path (e.g. out/cover.png).",
    )
    img_p.add_argument(
        "-i",
        "--ref-image",
        type=Path,
        action="append",
        default=[],
        help="Attach reference image(s) for style consistency or editing.",
    )
    img_p.add_argument("--size", help="Optional target size or aspect hint (e.g. 512x512, 16:9).")
    _add_codex_model_args(img_p)
    _add_common_delegation_args(
        img_p, prompt_help="Image description text, or '-' to read from stdin."
    )

    agy_p = sub.add_parser("run-agy", help="Delegate a task to Antigravity CLI (`agy`).")
    agy_p.add_argument(
        "--profile",
        default="neon",
        help="Model profile ('neon' or 'opus') or an exact `agy models` slug (default: neon).",
    )
    agy_p.add_argument(
        "--effort",
        choices=AGY_EFFORTS,
        default="high",
        help="Reasoning effort (default: high; Opus 5.5 supports low|medium|high; custom slugs may use max).",
    )
    agy_p.add_argument(
        "--mode",
        choices=("plan", "accept-edits", "auto"),
        default="accept-edits",
        help="Execution mode (default: accept-edits; use 'plan' for read-only tasks).",
    )
    _add_common_delegation_args(agy_p, prompt_help="Task prompt text, or '-' to read from stdin.")
    return parser


def _require_executable(tool: ToolName) -> Path:
    exe = find_executable(tool)
    if exe is None:
        hint = (
            "Codex CLI not found. Install Codex CLI or check PATH before delegating."
            if tool == "codex"
            else "Antigravity CLI (`agy`) not found. Check PATH or %LOCALAPPDATA%\\agy\\bin."
        )
        raise OrchestratorError(hint, EXIT_USAGE_OR_POLICY)
    return exe


def _cmd_probe(args: argparse.Namespace) -> int:
    report = ProbeReport(
        codex=probe_codex(),
        agy=probe_agy(skip_network=args.fast),
        billing_risk_env=detect_billing_risk_env(os.environ),
        nested_child_env=os.environ.get("ORCHESTRATOR_CHILD_HARNESS") == "1",
    )
    if args.format == "json":
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    else:
        print(format_probe_text(report))
    any_ready = report.codex.status == "ready" or report.agy.status == "ready"
    return EXIT_OK if any_ready else EXIT_EXEC_ERROR


def _cmd_delegated(args: argparse.Namespace) -> int:
    extra_args = _normalize_extra_args(args.extra_args)
    child_env = build_child_env(os.environ)

    if args.command == "run-codex":
        exe = _require_executable("codex")
        prompt = _read_prompt(args.prompt, args.prompt_file, required=not args.review)
        cmd, stdin_payload = build_codex_command(
            exe,
            prompt=prompt,
            model=args.model,
            effort=args.effort,
            sandbox=args.sandbox,
            cwd=args.cwd,
            review=args.review,
            uncommitted=args.uncommitted,
            base=args.base,
            commit=args.commit,
            images=args.image,
            include_guard=not args.no_guard,
            extra_args=extra_args,
        )
        return _execute_delegated(
            "codex",
            cmd,
            stdin_payload=stdin_payload,
            cwd=args.cwd if args.review else None,
            child_env=child_env,
            timeout=args.timeout,
            dry_run=args.dry_run,
        )

    if args.command == "codex-imagegen":
        exe = _require_executable("codex")
        prompt = _read_prompt(args.prompt, args.prompt_file, required=True)
        assert prompt is not None
        cmd, stdin_payload = build_codex_imagegen_command(
            exe,
            prompt=prompt,
            output=args.output,
            ref_images=args.ref_image,
            size=args.size,
            model=args.model,
            effort=args.effort,
            cwd=args.cwd,
            include_guard=not args.no_guard,
            extra_args=extra_args,
        )
        return _execute_delegated(
            "codex",
            cmd,
            stdin_payload=stdin_payload,
            cwd=None,
            child_env=child_env,
            timeout=args.timeout,
            dry_run=args.dry_run,
        )

    if args.command == "run-agy":
        exe = _require_executable("agy")
        prompt = _read_prompt(args.prompt, args.prompt_file, required=True)
        assert prompt is not None
        cmd, stdin_payload = build_agy_command(
            exe,
            prompt=prompt,
            profile_or_model=args.profile,
            effort=args.effort,
            mode=args.mode,
            include_guard=not args.no_guard,
            extra_args=extra_args,
        )
        return _execute_delegated(
            "agy",
            cmd,
            stdin_payload=stdin_payload,
            cwd=args.cwd,
            child_env=child_env,
            timeout=args.timeout,
            dry_run=args.dry_run,
        )

    return EXIT_USAGE_OR_POLICY


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "probe":
            return _cmd_probe(args)
        return _cmd_delegated(args)
    except OrchestratorError as exc:
        print(f"[orchestrator] {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
