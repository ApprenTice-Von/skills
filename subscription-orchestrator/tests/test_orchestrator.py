"""Unit tests for subscription-orchestrator probe and runner script."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts import orchestrator as orch


def test_find_executable_uses_localappdata_fallback_for_agy(tmp_path: Path) -> None:
    agy_exe = tmp_path / "agy" / "bin" / "agy.exe"
    agy_exe.parent.mkdir(parents=True)
    agy_exe.write_bytes(b"")

    found = orch.find_executable(
        "agy",
        env={"LOCALAPPDATA": str(tmp_path)},
        which=lambda _name: None,
        home=tmp_path / "home",
    )
    assert found == agy_exe


def test_find_executable_respects_env_path_without_leaking_host_path(tmp_path: Path) -> None:
    bin_dir = tmp_path / "custom-bin"
    bin_dir.mkdir()
    fake_codex = bin_dir / "codex.exe"
    fake_codex.write_bytes(b"")

    found = orch.find_executable(
        "codex",
        env={"PATH": str(bin_dir), "PATHEXT": ".EXE"},
        home=tmp_path / "empty-home",
    )
    assert found == fake_codex

    # Custom env without PATH does not fall back to host os.environ["PATH"]
    not_found = orch.find_executable(
        "codex",
        env={},
        home=tmp_path / "empty-home",
    )
    assert not_found is None


def test_find_executable_prefers_env_override_and_errors_on_missing_override(
    tmp_path: Path,
) -> None:
    custom = tmp_path / "custom-codex.exe"
    custom.write_bytes(b"")

    found = orch.find_executable(
        "codex",
        env={"ORCHESTRATOR_CODEX_BIN": str(custom)},
        which=lambda _name: "/usr/bin/codex",
        home=tmp_path,
    )
    assert found == custom

    missing = tmp_path / "does-not-exist.exe"
    with pytest.raises(orch.OrchestratorError, match="ORCHESTRATOR_CODEX_BIN") as exc_codex:
        orch.find_executable(
            "codex",
            env={"ORCHESTRATOR_CODEX_BIN": str(missing)},
            which=lambda _name: str(custom),
            home=tmp_path,
        )
    assert exc_codex.value.exit_code == orch.EXIT_USAGE_OR_POLICY

    with pytest.raises(orch.OrchestratorError, match="ORCHESTRATOR_AGY_BIN") as exc_agy:
        orch.find_executable(
            "agy",
            env={"ORCHESTRATOR_AGY_BIN": str(missing)},
            which=lambda _name: str(custom),
            home=tmp_path,
        )
    assert exc_agy.value.exit_code == orch.EXIT_USAGE_OR_POLICY


def test_parse_agy_models_filters_noise_and_extracts_slugs() -> None:
    sample = (
        "Fetching available models...\n"
        "gemini-4-neon-high\tGemini 4 Neon (High)\n"
        "gemini-4-neon-xhigh\tGemini 4 Neon (XHigh)\n"
        "claude-opus-5-5-high\tClaude Opus 5.5 (High)\n"
        "\n"
        "invalid line without tab\n"
    )
    parsed = orch.parse_agy_models(sample)
    assert [m.slug for m in parsed] == [
        "gemini-4-neon-high",
        "gemini-4-neon-xhigh",
        "claude-opus-5-5-high",
    ]
    assert parsed[2].display_name == "Claude Opus 5.5 (High)"


def test_parse_agy_usage_extracts_pools_and_omits_epoch_zero() -> None:
    sample = (
        "Gemini Models\tWeekly Limit Remaining\t64%\t2026-12-20T06:58:02Z\n"
        "Gemini Models\tFive Hour Limit Remaining\t98%\t2026-12-17T18:40:56Z\n"
        "Claude and GPT models\tWeekly Limit Remaining\t75%\t2026-12-20T06:18:42Z\n"
        "Claude and GPT models\tFive Hour Limit Remaining\t100%\t1970-01-01T00:00:00Z\n"
        "not a quota line\n"
    )
    parsed = orch.parse_agy_usage(sample)
    assert parsed == [
        orch.AgyQuotaEntry(
            pool="Gemini Models",
            window="Weekly Limit Remaining",
            remaining="64%",
            reset_at="2026-12-20T06:58:02Z",
        ),
        orch.AgyQuotaEntry(
            pool="Gemini Models",
            window="Five Hour Limit Remaining",
            remaining="98%",
            reset_at="2026-12-17T18:40:56Z",
        ),
        orch.AgyQuotaEntry(
            pool="Claude and GPT models",
            window="Weekly Limit Remaining",
            remaining="75%",
            reset_at="2026-12-20T06:18:42Z",
        ),
        orch.AgyQuotaEntry(
            pool="Claude and GPT models",
            window="Five Hour Limit Remaining",
            remaining="100%",
            reset_at=None,
        ),
    ]


def test_load_codex_models_cache_reads_supported_efforts(tmp_path: Path) -> None:
    cache_file = tmp_path / "models_cache.json"
    cache_file.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "gpt-6.3-astra",
                        "supported_reasoning_levels": [
                            {"effort": "low"},
                            {"effort": "high"},
                            {"effort": "xhigh"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = orch.load_codex_models_cache(cache_file)
    assert loaded == {"gpt-6.3-astra": ["low", "high", "xhigh"]}


def test_resolve_codex_model_aliases_and_validation() -> None:
    assert orch.resolve_codex_model("astra") == "gpt-6.3-astra"
    assert orch.resolve_codex_model("6.3-astra") == "gpt-6.3-astra"
    assert orch.resolve_codex_model("gpt-6.3-astra") == "gpt-6.3-astra"
    assert orch.resolve_codex_model("custom-codex-model") == "custom-codex-model"

    with pytest.raises(orch.OrchestratorError) as exc_info:
        orch.resolve_codex_model("   ")
    assert exc_info.value.exit_code == orch.EXIT_USAGE_OR_POLICY


def test_resolve_agy_model_profiles_and_custom_max_effort() -> None:
    assert orch.resolve_agy_model("neon", "xhigh") == ("gemini-4-neon-xhigh", False)
    assert orch.resolve_agy_model("opus", "high") == ("claude-opus-5-5-high", False)
    assert orch.resolve_agy_model("gemini-4-neon", "medium") == ("gemini-4-neon-medium", False)
    assert orch.resolve_agy_model("custom-model", "max") == ("custom-model", True)
    assert orch.resolve_agy_model("custom-model-max", "max") == ("custom-model-max", False)

    with pytest.raises(orch.OrchestratorError) as exc_info:
        orch.resolve_agy_model("opus", "xhigh")
    assert exc_info.value.exit_code == orch.EXIT_USAGE_OR_POLICY

    with pytest.raises(orch.OrchestratorError) as exc_neon_max:
        orch.resolve_agy_model("neon", "max")
    assert exc_neon_max.value.exit_code == orch.EXIT_USAGE_OR_POLICY


def test_build_agy_command_profiles_custom_effort_max_and_extra_args(tmp_path: Path) -> None:
    exe = tmp_path / "agy.exe"

    cmd, stdin_payload = orch.build_agy_command(
        exe,
        prompt="Refactor module layout",
        profile_or_model="opus",
        effort="high",
    )
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "claude-opus-5-5-high"
    assert "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "accept-edits"
    assert "--effort" not in cmd
    assert stdin_payload is None
    assert "[Orchestrator Guard]" in cmd[cmd.index("-p") + 1]

    custom_cmd, _ = orch.build_agy_command(
        exe,
        prompt="Deep analysis",
        profile_or_model="custom-model",
        effort="max",
        mode="plan",
        extra_args=["--sandbox", "--output-format", "json"],
    )
    assert custom_cmd[custom_cmd.index("--model") + 1] == "custom-model"
    assert custom_cmd[custom_cmd.index("--effort") + 1] == "max"
    assert custom_cmd[custom_cmd.index("--mode") + 1] == "plan"
    assert custom_cmd[-3:] == ["--sandbox", "--output-format", "json"]


def test_build_agy_command_routes_long_prompt_to_stdin(tmp_path: Path) -> None:
    exe = tmp_path / "agy.exe"
    huge_prompt = "x" * (orch.LONG_PROMPT_THRESHOLD + 100)
    cmd, stdin_payload = orch.build_agy_command(
        exe,
        prompt=huge_prompt,
        profile_or_model="neon",
        effort="high",
    )
    assert cmd[cmd.index("--mode") + 1] == "accept-edits"
    assert stdin_payload is not None
    assert huge_prompt in stdin_payload
    assert len(cmd[cmd.index("-p") + 1]) < 200


def test_build_codex_command_exec_review_validation_and_extra_args(tmp_path: Path) -> None:
    exe = tmp_path / "codex.exe"

    # Default sandbox=None resolves to read-only for non-review exec
    default_cmd, _ = orch.build_codex_command(exe, prompt="Inspect parser.py")
    assert default_cmd[default_cmd.index("-s") + 1] == "read-only"
    assert default_cmd[-1] == "-"

    cmd, stdin_payload = orch.build_codex_command(
        exe,
        prompt="Fix the bug in parser.py",
        effort="xhigh",
        sandbox="workspace-write",
        cwd=tmp_path,
        extra_args=["--ephemeral", "--skip-git-repo-check"],
    )
    assert cmd[:8] == [
        str(exe),
        "exec",
        "-m",
        "gpt-6.3-astra",
        "-c",
        "model_reasoning_effort=xhigh",
        "-s",
        "workspace-write",
    ]
    assert "-C" in cmd
    assert cmd[-3:] == ["--ephemeral", "--skip-git-repo-check", "-"]
    assert stdin_payload is not None and "[Orchestrator Guard]" in stdin_payload

    review_cmd, review_stdin = orch.build_codex_command(
        exe,
        prompt=None,
        review=True,
        base="main",
        cwd=tmp_path,
        extra_args=["--title", "PR Review"],
    )
    assert review_cmd[:7] == [
        str(exe),
        "exec",
        "review",
        "-m",
        "gpt-6.3-astra",
        "-c",
        "model_reasoning_effort=low",
    ]
    assert "--base" in review_cmd
    assert "-s" not in review_cmd
    assert "-C" not in review_cmd
    assert review_cmd[-2:] == ["--title", "PR Review"]
    assert review_stdin is None

    # review=True rejects explicit --sandbox, --image, and --output-schema
    with pytest.raises(orch.OrchestratorError, match="sandbox") as exc_sandbox:
        orch.build_codex_command(exe, prompt=None, review=True, sandbox="read-only")
    assert exc_sandbox.value.exit_code == orch.EXIT_USAGE_OR_POLICY

    with pytest.raises(orch.OrchestratorError, match="image") as exc_image:
        orch.build_codex_command(exe, prompt=None, review=True, images=[tmp_path / "shot.png"])
    assert exc_image.value.exit_code == orch.EXIT_USAGE_OR_POLICY

    with pytest.raises(orch.OrchestratorError, match="output-schema") as exc_schema:
        orch.build_codex_command(
            exe,
            prompt=None,
            review=True,
            extra_args=["--output-schema", str(tmp_path / "schema.json")],
        )
    assert exc_schema.value.exit_code == orch.EXIT_USAGE_OR_POLICY


def test_child_env_strips_all_billing_keys_case_insensitively() -> None:
    base = {
        "PATH": "/bin",
        "openai_api_key": "sk-test",
        "Gemini_Api_Key": "gm-test",
        "GOOGLE_API_KEY": "gg-test",
        "KEEP_ME": "ok",
    }
    assert orch.detect_billing_risk_env(base) == [
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ]

    child_env = orch.build_child_env(base)
    assert {k.lower() for k in child_env} & {k.lower() for k in orch.BILLING_ENV_KEYS} == set()
    assert child_env["KEEP_ME"] == "ok"
    assert child_env["ORCHESTRATOR_CHILD_HARNESS"] == "1"


@pytest.mark.parametrize(
    ("stderr", "stdout", "expected"),
    [
        ("Error 429: Too Many Requests", "", True),
        ("HTTP/1.1 429 Too Many Requests", "", True),
        ("API status_code=429", "", True),
        ("429 Too Many Requests", "", True),
        ("You have reached your usage limit. Try again later.", "", True),
        ("RESOURCE_EXHAUSTED: quota exceeded for model", "", True),
        ("insufficient_quota: You exceeded your current quota", "", True),
        ("Rate limit reached for gpt-6.3-astra", "", True),
        ("Error: rate limit exceeded", "", True),
        ("Your weekly quota has been exhausted", "", True),
        ("Your AI credits are exhausted", "", True),
        ("", "Error 429: quota exceeded for gemini-4-neon-high", True),
        # False positives that must NOT trigger quota classification
        ("SyntaxError: unexpected indent at line 429", "", False),
        ("Processed 429 records before failing", "", False),
        ("def handle_rate_limit(req): pass", "", False),
        ("# check usage_limit and rate limit configuration", "", False),
        ('const msg = "quota exceeded";', "", False),
        ("# handle quota exceeded in middleware", "", False),
        (
            "Build failed at step 3",
            "Error 429: Too Many Requests\n" + "\n".join(f"log line {i}" for i in range(35)),
            False,
        ),
    ],
)
def test_classify_quota_error(stderr: str, stdout: str, expected: bool) -> None:
    assert (orch.classify_quota_error(stderr, stdout=stdout) is not None) is expected


def test_probe_codex_and_agy_strip_all_billing_keys_and_parse_output(tmp_path: Path) -> None:
    codex_exe = tmp_path / "Programs" / "OpenAI" / "Codex" / "bin" / "codex.exe"
    codex_exe.parent.mkdir(parents=True)
    codex_exe.write_bytes(b"")

    agy_exe = tmp_path / "agy" / "bin" / "agy.exe"
    agy_exe.parent.mkdir(parents=True)
    agy_exe.write_bytes(b"")

    codex_home = tmp_path / ".codex"
    codex_home.mkdir()
    (codex_home / "models_cache.json").write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "gpt-6.3-astra",
                        "supported_reasoning_levels": [
                            {"effort": "low"},
                            {"effort": "high"},
                            {"effort": "xhigh"},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    env = {
        "LOCALAPPDATA": str(tmp_path),
        "CODEX_HOME": str(codex_home),
        "OPENAI_API_KEY": "sk-secret",
        "gemini_api_key": "gm-secret",
        "Google_Api_Key": "gg-secret",
    }
    captured_probe_envs: list[dict[str, str]] = []

    def codex_runner(cmd: object, _timeout: int, run_env: object) -> tuple[int, str, str]:
        args = list(cmd) if isinstance(cmd, (list, tuple)) else []
        if isinstance(run_env, dict):
            captured_probe_envs.append(run_env)
        if "--version" in args:
            return (0, "codex-cli 0.178.0", "")
        return (0, "Logged in using ChatGPT", "")

    def agy_runner(cmd: object, _timeout: int, run_env: object) -> tuple[int, str, str]:
        args = list(cmd) if isinstance(cmd, (list, tuple)) else []
        if isinstance(run_env, dict):
            captured_probe_envs.append(run_env)
        if "--version" in args:
            return (0, "1.5.22", "")
        if "usage" in args:
            return (
                0,
                (
                    "Gemini Models\tWeekly Limit Remaining\t64%\t2026-12-20T06:58:02Z\n"
                    "Claude and GPT models\tFive Hour Limit Remaining\t100%\t1970-01-01T00:00:00Z\n"
                ),
                "",
            )
        return (
            0,
            (
                "Fetching available models...\n"
                "gemini-4-neon-high\tGemini 4 Neon (High)\n"
                "claude-opus-5-5-high\tClaude Opus 5.5 (High)\n"
            ),
            "",
        )

    codex_probe = orch.probe_codex(env=env, home=tmp_path, runner=codex_runner)
    agy_probe = orch.probe_agy(env=env, home=tmp_path, runner=agy_runner)

    assert len(captured_probe_envs) >= 2
    for seen_env in captured_probe_envs:
        assert {k.lower() for k in seen_env} & {k.lower() for k in orch.BILLING_ENV_KEYS} == set()

    assert codex_probe.status == "ready"
    assert codex_probe.target_models == {
        "gpt-6.3-astra": ["low", "high", "xhigh"],
    }
    assert codex_probe.notes == []
    assert agy_probe.status == "ready"
    assert agy_probe.target_models == {
        "neon": ["gemini-4-neon-high"],
        "opus": ["claude-opus-5-5-high"],
    }
    assert len(agy_probe.quota) == 2

    rendered = orch.format_probe_text(
        orch.ProbeReport(
            codex=codex_probe,
            agy=agy_probe,
            billing_risk_env=orch.detect_billing_risk_env(env),
            nested_child_env=False,
        )
    )
    assert "Gemini Models: Weekly Limit Remaining 64% (resets 2026-12-20T06:58:02Z)" in rendered
    assert "Claude and GPT models: Five Hour Limit Remaining 100%" in rendered
    assert "OPENAI_API_KEY, GEMINI_API_KEY, GOOGLE_API_KEY" in rendered


def test_main_delegation_billing_stripping_quota_and_cli_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_agy = tmp_path / "agy.exe"
    fake_agy.write_bytes(b"")
    fake_codex = tmp_path / "codex.exe"
    fake_codex.write_bytes(b"")
    monkeypatch.setenv("ORCHESTRATOR_AGY_BIN", str(fake_agy))
    monkeypatch.setenv("ORCHESTRATOR_CODEX_BIN", str(fake_codex))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    monkeypatch.setenv("GOOGLE_API_KEY", "gg-test")
    monkeypatch.delenv("ORCHESTRATOR_CHILD_HARNESS", raising=False)

    # Dry-run succeeds with -- <extra_args> and custom effort max
    rc_dry = orch.main(
        [
            "run-agy",
            "--profile",
            "custom-model",
            "--effort",
            "max",
            "--mode",
            "accept-edits",
            "--prompt",
            "edit",
            "--dry-run",
            "--",
            "--sandbox",
        ]
    )
    assert rc_dry == orch.EXIT_OK

    # CLI rejects --review + explicit --sandbox and --review + --image
    assert (
        orch.main(["run-codex", "--review", "--sandbox", "read-only"]) == orch.EXIT_USAGE_OR_POLICY
    )
    assert (
        orch.main(["run-codex", "--review", "--image", str(tmp_path / "a.png")])
        == orch.EXIT_USAGE_OR_POLICY
    )
    # Stray positional args without `--` are rejected
    assert orch.main(["run-agy", "--prompt", "hi", "unexpected-arg"]) == orch.EXIT_USAGE_OR_POLICY

    # Recursive child harness blocked
    monkeypatch.setenv("ORCHESTRATOR_CHILD_HARNESS", "1")
    rc_recursive = orch.main(["run-agy", "--profile", "neon", "--prompt", "implement feature"])
    assert rc_recursive == orch.EXIT_USAGE_OR_POLICY
    monkeypatch.delenv("ORCHESTRATOR_CHILD_HARNESS")

    # Verify all 3 delegated commands strip all 3 billing keys and exit 0 ignores quota text
    seen_envs: list[dict[str, str]] = []

    def fake_run_ok(*_args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        env = kwargs.get("env")
        assert isinstance(env, dict)
        seen_envs.append(env)
        return subprocess.CompletedProcess(
            args=["tool"],
            returncode=0,
            stdout="Documenting Error 429: Too Many Requests and quota exceeded\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run_ok)
    assert orch.main(["run-codex", "--prompt", "explain 429"]) == orch.EXIT_OK
    assert (
        orch.main(
            [
                "codex-imagegen",
                "--prompt",
                "flat emblem",
                "--output",
                str(tmp_path / "out.png"),
            ]
        )
        == orch.EXIT_OK
    )
    assert orch.main(["run-agy", "--profile", "neon", "--prompt", "explain 429"]) == orch.EXIT_OK
    assert len(seen_envs) == 3
    for env in seen_envs:
        assert {k.lower() for k in env} & {k.lower() for k in orch.BILLING_ENV_KEYS} == set()
        assert env["ORCHESTRATOR_CHILD_HARNESS"] == "1"

    # Non-zero exit with quota error in stderr maps to EXIT_QUOTA_EXHAUSTED (3)
    def fake_run_quota_stderr(
        *_args: object, **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[str(fake_agy)],
            returncode=1,
            stdout="",
            stderr="Error 429: quota exceeded for gemini-4-neon-high",
        )

    monkeypatch.setattr(subprocess, "run", fake_run_quota_stderr)
    assert (
        orch.main(["run-agy", "--profile", "neon", "--prompt", "implement feature"])
        == orch.EXIT_QUOTA_EXHAUSTED
    )

    # Non-zero exit with quota error only in stdout tail still maps to EXIT_QUOTA_EXHAUSTED (3)
    def fake_run_quota_stdout(
        *_args: object, **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[str(fake_agy)],
            returncode=1,
            stdout="progress...\nRESOURCE_EXHAUSTED: quota exceeded for model\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run_quota_stdout)
    assert (
        orch.main(["run-agy", "--profile", "neon", "--prompt", "implement feature"])
        == orch.EXIT_QUOTA_EXHAUSTED
    )


@pytest.mark.parametrize(
    ("partial_out", "partial_err"),
    [
        (b"partial stdout bytes\n", b"partial stderr bytes\n"),
        ("partial stdout str\n", "partial stderr str\n"),
        (None, None),
        (b"x" * 2500, b"y" * 2500),
    ],
)
def test_timeout_expired_handles_bytes_str_none_and_truncates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    partial_out: bytes | str | None,
    partial_err: bytes | str | None,
) -> None:
    def fake_timeout(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(
            cmd=["tool"],
            timeout=5,
            output=partial_out,
            stderr=partial_err,
        )

    monkeypatch.setattr(subprocess, "run", fake_timeout)

    # Probe path (_run_capture)
    rc, out, err = orch._run_capture(["tool"], timeout=5)
    assert rc == 124
    assert "command timed out after 5s" in err
    if partial_out is None:
        assert out == ""
    elif len(partial_out) > orch.TIMEOUT_OUTPUT_MAX_CHARS:
        assert "truncated" in out
    else:
        assert "partial stdout" in out

    # Delegated path (_execute_delegated)
    monkeypatch.delenv("ORCHESTRATOR_CHILD_HARNESS", raising=False)
    capsys.readouterr()
    delegated_rc = orch._execute_delegated(
        "agy",
        ["tool"],
        stdin_payload=None,
        cwd=tmp_path,
        child_env={"ORCHESTRATOR_CHILD_HARNESS": "1"},
        timeout=5,
        dry_run=False,
    )
    captured = capsys.readouterr()
    assert delegated_rc == orch.EXIT_EXEC_ERROR
    assert "agy timed out after 5s" in captured.err
    if partial_out is not None and len(partial_out) > orch.TIMEOUT_OUTPUT_MAX_CHARS:
        assert "truncated" in captured.out
    if partial_err is not None and len(partial_err) > orch.TIMEOUT_OUTPUT_MAX_CHARS:
        assert "truncated" in captured.err


def test_build_codex_imagegen_command_puts_skill_first_and_enables_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = tmp_path / "codex.exe"
    exe.write_bytes(b"")
    ref = tmp_path / "ref.png"
    out = tmp_path / "out" / "cover.png"

    cmd, stdin_payload = orch.build_codex_imagegen_command(
        exe,
        prompt="Anime style mascot holding a compass",
        output=out,
        ref_images=[ref],
        size="512x512",
        cwd=tmp_path,
        extra_args=["--ephemeral"],
    )
    assert "-m" in cmd and cmd[cmd.index("-m") + 1] == "gpt-6.3-astra"
    assert "model_reasoning_effort=low" in cmd
    assert "-s" in cmd and cmd[cmd.index("-s") + 1] == "workspace-write"
    assert "-i" in cmd and cmd[cmd.index("-i") + 1] == str(ref)
    assert cmd[-2:] == ["--ephemeral", "-"]
    assert stdin_payload is not None
    assert stdin_payload.startswith("$imagegen Anime style mascot holding a compass")
    assert str(out) in stdin_payload
    assert "512x512" in stdin_payload
    assert "[Orchestrator Guard]" in stdin_payload

    monkeypatch.setenv("ORCHESTRATOR_CODEX_BIN", str(exe))
    monkeypatch.delenv("ORCHESTRATOR_CHILD_HARNESS", raising=False)
    rc_img_dry = orch.main(
        [
            "codex-imagegen",
            "--prompt",
            "Flat geometric emblem",
            "--output",
            str(tmp_path / "emblem.png"),
            "--size",
            "512x512",
            "--dry-run",
            "--",
            "--skip-git-repo-check",
        ]
    )
    assert rc_img_dry == orch.EXIT_OK
