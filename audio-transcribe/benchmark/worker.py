from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any, TextIO

from benchmark import PROVIDERS, ROOT, execution_overrides
from benchmark.cohere import Cohere
from benchmark.report import run_id

PROTOCOL_PREFIX = "@@benchmark-worker@@"
WORKER_START_TIMEOUT_SECONDS = 30.0
MIN_REQUEST_TIMEOUT_SECONDS = 300.0
REQUEST_TIMEOUT_RTF = 5.0


def wav_sample_count(path: Path) -> int:
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getframerate() != 16_000:
            raise ValueError(f"Benchmark sample must be mono 16 kHz PCM WAV: {path}")
        return stream.getnframes()


def wav_duration(path: Path) -> float:
    return wav_sample_count(path) / 16_000


class WorkerSession:
    def __init__(self, provider: str) -> None:
        self.provider = provider
        self._protocol_failed = False
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "benchmark.worker",
                "--persistent-provider",
                provider,
            ],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        if self.process.stdout is None:
            raise RuntimeError("Benchmark worker stdout is unavailable")
        self._messages: queue.Queue[dict[str, Any] | Exception] = queue.Queue()
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        try:
            message = self._read_protocol_message(WORKER_START_TIMEOUT_SECONDS)
            self.session_id = str(message["session_id"])
        except (KeyError, OSError, TimeoutError, TypeError, ValueError) as exc:
            self.close()
            raise RuntimeError("Benchmark worker failed to start") from exc

    @property
    def alive(self) -> bool:
        return not self._protocol_failed and self.process.poll() is None

    def _read_stdout(self) -> None:
        if self.process.stdout is None:
            self._messages.put(BrokenPipeError("worker stdout is unavailable"))
            return
        try:
            for line in self.process.stdout:
                if line.startswith(PROTOCOL_PREFIX):
                    candidate = json.loads(line[len(PROTOCOL_PREFIX) :])
                    if not isinstance(candidate, dict):
                        raise ValueError("worker response is not an object")
                    self._messages.put(candidate)
                else:
                    print(line, end="", file=sys.stderr)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            self._messages.put(exc)
            return
        self._messages.put(BrokenPipeError("worker exited without a response"))

    def _read_protocol_message(self, timeout: float) -> dict[str, Any]:
        try:
            message = self._messages.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(
                f"worker did not respond within {timeout:g} seconds"
            ) from exc
        if isinstance(message, Exception):
            raise message
        return message

    def _request(
        self,
        action: str,
        run: dict[str, Any],
        sample: Path,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        duration = wav_duration(sample)
        timeout = max(MIN_REQUEST_TIMEOUT_SECONDS, duration * REQUEST_TIMEOUT_RTF)
        request = {
            "action": action,
            "run": run,
            "audio": str(sample.resolve()),
        }
        try:
            if self.process.stdin is None or self.process.stdout is None:
                raise BrokenPipeError("worker pipes are unavailable")
            self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            response = self._read_protocol_message(timeout)
        except (BrokenPipeError, OSError, TimeoutError, ValueError) as exc:
            self._protocol_failed = True
            response = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        wall_seconds = time.perf_counter() - started
        return {
            **run,
            **response,
            "run_id": run_id(run),
            "session_id": self.session_id,
            "wall_seconds": wall_seconds,
            "audio_seconds": duration,
            "rtf": wall_seconds / duration,
        }

    def ensure_warmup(self, run: dict[str, Any], sample: Path) -> dict[str, Any]:
        return self._request("warmup", {**run, "repetition": 0}, sample)

    def run(self, run: dict[str, Any], sample: Path) -> dict[str, Any]:
        return self._request("run", run, sample)

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                if self.process.stdin is not None:
                    self.process.stdin.write('{"action":"shutdown"}\n')
                    self.process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)

    def __enter__(self) -> WorkerSession:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _write_protocol(stream: TextIO, value: dict[str, Any]) -> None:
    stream.write(PROTOCOL_PREFIX + json.dumps(value, ensure_ascii=False) + "\n")
    stream.flush()


def persistent_worker(
    provider: str, input_stream: TextIO, output_stream: TextIO
) -> int:
    session_id = uuid.uuid4().hex
    model = None
    options = {}
    warmed = False
    _write_protocol(output_stream, {"session_id": session_id})
    for line in input_stream:
        try:
            request = json.loads(line)
            if request.get("action") == "shutdown":
                return 0
            run = request["run"]
            if run["provider"] != provider:
                raise ValueError("Worker request provider does not match its session")
            audio = Path(request["audio"])
            if not audio.is_file():
                raise FileNotFoundError(audio)
            if model is None:
                options = execution_overrides(run)
                model = Cohere(provider, **options)
            elif execution_overrides(run) != options:
                raise ValueError("Worker execution parameters changed within a session")
            action = request.get("action")
            result: dict[str, Any]
            if action == "warmup" and warmed:
                result = {"status": "succeeded", "already_prepared": True}
            elif action == "warmup":
                print("预热中…", end="  ", file=sys.stderr, flush=True)
                model.prepare()
                result = model.transcribe(audio)
                warmed = True
                result["already_prepared"] = False
                print("预热完成  ", end="", file=sys.stderr, flush=True)
            elif action == "run":
                if not warmed:
                    raise RuntimeError("Benchmark model configuration was not warmed")
                result = model.transcribe(audio)
            else:
                raise ValueError("Unknown benchmark worker action")
            result["model_configuration"] = model.config
        except Exception as exc:
            result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        result["session_id"] = session_id
        _write_protocol(output_stream, result)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a persistent benchmark worker.")
    parser.add_argument("--persistent-provider", choices=PROVIDERS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.persistent_provider is None:
        return 0
    return persistent_worker(args.persistent_provider, sys.stdin, sys.stdout)


if __name__ == "__main__":
    raise SystemExit(main())
