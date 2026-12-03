"""Starting and stopping the vLLM server the speed bar measures, and asking vLLM's model registry
whether it implements an architecture (spec `model-onboarding`, "vLLM support is decided from its
model registry"). Standard library only.

The server command is an argv template, so vLLM can run from a virtualenv, a container or a wrapper
script. Each argument has these placeholders replaced (plain text replacement, so JSON arguments
keep their braces): {checkpoint}, {port}, {served_name}, {max_model_len} and, for the profile
command, {profile}. The process starts in its own session; stopping it sends SIGINT to that whole
process group, then SIGTERM, then SIGKILL, each after a grace period. A command that starts vLLM
somewhere this group doesn't reach (`docker exec` into a running container, say) must be a wrapper
that stops vLLM itself when it gets SIGINT.

The registry is queried with a separate Python command (`--vllm-python`, for example
`["docker", "exec", "lane", "python3"]`), which must import the same vLLM the server command runs.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

DEFAULT_COMMAND = ["vllm", "serve", "{checkpoint}", "--host", "127.0.0.1", "--port", "{port}",
                   "--served-model-name", "{served_name}", "--max-model-len", "{max_model_len}",
                   "--max-num-seqs", "1", "--no-enable-prefix-caching"]
# The whole server lifetime, startup included, profiled with CUDA and NVTX traces; the profile run
# serves one warm-up and one timed sequence, so its decode is the tail of the timeline.
DEFAULT_PROFILE_COMMAND = ["nsys", "profile", "--output", "{profile}", "--force-overwrite", "true",
                           "--trace", "cuda,nvtx", "--sample", "none", "--cpuctxsw", "none", *DEFAULT_COMMAND]
SERVED_NAME = "sparkforge-speedbar"

REGISTRY_CODE = ("import json, vllm\n"
                 "from vllm import ModelRegistry\n"
                 "print('SPARKFORGE-REGISTRY ' + json.dumps({'version': vllm.__version__, "
                 "'archs': sorted(ModelRegistry.get_supported_archs())}))\n")


class RegistryError(Exception):
    """vLLM's registry couldn't be read, so support can't be decided."""


def registry(python: list[str], timeout_s: float = 900) -> dict:
    """{"version", "archs"} from the vLLM that `python` imports."""
    try:
        r = subprocess.run([*python, "-c", REGISTRY_CODE], capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.SubprocessError) as e:
        raise RegistryError(f"couldn't run {python[0]!r} to read vLLM's model registry: {e}") from e
    lines = [line for line in r.stdout.splitlines() if line.startswith("SPARKFORGE-REGISTRY ")]
    if r.returncode != 0 or not lines:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
        raise RegistryError(f"reading vLLM's model registry failed (exit {r.returncode}): {tail[0][:300]}")
    try:
        reg = json.loads(lines[-1].split(" ", 1)[1])
    except ValueError as e:
        raise RegistryError(f"vLLM's registry listing isn't JSON: {e}") from e
    if not isinstance(reg.get("archs"), list) or not all(isinstance(a, str) for a in reg["archs"]):
        raise RegistryError("vLLM's registry listing has no list of architectures")
    return reg


def fill(template: list[str], **values) -> list[str]:
    out = []
    for arg in template:
        for k, v in values.items():
            arg = arg.replace("{" + k + "}", str(v))
        out.append(arg)
    return out


class ServerFailed(Exception):
    """The server exited, or never became healthy, before it could be measured."""


def http_get(port: int, path: str, timeout: float = 10) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def http_post(port: int, path: str, timeout: float = 60) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, body=b"")
        resp = conn.getresponse()
        resp.read()
        return resp.status
    finally:
        conn.close()


def counter(port: int, name: str) -> float | None:
    """The sum of a Prometheus counter's samples on /metrics, or None when the server has none."""
    try:
        status, body = http_get(port, "/metrics")
    except (OSError, http.client.HTTPException):
        return None
    if status != 200:
        return None
    total, seen = 0.0, False
    for m in re.finditer(r"^" + re.escape(name) + r"(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", body.decode("utf-8", "replace"),
                         re.M):
        total += float(m.group(1))
        seen = True
    return total if seen else None


class Server:
    """One vLLM server process: `start` waits until /health answers 200, `stop` ends it."""

    def __init__(self, argv: list[str], port: int, log: Path, env: dict | None = None):
        self.argv, self.port, self.log, self.env = argv, port, Path(log), env
        self.proc: subprocess.Popen | None = None

    def log_tail(self, n: int = 8) -> str:
        try:
            lines = self.log.read_text(errors="replace").strip().splitlines()
        except OSError:
            return ""
        return " | ".join(line.strip()[:200] for line in lines[-n:])

    def start(self, timeout_s: float = 3600, poll_s: float = 2, clock=time.monotonic, sleep=time.sleep) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("ab") as logf:
            try:
                self.proc = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                                             start_new_session=True, env=self.env)
            except OSError as e:
                raise ServerFailed(f"couldn't start {self.argv[0]!r}: {e}") from e
        start = clock()
        while True:
            rc = self.proc.poll()
            if rc is not None:
                raise ServerFailed(f"vLLM exited with status {rc} before it was healthy: {self.log_tail()}")
            try:
                status, _ = http_get(self.port, "/health", timeout=5)
                if status == 200:
                    return
            except (OSError, http.client.HTTPException):
                pass
            if clock() - start > timeout_s:
                self.stop()
                raise ServerFailed(f"vLLM wasn't healthy after {timeout_s:.0f} s: {self.log_tail()}")
            sleep(poll_s)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, grace_s: float = 90) -> int | None:
        """Ends the process group; returns the exit status, or None if nothing was started."""
        if self.proc is None:
            return None
        for sig, wait in ((signal.SIGINT, grace_s), (signal.SIGTERM, 15), (signal.SIGKILL, 15)):
            if self.proc.poll() is not None:
                break
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                self.proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                continue
        # Children that outlived the leader (an engine core) get the same treatment.
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        return self.proc.poll()
