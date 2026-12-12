"""Starting and stopping the vLLM server the speed bar measures, and reading vLLM's model registry
(spec `model-onboarding`, "vLLM support is decided from its model registry"). Standard library only.

The command comes from the recipe (`recipe.serve_argv`). The process starts in its own session and
writes to a log created owner-only, as a new file. Stopping it: for a docker recipe, `docker stop`
on the launch's container first (killing the docker client alone would leave the container
running); then SIGINT to the process group, SIGTERM, SIGKILL, each after a grace period; then
`remove_container`, which removes the container and confirms it is gone. Every container the harness
starts (server and registry read) has a name made for it, so this works for both.

The processes that belong to a launch (`launch_processes`) are the command's process tree and the
tree under any process whose arguments hold the launch's served name: `vllm serve`, whose child is
the engine that holds the GPU, even inside a container, where it isn't under the command's tree.
"""
from __future__ import annotations

import http.client
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import recipe as recipe_mod

REGISTRY_CODE = ("import json, vllm\n"
                 "from vllm import ModelRegistry\n"
                 "print('SPARKFORGE-REGISTRY ' + json.dumps({'version': vllm.__version__, "
                 "'archs': sorted(ModelRegistry.get_supported_archs())}))\n")


class Failure(Exception):
    """A failure with a `summary` this code wrote (safe where agents can read it) and a `detail` that
    may quote a log or a server's answer (judge-only)."""

    def __init__(self, summary: str, detail: str = ""):
        super().__init__(summary + (f": {detail}" if detail else ""))
        self.summary, self.detail = summary, detail


class RegistryError(Failure):
    """vLLM's registry couldn't be read, so support can't be decided."""


def remove_container(name: str, env: dict | None = None, timeout_s: float = 60, docker: str = "docker") -> bool:
    """Removes the container `name` (`docker rm -f`, with the client `docker`) and returns True once
    `docker ps -a` no longer lists it; False when it is still there or docker can't say."""
    try:
        subprocess.run([docker, "rm", "-f", name], capture_output=True, timeout=timeout_s, env=env)
        p = subprocess.run([docker, "ps", "-aq", "--filter", f"name=^/{name}$"], capture_output=True, text=True,
                           timeout=timeout_s, env=env)
    except (OSError, subprocess.SubprocessError):
        return False
    return p.returncode == 0 and not p.stdout.strip()


def _left(name: str, leftovers: list | None) -> None:
    print(f"warning: the container {name} is still there after the harness removed it; remove it with "
          f"`docker rm -f {name}`", file=sys.stderr)
    if leftovers is not None:
        leftovers.append(name)


def registry(r: recipe_mod.Recipe, timeout_s: float = 900, env: dict | None = None,
             leftovers: list | None = None) -> dict:
    """{"version", "archs"} from the vLLM the recipe runs; `env` is the base environment (default: this
    process's). A docker read runs in a container named for it, removed afterwards even on a timeout;
    one that survives is appended to `leftovers`."""
    name = f"sparkforge-registry-{secrets.token_hex(4)}" if r.runner == "docker" else None
    argv = recipe_mod.host_argv(r, recipe_mod.python_argv(r, REGISTRY_CODE, name), env)
    full_env = recipe_mod.environment(r, env)
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, env=full_env)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise RegistryError("couldn't run the recipe's Python to read vLLM's model registry", f"{argv[0]!r}: {e}") from e
    finally:
        if name and not remove_container(name, full_env, docker=argv[0]):
            _left(name, leftovers)
    lines = [line for line in p.stdout.splitlines() if line.startswith("SPARKFORGE-REGISTRY ")]
    if p.returncode != 0 or not lines:
        tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["no output"]
        raise RegistryError(f"reading vLLM's model registry failed (exit {p.returncode})", tail[0][:300])
    try:
        reg = json.loads(lines[-1].split(" ", 1)[1])
    except ValueError as e:
        raise RegistryError("vLLM's registry listing isn't JSON", str(e)) from e
    if not isinstance(reg, dict) or not isinstance(reg.get("archs"), list) or \
            not all(isinstance(a, str) for a in reg["archs"]):
        raise RegistryError("vLLM's registry listing has no list of architectures")
    return reg


class ServerFailed(Failure):
    """The server exited, or never became healthy, before it could be measured."""


def free_port() -> int:
    """A TCP port nothing listens on at 127.0.0.1 now, chosen by the kernel; each launch takes a new one."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def launch_processes(root: int, name: str) -> set[int]:
    """`root` and every process with an argument that is `name` or ends in `=name`, with every process
    under them, from `ps -A -ww -o pid= -o ppid= -o args=` (other containers' processes appear by host
    PID). Empty when `ps` fails."""
    try:
        r = subprocess.run(["ps", "-A", "-ww", "-o", "pid=", "-o", "ppid=", "-o", "args="], capture_output=True,
                           text=True, timeout=30)
    except (OSError, subprocess.SubprocessError, ValueError):
        return set()
    children: dict[int, list[int]] = {}
    todo = [root]
    for line in r.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        pid, ppid = int(parts[0]), int(parts[1])
        children.setdefault(ppid, []).append(pid)
        if len(parts) == 3 and any(w == name or w.endswith("=" + name) for w in parts[2].split()):
            todo.append(pid)
    out = set()
    while todo:
        p = todo.pop()
        if p not in out:
            out.add(p)
            todo.extend(children.get(p, []))
    return out


def http_get(port: int, path: str, timeout: float = 10) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


class Server:
    """One vLLM server: `start` waits until /health answers 200, `stop` ends it. `container` is the
    docker container's name for a docker recipe."""

    def __init__(self, argv: list[str], port: int, log: Path, env: dict | None = None, container: str | None = None,
                 leftovers: list | None = None):
        # With a container, argv[0] is the host's docker client (recipe.host_argv), which also stops and
        # removes it.
        self.argv, self.port, self.log, self.env, self.container = argv, port, Path(log), env, container
        self.leftovers = leftovers  # a container `stop` couldn't confirm gone is appended here
        self.proc: subprocess.Popen | None = None

    def log_tail(self, n: int = 8) -> str:
        try:
            lines = self.log.read_text(errors="replace").strip().splitlines()
        except OSError:
            return ""
        return " | ".join(line.strip()[:200] for line in lines[-n:])

    def start(self, timeout_s: float = 3600, poll_s: float = 2, clock=time.monotonic, sleep=time.sleep) -> None:
        fd = os.open(self.log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            try:
                self.proc = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL, stdout=fd, stderr=subprocess.STDOUT,
                                             start_new_session=True, env=self.env)
            except OSError as e:
                raise ServerFailed("couldn't start the vLLM command", f"{self.argv[0]!r}: {e}") from e
        finally:
            os.close(fd)
        start = clock()
        while True:
            rc = self.proc.poll()
            if rc is not None:
                raise ServerFailed(f"vLLM exited with status {rc} before it was healthy", self.log_tail())
            try:
                status, _ = http_get(self.port, "/health", timeout=5)
                if status == 200:
                    return
            except (OSError, http.client.HTTPException):
                pass
            if clock() - start > timeout_s:
                self.stop()
                raise ServerFailed(f"vLLM wasn't healthy after {timeout_s:.0f} s", self.log_tail())
            sleep(poll_s)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def wait(self, timeout_s: float) -> int | None:
        """Waits for the command to end by itself; its exit status, or None if it is still running
        after `timeout_s` (or was never started)."""
        if self.proc is None:
            return None
        try:
            return self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return None

    def stop(self, grace_s: float = 90) -> int | None:
        """Ends the server; returns the command's exit status, or None if nothing was started. The
        container is removed even then: a signal can land after the docker client started and before
        its handle was kept.

        A signal (or Ctrl-C) that lands while this waits doesn't cut the cleanup short: it is held, the
        remaining steps run (the signals to the process group, the forced removal and the check that the
        container is gone), and then it is raised."""
        held: list[BaseException] = []
        if self.proc is None:
            self._remove(held)
        else:
            if self.container:
                try:
                    subprocess.run([self.argv[0], "stop", "-t", str(int(grace_s)), self.container],
                                   capture_output=True, timeout=grace_s + 30, env=self.env)
                except (OSError, subprocess.SubprocessError):
                    pass  # the signals below still end the client; the container has --rm
                except BaseException as e:
                    held.append(e)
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
                except BaseException as e:  # interrupted while waiting: go on to the next, harder signal
                    held.append(e)
            try:  # children that outlived the leader (an engine core) get the same
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self._remove(held)
        if held:
            raise held[0]
        return None if self.proc is None else self.proc.poll()

    def _remove(self, held: list[BaseException]) -> None:
        """Removes the container, if there is one, and records it as left over unless it is shown gone.
        An interrupt during the removal is held and the removal tried once more."""
        if not self.container:
            return
        gone = False
        for _ in range(2):
            try:
                gone = remove_container(self.container, self.env, docker=self.argv[0])
                break
            except BaseException as e:
                held.append(e)
        if not gone:
            _left(self.container, self.leftovers)
