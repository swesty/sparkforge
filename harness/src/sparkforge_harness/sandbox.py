"""The agent sandbox: where a coding agent works (spec `model-onboarding`, "Agents have no GPU, no
credentials and no network but the proxy" and "Held-out references are visible only to the judge";
`tasks.md` 6.1). Docker; standard library only.

`create_args` describes one agent container for `docker create`, and `run` creates it, checks it,
starts it attached and removes it:

* **No network.** `--network none`: the container has only loopback. The budget proxy is reached
  through its Unix socket, bind-mounted at `/run/sparkforge/proxy.sock`, and a small forwarder
  (`FORWARDER`, run with the image's `python3` before the agent starts) listens on
  `127.0.0.1:8080` inside the container and relays each connection to that socket. So an agent's
  OpenAI client uses `OPENAI_BASE_URL=http://127.0.0.1:8080/<role>/v1`, and there is no route to
  anything else: not the internet, and not the host's own services, which a bridge network's
  gateway address would reach.
* **No GPU.** `--runtime runc` (never the NVIDIA runtime, whatever the daemon's default) with no
  `--gpus` and no device, so no `/dev/nvidia*` exists inside.
* **No credentials.** The environment is a fixed list of written-out values; nothing is copied from
  the harness's environment. `OPENAI_API_KEY` is a placeholder for clients that insist on one; the
  proxy ignores it and holds the real key. `run` reads the created container's environment back
  and removes it unstarted unless it is exactly that list: the Docker client adds proxy variables
  from its own configuration (`proxies` in `~/.docker/config.json`), which can carry a credential.
* All capabilities dropped, no privilege escalation, a read-only root filesystem, the harness
  user's uid and gid.
* **Mounts.** The agent's workspace (its copy of the incumbent tree) is the only writable one. The
  fixed-set oracle directory (`/oracle`) and the knowledge pack (`/knowledge`) are read-only. Each
  source must be an existing directory, none may contain another, and none may overlap a judge-only
  directory the caller names (the oracle's `--judge-out`, the judge's state and results), so no
  held-out file is reachable. Each is bound non-recursively (`bind-recursive=disabled`), so a host
  mount that sits inside a source directory is not carried in.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .vllm_server import remove_container

DOCKERFILE = """\
FROM ubuntu:24.04
RUN apt-get update \\
 && apt-get install -y --no-install-recommends python3 git \\
 && rm -rf /var/lib/apt/lists/*
"""

WORKSPACE = "/workspace"
ORACLE = "/oracle"
KNOWLEDGE = "/knowledge"
SOCKET = "/run/sparkforge/proxy.sock"
FORWARDER_PATH = "/run/sparkforge/forward.py"
PORT = 8080
ROLE_LABEL = "sparkforge.role=agent"
KEY_PLACEHOLDER = "the-budget-proxy-holds-the-key"

# Relays 127.0.0.1:PORT inside the container to the proxy's Unix socket, one thread pair per
# connection. Written by `write_forwarder` and mounted read-only.
FORWARDER = f'''\
import socket, sys, threading

def pipe(a, b):
    try:
        while data := a.recv(65536):
            b.sendall(data)
    except OSError:
        pass
    finally:
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

def serve(conn):
    up = socket.socket(socket.AF_UNIX)
    try:
        up.connect({SOCKET!r})
    except OSError:
        conn.close()
        return
    threading.Thread(target=pipe, args=(conn, up), daemon=True).start()
    pipe(up, conn)
    conn.close()
    up.close()

srv = socket.create_server(("127.0.0.1", {PORT}))
print("forwarding", flush=True)
while True:
    c, _ = srv.accept()
    threading.Thread(target=serve, args=(c,), daemon=True).start()
'''


class SandboxError(ValueError):
    """An agent sandbox that would break one of its boundaries."""


def image_tag() -> str:
    return "sparkforge-agent:" + hashlib.sha256(DOCKERFILE.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class Spec:
    name: str
    run_id: str
    role: str
    image: str
    workspace: Path          # writable: the agent's tree copy
    oracle: Path             # read-only: the fixed-set oracle directory (`oracle --out`)
    knowledge: Path          # read-only: the knowledge pack
    proxy_socket: Path       # the budget proxy's Unix socket
    forwarder: Path          # the forwarder script, from `write_forwarder`
    judge_only: tuple[Path, ...] = field(default=())  # directories no mount may overlap
    uid: int = field(default_factory=os.getuid)
    gid: int = field(default_factory=os.getgid)


def _token(what: str, v: str) -> None:
    ok = 0 < len(v) <= 128 and v[0].isascii() and v[0].isalnum() and all(c.isascii() and (c.isalnum() or c in "_.-") for c in v)
    if not ok:
        raise SandboxError(f"agent sandbox {what} {v!r} must be 1-128 of [A-Za-z0-9_.-], starting with a letter or digit")


def _resolve(what: str, p: Path, *, kind: str) -> Path:
    if not Path(p).is_absolute():
        raise SandboxError(f"agent sandbox {what}: {p} is not an absolute path")
    try:
        r = Path(p).resolve(strict=True)
    except OSError as e:
        raise SandboxError(f"agent sandbox {what}: {p} doesn't resolve ({e})") from e
    ok = {"dir": r.is_dir(), "file": r.is_file(), "socket": r.is_socket()}[kind]
    if not ok:
        raise SandboxError(f"agent sandbox {what}: {r} is not a {kind}")
    if any(c in str(r) for c in ',"\'\n\r'):
        raise SandboxError(f"agent sandbox {what}: {r} contains a character `docker --mount` would split or quote on")
    return r


def _overlap(a: Path, b: Path) -> bool:
    return a == b or a in b.parents or b in a.parents


def environment(role: str) -> list[tuple[str, str]]:
    """The container's whole environment, written out."""
    base = f"http://127.0.0.1:{PORT}/{role}/v1"
    return [
        ("HOME", WORKSPACE),
        ("TMPDIR", f"{WORKSPACE}/.tmp"),
        ("PATH", "/usr/local/bin:/usr/bin:/bin"),
        ("OPENAI_BASE_URL", base),
        ("OPENAI_API_BASE", base),
        ("OPENAI_API_KEY", KEY_PLACEHOLDER),
        ("SPARKFORGE_ORACLE", ORACLE),
        ("SPARKFORGE_KNOWLEDGE", KNOWLEDGE),
    ]


def create_args(spec: Spec, argv: list[str]) -> list[str]:
    """`docker create` arguments (without the client) for a container that starts the forwarder,
    waits for it to listen, then runs `argv` as the agent. Refuses, creating nothing, a spec that
    would break a boundary."""
    for what, v in (("name", spec.name), ("run id", spec.run_id), ("role", spec.role)):
        _token(what, v)
    if not spec.image or spec.image.startswith("-"):
        raise SandboxError(f"agent sandbox image {spec.image!r} is not an image name")
    if not argv:
        raise SandboxError("agent sandbox needs a command to run")
    dirs = [("workspace", _resolve("workspace", spec.workspace, kind="dir"), WORKSPACE, False),
            ("oracle", _resolve("oracle", spec.oracle, kind="dir"), ORACLE, True),
            ("knowledge", _resolve("knowledge", spec.knowledge, kind="dir"), KNOWLEDGE, True)]
    files = [("proxy socket", _resolve("proxy socket", spec.proxy_socket, kind="socket"), SOCKET, True),
             ("forwarder", _resolve("forwarder", spec.forwarder, kind="file"), FORWARDER_PATH, True)]
    mounts = dirs + files
    for i, (wa, a, _, _) in enumerate(dirs):
        for wb, b, _, _ in dirs[i + 1:]:
            if _overlap(a, b):
                raise SandboxError(f"agent sandbox {wa} ({a}) and {wb} ({b}) overlap")
    for j in spec.judge_only:
        jr = Path(j).resolve()
        for w, p, _, _ in mounts:
            if _overlap(p, jr):
                raise SandboxError(f"agent sandbox {w} ({p}) overlaps the judge-only directory {jr}")
    for w, p, _, _ in files:  # a socket or script inside the writable workspace could be replaced by the agent
        if dirs[0][1] in p.parents:
            raise SandboxError(f"agent sandbox {w} ({p}) is inside the writable workspace")
    a = ["create", "--interactive", "--name", spec.name,
         "--label", ROLE_LABEL, "--label", f"sparkforge.run={spec.run_id}", "--label", f"sparkforge.agent-role={spec.role}",
         "--runtime", "runc", "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
         "--read-only", "--user", f"{spec.uid}:{spec.gid}", "--workdir", WORKSPACE]
    for k, v in environment(spec.role):
        a += ["--env", f"{k}={v}"]
    for _, src, dst, ro in mounts:
        a += ["--mount", f"type=bind,source={src},target={dst},bind-recursive=disabled" + (",readonly" if ro else "")]
    # sh starts the forwarder, waits for its first line (it is listening), then becomes the agent.
    script = (f'mkdir -p "$TMPDIR" || exit 1; '
              f'python3 {FORWARDER_PATH} > "$TMPDIR/forward.log" 2>&1 & '
              f'for i in $(seq 200); do grep -q forwarding "$TMPDIR/forward.log" 2>/dev/null && break; sleep 0.05; done; '
              f'grep -q forwarding "$TMPDIR/forward.log" || {{ echo "sparkforge: proxy forwarder did not start" >&2; cat "$TMPDIR/forward.log" >&2; exit 1; }}; '
              f'exec "$@"')
    a += ["--entrypoint", "bash", spec.image, "-c", script, "agent", *argv]
    return a


def write_forwarder(path: Path) -> Path:
    """Writes the forwarder script (owner read-only) where the sandbox mounts it from."""
    path = Path(path)
    path.write_text(FORWARDER)
    path.chmod(0o444)
    return path


def ensure_image(docker: str = "docker") -> str:
    """The agent base image's tag, built from `DOCKERFILE` (no build context) if the daemon lacks it.
    An agent CLI image can build on it; this one is what the boundary tests run in."""
    tag = image_tag()
    have = subprocess.run([docker, "image", "inspect", tag], capture_output=True)
    if have.returncode != 0:
        b = subprocess.run([docker, "build", "--tag", tag, "-"], input=DOCKERFILE.encode(), capture_output=True)
        if b.returncode != 0:
            raise SandboxError(f"building {tag} failed: {b.stderr.decode(errors='replace').strip()[-2000:]}")
    return tag


def check_environment(spec: Spec, docker: str = "docker", env: dict | None = None) -> None:
    """The created container's environment, as Docker recorded it, must be `environment(role)` and
    nothing else. Names the extra variables, never their values."""
    p = subprocess.run([docker, "container", "inspect", "--format", "{{json .Config.Env}}", spec.name],
                       capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise SandboxError(f"docker container inspect {spec.name} failed: {p.stderr.strip()}")
    got = json.loads(p.stdout)
    want = [f"{k}={v}" for k, v in environment(spec.role)]
    if sorted(got) != sorted(want):
        extra = sorted({e.split("=", 1)[0] for e in got if e not in want})
        raise SandboxError(f"agent sandbox {spec.name}'s environment is not the fixed one (unexpected or changed: "
                           f"{', '.join(extra)}); a Docker client configuration can add variables such as proxies, "
                           f"which may carry a credential")


def run(spec: Spec, argv: list[str], timeout_s: float, docker: str = "docker", stdin: bytes | None = None,
        env: dict | None = None) -> subprocess.CompletedProcess:
    """Runs `argv` as the agent in a sandbox for at most `timeout_s` seconds (the run's wall clock):
    creates the container, checks its environment, starts it attached, and removes it afterwards
    however it ended (`docker rm -f`). Raises `SandboxError` if the environment check fails or the
    container survives removal, so the caller never leaves an agent running unrecorded. `env` is
    the docker client's environment (default: this process's); none of it reaches the container."""
    args = create_args(spec, argv)  # refuses before anything is created
    try:
        c = subprocess.run([docker, *args], capture_output=True, text=True, env=env, timeout=120)
        if c.returncode != 0:
            raise SandboxError(f"docker create {spec.name} failed: {c.stderr.strip()}")
        check_environment(spec, docker, env)
        return subprocess.run([docker, "start", "--attach", "--interactive", spec.name], input=stdin or b"",
                              capture_output=True, timeout=timeout_s, env=env)
    finally:
        if not remove_container(spec.name, env=env, docker=docker):
            raise SandboxError(f"agent sandbox {spec.name} is still there after `docker rm -f`; remove it by hand")
