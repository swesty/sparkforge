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
import secrets
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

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
READY = "sparkforge-forwarder-listening"  # the forwarder's whole first stdout line once it listens
DOCKER_TIMEOUT_S = 120  # for each docker command other than the agent's own run

# Relays 127.0.0.1:PORT inside the container to the proxy's Unix socket, one thread pair per
# connection. Each direction runs to its own end of input and then closes only the other side's
# write half, so a client that half-closes still gets the whole reply. Written by
# `write_forwarder` and mounted read-only.
FORWARDER = f'''\
import socket, threading

def pipe(a, b):
    try:
        while data := a.recv(65536):
            b.sendall(data)
        b.shutdown(socket.SHUT_WR)
    except OSError:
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
    t = threading.Thread(target=pipe, args=(conn, up), daemon=True)
    t.start()
    pipe(up, conn)
    t.join()
    conn.close()
    up.close()

srv = socket.create_server(("127.0.0.1", {PORT}))
print({READY!r}, flush=True)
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
    nonce: str = field(default_factory=lambda: secrets.token_hex(8))  # labels this launch's container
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
    if kind == "dir":
        special = _special_file(r)
        if special is not None:
            raise SandboxError(f"agent sandbox {what}: {special} is a socket, pipe or device; only files, directories "
                               f"and symlinks may be mounted in, so no other host service is reachable")
    return r


def _special_file(d: Path) -> Path | None:
    """The first entry under `d` (not following symlinks) that is neither a regular file, a
    directory nor a symlink."""
    for root, dirs, files in os.walk(d):
        for n in dirs + files:
            mode = os.lstat(os.path.join(root, n)).st_mode
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode) or stat.S_ISLNK(mode)):
                return Path(root, n)
    return None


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
    for what, v in (("name", spec.name), ("run id", spec.run_id), ("role", spec.role), ("nonce", spec.nonce)):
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
         "--label", f"sparkforge.nonce={spec.nonce}",
         "--runtime", "runc", "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
         "--read-only", "--user", f"{spec.uid}:{spec.gid}", "--workdir", WORKSPACE]
    for k, v in environment(spec.role):
        a += ["--env", f"{k}={v}"]
    for _, src, dst, ro in mounts:
        a += ["--mount", f"type=bind,source={src},target={dst},bind-recursive=disabled" + (",readonly" if ro else "")]
    # sh starts the forwarder, waits for its first line (it is listening), then becomes the agent.
    # The forwarder's stdout and stderr go to separate files, and only an exact READY line on stdout
    # counts, so no diagnostic can pass for it.
    script = (f'mkdir -p "$TMPDIR" || exit 1; '
              f'python3 {FORWARDER_PATH} > "$TMPDIR/forward.ready" 2> "$TMPDIR/forward.log" & '
              f'for i in $(seq 200); do grep -qxF {READY} "$TMPDIR/forward.ready" 2>/dev/null && break; sleep 0.05; done; '
              f'grep -qxF {READY} "$TMPDIR/forward.ready" || {{ echo "sparkforge: proxy forwarder did not start" >&2; '
              f'cat "$TMPDIR/forward.ready" "$TMPDIR/forward.log" >&2; exit 1; }}; '
              f'exec "$@"')
    a += ["--entrypoint", "bash", spec.image, "-c", script, "agent", *argv]
    return a


def write_forwarder(path: Path) -> Path:
    """Writes the forwarder script, read-only, where the sandbox mounts it from: to a temporary name
    beside it, then renamed over it, so writing it again over a read-only copy works."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_text(FORWARDER)
        tmp.chmod(0o444)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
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


def _mounts(spec: Spec) -> list[tuple[str, str, str, bool]]:
    """(type, source, destination, writable) for each bind `create_args` gives."""
    a = create_args(spec, ["true"])
    out = []
    for m in (a[i + 1] for i, x in enumerate(a) if x == "--mount"):
        f = dict(kv.split("=", 1) for kv in m.split(",") if "=" in kv)
        out.append((f["type"], f["source"], f["target"], "readonly" not in m.split(",")))
    return sorted(out)


def check_container(spec: Spec, docker: str = "docker", env: dict | None = None) -> None:
    """The created container, as Docker recorded it, must have `environment(role)` and nothing else
    as its environment (extra variables are named, never their values), and exactly the binds of
    `create_args` as its mounts (an image's `VOLUME` would add a writable one)."""
    p = subprocess.run([docker, "container", "inspect", "--format", "{{json .Config.Env}}\n{{json .Mounts}}", spec.name],
                       capture_output=True, text=True, env=env, timeout=DOCKER_TIMEOUT_S)
    if p.returncode != 0:
        raise SandboxError(f"docker container inspect {spec.name} failed: {p.stderr.strip()}")
    env_json, mounts_json = p.stdout.strip().split("\n", 1)
    got_m = sorted((m["Type"], m.get("Source", ""), m["Destination"], bool(m["RW"])) for m in json.loads(mounts_json))
    want_m = _mounts(spec)
    if got_m != want_m:
        extra = [f"{t} at {d} (writable {rw})" for t, _, d, rw in got_m if (t, _, d, rw) not in want_m]
        raise SandboxError(f"agent sandbox {spec.name} has mounts beyond its binds: {', '.join(extra) or 'some are missing'}")
    got = json.loads(env_json)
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
        c = subprocess.run([docker, *args], capture_output=True, text=True, env=env, timeout=DOCKER_TIMEOUT_S)
        if c.returncode != 0:
            raise SandboxError(f"docker create {spec.name} failed: {c.stderr.strip()}")
        check_container(spec, docker, env)
        return subprocess.run([docker, "start", "--attach", "--interactive", spec.name], input=stdin or b"",
                              capture_output=True, timeout=timeout_s, env=env)
    finally:
        left = remove(spec, docker, env)
        if left:
            raise SandboxError(f"agent sandbox {spec.name} ({', '.join(left)}) is still there after `docker rm -f`; "
                               f"remove it by hand")


def remove(spec: Spec, docker: str = "docker", env: dict | None = None) -> list[str]:
    """Removes, with its anonymous volumes, every container with this launch's name and nonce, and
    returns the IDs still listed afterwards (none on success). Matching the nonce too means a
    container another launch made under the same name is never touched, and a container this
    launch's `docker create` made before failing or timing out is still found."""
    def listed() -> list[str] | None:
        try:
            p = subprocess.run([docker, "ps", "--all", "--quiet", "--no-trunc", "--filter", f"name=^/{spec.name}$",
                                "--filter", f"label=sparkforge.nonce={spec.nonce}"],
                               capture_output=True, text=True, env=env, timeout=DOCKER_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError):
            return None
        return p.stdout.split() if p.returncode == 0 else None

    ids = listed()
    if ids is None:
        return ["(docker ps failed)"]
    for cid in ids:
        try:
            subprocess.run([docker, "rm", "--force", "--volumes", cid], capture_output=True, env=env, timeout=DOCKER_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError):
            pass
    after = listed()
    return ["(docker ps failed)"] if after is None else after
