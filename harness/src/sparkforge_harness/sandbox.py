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
* **Bounded host resources.** A memory limit (`Spec.memory`, no swap beyond it), so an agent's
  build can't take the memory the judge and the host need, and no Docker log (`--log-driver
  none`), so a noisy agent's output never accumulates on the daemon's disk; `run` reads it
  attached and keeps only the last `OUTPUT_LIMIT` bytes of each stream.
* **Mounts.** The agent's workspace (its copy of the incumbent tree) is the only writable one. The
  fixed-set oracle directory (`/oracle`) and the knowledge pack (`/knowledge`) are read-only.
  **The caller's contract:** it materialises every source itself, from what it means the agent to
  see (the workspace from the incumbent commit, not a copy of a working tree, so no untracked file
  such as an `.env` comes along), so no held-out file or credential is in one. The checks below
  catch mistakes in that; they can't prove a source clean. The Docker daemon must be this host's,
  since the checks read the launcher's view of each source and the daemon binds its own. Each source must be an existing
  directory, none may contain another, and none may overlap a judge-only directory the caller
  names (the oracle's `--judge-out`, the judge's state and results). Each is bound non-recursively (`bind-recursive=disabled`), so a host
  mount that sits inside a source directory is not carried in; since such a bind shows what the
  host mount covers, a source with any host mount point inside it is refused. Before anything is
  created, every directory under each source is listed (one that can't be is refused, since it
  can't be checked): a socket, pipe or device anywhere refuses the launch, and so does a regular
  file with more than one hard link, which could be another name for a judge's file or, in the
  workspace, let a write reach a file outside it. The scan counts against the launch's deadline.
* **Ready only when the proxy answers.** The forwarder connects to the proxy socket once before it
  reports itself ready, so an agent never starts against a dead or stale socket. It runs as
  `python3 -I -S`, so no module in the workspace (a `sitecustomize` under `$HOME`, which is the
  workspace) runs before that check. Its ready file and log are in a directory `mktemp -d` makes in
  the container's own `/dev/shm`, so nothing in the workspace (a previous launch's file, a symlink
  to a project file, a regular file named `.tmp`) is read, written or in the way.
* **One deadline.** `timeout_s` bounds the whole launch, creating and checking the container
  included; cleanup afterwards has its own allowance of `DOCKER_TIMEOUT_S` per docker command.
* **One container, by ID.** The container is inspected and started by the ID `docker create`
  returned, never by name, so a container that took the name in between is never started.
* **Cleanup.** Each `run` labels its container with a fresh nonce and removes, afterwards, the ID
  `docker create` returned (first) and any container with its name and that nonce, so a failed
  launch never touches another launch's container, even one made from the same `Spec`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
import subprocess
import threading
import time
from collections import deque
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
MOUNTINFO = "/proc/self/mountinfo"  # the host mount points a source may not contain (Linux)
OUTPUT_LIMIT = 8 << 20  # bytes of each of the agent's output streams `run` keeps (the last ones)

# Relays 127.0.0.1:PORT inside the container to the proxy's Unix socket, one thread pair per
# connection. Each direction runs to its own end of input and then closes only the other side's
# write half, so a client that half-closes still gets the whole reply. It first connects to the
# proxy once, and only once that worked and it listens does it write READY to the file named by its
# argument. Written by `write_forwarder` and mounted read-only.
FORWARDER = f'''\
import socket, sys, threading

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

probe = socket.socket(socket.AF_UNIX)
try:
    probe.connect({SOCKET!r})
except OSError as e:
    print(f"sparkforge: the budget proxy at {SOCKET} does not answer ({{e}})", file=sys.stderr, flush=True)
    raise SystemExit(1)
finally:
    probe.close()
srv = socket.create_server(("127.0.0.1", {PORT}))
with open(sys.argv[1], "w") as f:
    f.write({READY!r} + "\\n")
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
    memory: int = 16 << 30   # bytes of memory the container may use, swap included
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


def _walk(what: str, d: Path, deadline: float | None = None):
    """Yields (path, lstat) for every entry under the directory `d`, not following symlinks.
    Raises if any directory can't be listed (what it holds can't be checked), and
    `subprocess.TimeoutExpired` once the monotonic `deadline` has passed."""
    def check_deadline() -> None:
        if deadline is not None and time.monotonic() > deadline:
            raise subprocess.TimeoutExpired([f"agent sandbox scan of the {what}"], 0)

    stack = [d]
    while stack:
        check_deadline()
        cur = stack.pop()
        try:
            it = os.scandir(cur)
        except OSError as e:
            raise SandboxError(f"agent sandbox {what}: {cur} can't be listed ({e.strerror}), so it can't be checked") from e
        with it:
            entries = _listing(what, cur, it)
            for e in entries:
                check_deadline()  # per entry, so one large directory can't outlast the deadline
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError as err:
                    raise SandboxError(f"agent sandbox {what}: {e.path} can't be read ({err.strerror})") from err
                if stat.S_ISDIR(st.st_mode):
                    stack.append(Path(e.path))
                yield Path(e.path), st


def _listing(what: str, cur, it):
    """The entries of `it`, read one at a time; a directory that fails part-way can't be checked."""
    while True:
        try:
            yield next(it)
        except StopIteration:
            return
        except OSError as e:
            raise SandboxError(f"agent sandbox {what}: {cur} can't be listed ({e.strerror}), so it can't be checked") from e


def _scan(what: str, d: Path, deadline: float | None = None) -> None:
    """Refuses a mounted directory holding a socket, pipe or device, or a regular file with another
    hard link (it may be a judge's file, or a file outside a writable mount)."""
    for p, st in _walk(what, d, deadline):
        if stat.S_ISREG(st.st_mode):
            if st.st_nlink > 1:
                raise SandboxError(f"agent sandbox {what}: {p} has another hard link, so it may be a judge's file or "
                                   f"a write through it may change a file outside the mount; mount a real copy")
        elif not (stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode)):
            raise SandboxError(f"agent sandbox {what}: {p} is a socket, pipe or device; only files, directories "
                               f"and symlinks may be mounted in, so no other host service is reachable")


def _mount_points() -> list[Path]:
    """The host's mount points, from `MOUNTINFO` (none where it doesn't exist)."""
    try:
        lines = Path(MOUNTINFO).read_text().splitlines()
    except FileNotFoundError:
        return []
    except OSError as e:
        raise SandboxError(f"agent sandbox can't read {MOUNTINFO} ({e.strerror}) to check for nested mounts") from e
    unescape = lambda f: re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), f)  # noqa: E731
    return [Path(unescape(line.split()[4])) for line in lines if len(line.split()) > 4]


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


def create_args(spec: Spec, argv: list[str], nonce: str, deadline: float | None = None) -> list[str]:
    """`docker create` arguments (without the client) for a container, labelled with this launch's
    `nonce`, that starts the forwarder, waits for it to be ready, then runs `argv` as the agent.
    Refuses, creating nothing, a spec that would break a boundary."""
    for what, v in (("name", spec.name), ("run id", spec.run_id), ("role", spec.role), ("nonce", nonce)):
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
    if not isinstance(spec.memory, int) or spec.memory < 64 << 20:
        raise SandboxError(f"agent sandbox memory limit {spec.memory!r} must be an integer of at least 64 MiB")
    mount_points = _mount_points()
    for w, p, _, _ in dirs:
        inner = sorted(str(mp) for mp in mount_points if p in mp.parents)
        if inner:
            raise SandboxError(f"agent sandbox {w}: {inner[0]} is a host mount point inside {p}; a non-recursive "
                               f"bind would show what it covers")
        _scan(w, p, deadline)
    if files[1][1].stat().st_nlink > 1:
        raise SandboxError(f"agent sandbox forwarder ({files[1][1]}) has another hard link")
    a = ["create", "--interactive", "--name", spec.name,
         "--label", ROLE_LABEL, "--label", f"sparkforge.run={spec.run_id}", "--label", f"sparkforge.agent-role={spec.role}",
         "--label", f"sparkforge.nonce={nonce}",
         "--runtime", "runc", "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
         "--read-only", "--user", f"{spec.uid}:{spec.gid}", "--workdir", WORKSPACE,
         "--memory", str(spec.memory), "--memory-swap", str(spec.memory), "--log-driver", "none"]
    for k, v in environment(spec.role):
        a += ["--env", f"{k}={v}"]
    for _, src, dst, ro in mounts:
        a += ["--mount", f"type=bind,source={src},target={dst},bind-recursive=disabled" + (",readonly" if ro else "")]
    # The shell makes a fresh directory for this launch in the container's /dev/shm, starts the
    # forwarder isolated from the workspace's Python modules (it writes the ready file itself once
    # the proxy answered and it listens), waits for an exact READY line while the forwarder is alive,
    # then becomes the agent. Nothing the forwarder prints counts as ready. TMPDIR is made for the
    # agent if it can be; the forwarder doesn't need it.
    script = (f'mkdir -p "$TMPDIR" 2>/dev/null; d=$(mktemp -d /dev/shm/sparkforge-forward.XXXXXXXX) || exit 1; '
              f'python3 -I -S {FORWARDER_PATH} "$d/ready" > "$d/log" 2>&1 & fwd=$!; '
              f'for i in $(seq 200); do grep -qxF {READY} "$d/ready" 2>/dev/null && break; '
              f'kill -0 $fwd 2>/dev/null || break; sleep 0.05; done; '
              f'grep -qxF {READY} "$d/ready" 2>/dev/null && kill -0 $fwd 2>/dev/null || '
              f'{{ echo "sparkforge: proxy forwarder did not start" >&2; cat "$d/log" >&2; exit 1; }}; '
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


def mounts_of(a: list[str]) -> list[tuple[str, str, str, bool]]:
    """(type, source, destination, writable) for each bind in `create_args`' arguments `a`."""
    out = []
    for m in (a[i + 1] for i, x in enumerate(a) if x == "--mount"):
        f = dict(kv.split("=", 1) for kv in m.split(",") if "=" in kv)
        out.append((f["type"], f["source"], f["target"], "readonly" not in m.split(",")))
    return sorted(out)


def check_container(spec: Spec, cid: str, want_m: list[tuple[str, str, str, bool]], docker: str = "docker",
                    env: dict | None = None, timeout: float = DOCKER_TIMEOUT_S) -> None:
    """The created container `cid`, as Docker recorded it, must have `environment(role)` and nothing
    else as its environment (extra variables are named, never their values), exactly the binds
    `want_m` (`mounts_of` the arguments it was created with, so nothing is scanned again) as its mounts (an image's `VOLUME` would add a writable one), no log driver, and
    the spec's memory limit with no swap beyond it."""
    fmt = "{{json .Config.Env}}\n{{json .Mounts}}\n{{.HostConfig.LogConfig.Type}} {{.HostConfig.Memory}} {{.HostConfig.MemorySwap}}"
    p = subprocess.run([docker, "container", "inspect", "--format", fmt, cid],
                       capture_output=True, text=True, env=env, timeout=timeout)
    if p.returncode != 0:
        raise SandboxError(f"docker container inspect {spec.name} failed: {p.stderr.strip()}")
    env_json, mounts_json, limits = p.stdout.strip().split("\n", 2)
    if limits.split() != ["none", str(spec.memory), str(spec.memory)]:
        raise SandboxError(f"agent sandbox {spec.name} has log driver, memory and memory+swap {limits!r}, not "
                           f"'none {spec.memory} {spec.memory}'")
    got_m = sorted((m["Type"], m.get("Source", ""), m["Destination"], bool(m["RW"])) for m in json.loads(mounts_json))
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


@dataclass
class Outcome:
    """How an agent run ended: its exit status, the last `OUTPUT_LIMIT` bytes of each stream, how
    many earlier bytes of each were dropped, and the nonce its container was labelled with."""
    returncode: int
    stdout: bytes
    stderr: bytes
    stdout_dropped: int
    stderr_dropped: int
    nonce: str


class _Tail:
    """The last `limit` bytes fed to it, in memory at most `limit` plus one chunk."""

    def __init__(self, limit: int):
        self.limit, self.chunks, self.size, self.dropped = limit, deque(), 0, 0

    def feed(self, b: bytes) -> None:
        self.chunks.append(b)
        self.size += len(b)
        while self.chunks and self.size - len(self.chunks[0]) >= self.limit:
            c = self.chunks.popleft()
            self.size -= len(c)
            self.dropped += len(c)

    def value(self) -> tuple[bytes, int]:
        data = b"".join(self.chunks)
        cut = max(0, len(data) - self.limit)
        return data[cut:], self.dropped + cut


def _attached(cmd: list[str], stdin: bytes, timeout_s: float, env: dict | None) -> tuple[int, _Tail, _Tail]:
    """Runs the attached docker client, draining both its streams into bounded tails as they come."""
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    out, err = _Tail(OUTPUT_LIMIT), _Tail(OUTPUT_LIMIT)

    def drain(f, t: _Tail) -> None:
        with f:
            while chunk := os.read(f.fileno(), 65536):
                t.feed(chunk)

    def feed() -> None:
        try:
            p.stdin.write(stdin)
        except OSError:
            pass
        finally:
            try:
                p.stdin.close()
            except OSError:
                pass

    threads = [threading.Thread(target=drain, args=(p.stdout, out), daemon=True),
               threading.Thread(target=drain, args=(p.stderr, err), daemon=True),
               threading.Thread(target=feed, daemon=True)]
    for t in threads:
        t.start()
    try:
        p.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        for t in threads:  # the client is gone, so its pipes close; don't wait long on anything else
            t.join(5)
        raise subprocess.TimeoutExpired(cmd, timeout_s, output=out.value()[0], stderr=err.value()[0]) from None
    for t in threads:
        t.join(30)
    return p.returncode, out, err


_ID = re.compile(r"[0-9a-f]{64}")


def run(spec: Spec, argv: list[str], timeout_s: float, docker: str = "docker", stdin: bytes | None = None,
        env: dict | None = None) -> Outcome:
    """Runs `argv` as the agent in a sandbox within `timeout_s` seconds of the call (the run's wall
    clock, setup included): creates the container under a nonce new to this call, checks it, starts
    it attached, and removes it afterwards however it ended (cleanup's own docker commands each get
    up to `DOCKER_TIMEOUT_S`). Raises `SandboxError` if a check fails or the container survives
    removal, so the caller never leaves an agent running unrecorded, and `subprocess.TimeoutExpired`
    (with the kept output) if the agent outlived `timeout_s`. `env` is the docker client's
    environment (default: this process's); none of it reaches the container."""
    deadline = time.monotonic() + timeout_s
    nonce = secrets.token_hex(8)
    args = create_args(spec, argv, nonce, deadline)  # refuses before anything is created
    cid = None

    def budget(cmd: list[str], cap: float) -> float:
        """What is left of the run's time for the next step, at most `cap`; none left ends the run."""
        left = deadline - time.monotonic()
        if left <= 0:
            raise subprocess.TimeoutExpired(cmd, timeout_s)
        return min(cap, left)

    try:
        c = subprocess.run([docker, *args], capture_output=True, text=True, env=env,
                           timeout=budget([docker, "create"], DOCKER_TIMEOUT_S))
        # Only a create that succeeded names a container of this launch; an ID in a failed create's
        # output may be another container's (a name conflict), and is never removed.
        out = c.stdout.strip()
        cid = out if c.returncode == 0 and _ID.fullmatch(out) else None
        if c.returncode != 0:
            raise SandboxError(f"docker create {spec.name} failed: {c.stderr.strip()}")
        if cid is None:
            raise SandboxError(f"docker create {spec.name} printed no single container ID ({c.stdout.strip()[:200]!r}), "
                               f"so the container can't be checked and started by ID")
        check_container(spec, cid, mounts_of(args), docker, env,
                        timeout=budget([docker, "container", "inspect"], DOCKER_TIMEOUT_S))
        start = [docker, "start", "--attach", "--interactive", cid]
        code, out, err = _attached(start, stdin or b"", budget(start, timeout_s), env)
        (o, od), (e, ed) = out.value(), err.value()
        return Outcome(code, o, e, od, ed, nonce)
    finally:
        left = remove(spec.name, nonce, cid, docker, env)
        if left:
            raise SandboxError(f"agent sandbox {spec.name} ({', '.join(left)}) is still there after `docker rm -f`; "
                               f"remove it by hand")


def remove(name: str, nonce: str, cid: str | None = None, docker: str = "docker", env: dict | None = None,
           attempts: int = 3) -> list[str]:
    """Removes, with its anonymous volumes, the container `cid` (the ID `docker create` returned, if
    it returned one) and every container with this name and launch nonce, and returns what is still
    there afterwards (nothing on success). Matching the nonce means a container another launch made
    under the same name is never touched; removing by ID means a failed listing doesn't stop the
    removal of the container this launch knows it made. Tries up to `attempts` times."""
    def docker_run(*a: str) -> subprocess.CompletedProcess | None:
        try:
            return subprocess.run([docker, *a], capture_output=True, text=True, env=env, timeout=DOCKER_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError):
            return None

    def listed() -> list[str] | None:
        p = docker_run("ps", "--all", "--quiet", "--no-trunc", "--filter", f"name=^/{name}$",
                       "--filter", f"label=sparkforge.nonce={nonce}")
        return p.stdout.split() if p is not None and p.returncode == 0 else None

    def present() -> list[str]:
        if cid is not None:  # the container is this ID: ask about it directly
            p = docker_run("container", "inspect", "--format", "{{.Id}}", cid)
            gone = ("no such container", "no such object")  # not "no such host": that confirms nothing
            if p is not None and p.returncode != 0 and any(g in p.stderr.lower() for g in gone):
                return []
            return [cid] if p is not None and p.returncode == 0 else [f"{cid} (docker inspect failed)"]
        after = listed()
        return ["(docker ps failed)"] if after is None else after

    left: list[str] = []
    for i in range(attempts):
        if cid:  # first, before any listing that could stall
            docker_run("rm", "--force", "--volumes", cid)
        for t in [x for x in (listed() or []) if x != cid]:
            docker_run("rm", "--force", "--volumes", t)
        left = present()
        if not left:
            return []
        if i + 1 < attempts:
            time.sleep(1)
    return left
