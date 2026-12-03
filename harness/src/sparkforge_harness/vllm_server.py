"""Starting and stopping the vLLM server the speed bar measures, and asking vLLM's model registry
whether it implements an architecture (spec `model-onboarding`, "vLLM support is decided from its
model registry"). Standard library only.

The server command is an argv template, so vLLM can run from a virtualenv, a container or a wrapper
script. Each argument has these placeholders replaced (plain text replacement in one pass, so JSON
arguments keep their braces): {checkpoint}, {port}, {served_name}, {max_model_len} and, for the
profile command, {profile}. {checkpoint} and {profile} are paths, so neither may sit inside text a
shell or interpreter reads as code (`placeholder_args`); a wrapper takes them as arguments. The process starts in its own session; stopping it sends SIGINT to that whole
process group, then SIGTERM, then SIGKILL, each after a grace period. A command that starts vLLM
somewhere this group doesn't reach (`docker exec` into a running container, say) must be a wrapper
that stops vLLM itself when it gets SIGINT.

Whatever answers on the port must be shown to be the server this harness started before any prompt
goes to it: the port has to be free before the launch, and {served_name} is filled with a name made
for this launch alone, which the server must then list on /v1/models. So every command must pass
{served_name} to vLLM (`--served-model-name`).

The server's log is created owner-only (0600), as a new file, before the process starts, since vLLM
logs its arguments and environment-dependent errors there; a path that already exists is refused
and left alone. No command may carry a credential (`secret_args`):
command lines are readable by other processes, so credentials go through the environment.

The processes that belong to a launch (`launch_processes`) are the command's process tree and the
tree under the process whose arguments hold the launch's served name: `vllm serve`, whose child is
the engine that holds the GPU, even when a container puts it outside the command's tree.

The registry is queried with a separate Python command (`--vllm-python`, for example
`["docker", "exec", "lane", "python3"]`), which must import the same vLLM the server command runs.
"""
from __future__ import annotations

import http.client
import json
import os
import ipaddress
import re
import shutil
import signal
import socket
import stat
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


class Failure(Exception):
    """A failure with a `summary` this code wrote (safe to publish where agents can read it) and a
    `detail` that may quote a log or a server's answer (judge-only)."""

    def __init__(self, summary: str, detail: str = ""):
        super().__init__(summary + (f": {detail}" if detail else ""))
        self.summary, self.detail = summary, detail


class RegistryError(Failure):
    """vLLM's registry couldn't be read, so support can't be decided."""


def registry(python: list[str], timeout_s: float = 900) -> dict:
    """{"version", "archs"} from the vLLM that `python` imports."""
    try:
        r = subprocess.run([*python, "-c", REGISTRY_CODE], capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.SubprocessError) as e:
        raise RegistryError("couldn't run the --vllm-python command to read vLLM's model registry",
                            f"{python[0]!r}: {e}") from e
    lines = [line for line in r.stdout.splitlines() if line.startswith("SPARKFORGE-REGISTRY ")]
    if r.returncode != 0 or not lines:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
        raise RegistryError(f"reading vLLM's model registry failed (exit {r.returncode})", tail[0][:300])
    try:
        reg = json.loads(lines[-1].split(" ", 1)[1])
    except ValueError as e:
        raise RegistryError("vLLM's registry listing isn't JSON", str(e)) from e
    if not isinstance(reg.get("archs"), list) or not all(isinstance(a, str) for a in reg["archs"]):
        raise RegistryError("vLLM's registry listing has no list of architectures")
    return reg


# An option or environment assignment that names a credential. A command line can be read by other
# processes on the host (ps, /proc/<pid>/cmdline), and so can the harness's own, which holds the
# templates; credentials go through the environment, which the server inherits and which only its
# owner can read.
_SECRET_WORDS = {"token", "secret", "password", "passwd", "credential", "credentials", "apikey", "bearer"}


def _names_secret(name: str, assignment: bool = False) -> bool:
    """Whether an option or variable name says credential, by its words (`--hf-token`, `VLLM_API_KEY`,
    `PRIVATE_KEY`; not `--tokenizer` or `--max-num-batched-tokens`). Any variable named for a key is
    one; an option needs more than "key" (`--api-key`, `--private-key`), since `--ssl-keyfile` and the
    like name paths."""
    words = set(w for w in re.split(r"[-_.]", name.lower()) if w)
    if _SECRET_WORDS & words:
        return True
    if "key" in words or "keys" in words:
        return assignment or bool({"api", "access", "private", "secret", "signing", "auth", "ssh"} & words)
    return False


_URL_USERINFO = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s/@]+@")
# A credential in an HTTP header or an authorization scheme: `-H "Authorization: Bearer ..."`,
# `X-Api-Key: ...`, `Bearer <token>` in a shell body.
_AUTH_TEXT = re.compile(r"(?i)\b(?:proxy-)?authorization\s*:|\bx-api-key\s*:|\bapi-key\s*:|\bbearer\s+[^\s-]")


def secret_args(argv: list[str]) -> list[str]:
    """The arguments of `argv` that carry a credential, or name an option that takes one: an option
    such as --api-key or --hf-token (with or without =value), or a NAME=value assignment whose name
    says credential, alone (`docker run -e HF_TOKEN=...`, `env TOKEN=...`), as an option's value
    (`--env=HF_TOKEN=...`) or as a word of a shell body given as one argument (`sh -c "export
    HF_TOKEN=...; exec vllm serve ..."`). `-e HF_TOKEN` without a value, which passes the variable
    through from the environment, is fine. Any URL that carries user information (`https://user:pw@proxy`,
    `https://<token>@host`) counts too, whatever variable or option holds it, and so does an HTTP
    authorization header or scheme (`-H "Authorization: Bearer ..."`, `--oauth2-bearer`)."""
    def assigns_secret(text: str) -> bool:
        name = text.split("=", 1)[0]
        return "=" in text and bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)) and _names_secret(name, True)

    def carries(word: str) -> bool:
        if _URL_USERINFO.search(word) or _AUTH_TEXT.search(word):  # https://user:pw@proxy, Authorization: ...
            return True
        if word.startswith("-"):
            option, _, value = word.lstrip("-").partition("=")
            if _names_secret(option) or assigns_secret(value):  # --hf-token=..., --env=HF_TOKEN=...
                return True
            # A short option with its value attached: docker's -eAPI_KEY=...
            return not word.startswith("--") and len(word) > 2 and assigns_secret(word[2:])
        return assigns_secret(word)

    def words(text: str) -> list[str]:
        """The words of a shell or script body passed as one argument (`sh -c "export HF_TOKEN=...; ..."`),
        split on whitespace and shell punctuation after dropping every quote and backslash, so quoting a
        name (`export "HF_TOKEN"=...`, `HF_"TOK"EN=...`, `HF\\_TOKEN=...`) doesn't hide it, and a body
        a shell parser couldn't split (an unbalanced quote) is still read."""
        return [w for w in re.split(r"[\s;&|()<>`]+", re.sub(r"[\"'\\]", "", text)) if w]

    return [arg for arg in argv if carries(arg) or (re.search(r"[\s;&|]", arg) and any(map(carries, words(arg))))]


# IPv4 loopback only: the harness connects to 127.0.0.1, so a server bound to ::1 would never answer it.
LOOPBACK_HOSTS = {"127.0.0.1", "localhost"}
CONTAINER_TOOLS = {"docker", "podman", "nerdctl"}


def exposing_args(argv: list[str]) -> list[str]:
    """The arguments of a launch template that make the server listen beyond loopback, as far as the
    template shows: `--host` with anything but IPv4 loopback (`::1` too, which the harness, connecting
    to 127.0.0.1, would never reach); a container tool without the
    host's network (`--network host`), since a peer container on a bridge could reach the server; and
    a published port without a loopback address (`-p 8000:8000`, `--publish=8000:8000`, `-P`). A
    wrapper script can still do any of these; the checks after startup (reachability, and the
    server's network namespace) cover that."""
    out = []
    container = None
    host_network = False
    i = 0
    while i < len(argv):
        a = argv[i]
        nxt = argv[i + 1] if i + 1 < len(argv) else ""
        if os.path.basename(a) in CONTAINER_TOOLS and container is None:
            container = os.path.basename(a)
        if container and (a in ("--network=host", "--net=host") or (a in ("--network", "--net") and nxt == "host")):
            host_network = True
        if a == "--host" and nxt not in LOOPBACK_HOSTS:
            out.append(a)
        elif a.startswith("--host=") and a.split("=", 1)[1] not in LOOPBACK_HOSTS:
            out.append(a)
        elif container:
            spec = None
            if a in ("-P", "--publish-all"):
                out.append(a)
            elif a in ("-p", "--publish"):
                spec = nxt
            elif a.startswith("--publish="):
                spec = a.split("=", 1)[1]
            elif a.startswith("-p") and not a.startswith("--") and len(a) > 2:
                spec = a[2:]
            if spec is not None and not any(spec.startswith(h + ":") for h in LOOPBACK_HOSTS):
                out.append(a)
        i += 1
    if container and not host_network:
        # On a bridge network a peer container reaches the server at its container address, which no
        # host-side check sees; with the host's network the loopback bind and the probe cover it.
        out.append(f"{container} without --network host")
    return out


def local_addresses() -> list[str]:
    """This host's own addresses other than loopback and link-local, IPv4 and IPv6, from `ip -o addr
    show` (Linux) or `ifconfig` (macOS). Raises Failure when neither lists any."""
    for argv in (["ip", "-o", "addr", "show"], ["ifconfig"]):
        exe = shutil.which(argv[0])
        if exe is None:
            continue
        try:
            r = subprocess.run([exe, *argv[1:]], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        found = re.findall(r"\binet6?\s+([0-9A-Fa-f:.]+)", r.stdout) if r.returncode == 0 else []
        if not found:
            continue
        out = set()
        for a in found:
            try:
                ip = ipaddress.ip_address(a)
            except ValueError:
                continue
            if not (ip.is_loopback or ip.is_link_local or ip.is_unspecified):
                out.add(str(ip))
        return sorted(out)
    raise Failure("neither `ip -o addr show` nor `ifconfig` lists this host's addresses")


def _net_fingerprint(pid: str) -> tuple | None:
    """What identifies the network namespace of /proc/<pid>, from files any user may read: its
    interface names and its local addresses (IPv4 from net/fib_trie, IPv6 from net/if_inet6)."""
    base = Path("/proc") / pid / "net"
    try:
        names = sorted(line.split(":", 1)[0].strip() for line in (base / "dev").read_text().splitlines()[2:]
                       if ":" in line)
        trie = (base / "fib_trie").read_text().splitlines()
        v4 = sorted({prev.split()[-1] for prev, line in zip(trie, trie[1:]) if "/32 host LOCAL" in line})
        try:
            v6 = sorted({line.split()[0] for line in (base / "if_inet6").read_text().splitlines() if line.strip()})
        except FileNotFoundError:
            v6 = []
    except (FileNotFoundError, NotADirectoryError, ProcessLookupError):
        return None
    return (tuple(names), tuple(v4), tuple(v6))


def same_network(pid: int) -> bool | None:
    """Whether process `pid` shares this process's network namespace: by the namespace's inode when
    it can be read, otherwise (a root process in a container, as another user) by `_net_fingerprint`.
    None when there is no /proc (not Linux) or the process is gone."""
    try:
        return os.stat(f"/proc/{pid}/ns/net").st_ino == os.stat("/proc/self/ns/net").st_ino
    except PermissionError:
        pass
    except (FileNotFoundError, NotADirectoryError, ProcessLookupError):
        return None
    theirs, ours = _net_fingerprint(str(pid)), _net_fingerprint("self")
    return None if theirs is None or ours is None else theirs == ours


def reachable_on(port: int, addresses: list[str], timeout: float = 1.0) -> list[str]:
    """The addresses among `addresses` where something accepts a TCP connection on `port`. A connection
    from this host to one of its own addresses goes through the same listeners and port mappings
    (Docker's included) that another host's would."""
    out = []
    for a in addresses:
        try:
            with socket.create_connection((a, port), timeout=timeout):
                out.append(a)
        except OSError:
            pass
    return out


IDENTITY_DRIVER = """
import os as _os, sys as _sys, json as _json
_root = _sys.argv[1]
if not _os.path.isabs(_root):  # a Hub id names no revision; refused before this runs (see speedbar.run)
    raise SystemExit("the server's root must be an absolute path, not a Hub id")
print("SPARKFORGE-IDENTITY " + _json.dumps({"path": _root, "sha256": checkpoint_identity(Path(_root))["sha256"]}))
"""


def served_identity(python: list[str], root: str, timeout_s: float = 7200) -> dict:
    """{"path", "sha256"}: the checkpoint identity of `root` as `python` (`--vllm-python`, which must
    see the server's filesystem, in its container when it has one) reads it. Raises Failure."""
    from . import provenance
    code = Path(provenance.__file__).read_text() + IDENTITY_DRIVER
    try:
        r = subprocess.run([*python, "-c", code, root], capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.SubprocessError) as e:
        raise Failure("couldn't run the --vllm-python command to hash the checkpoint the server sees", str(e)) from e
    lines = [line for line in r.stdout.splitlines() if line.startswith("SPARKFORGE-IDENTITY ")]
    if r.returncode != 0 or not lines:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
        raise Failure(f"hashing the checkpoint the server sees failed (exit {r.returncode})", tail[0][:300])
    try:
        out = json.loads(lines[-1].split(" ", 1)[1])
    except ValueError as e:
        raise Failure("the identity of the checkpoint the server sees isn't JSON", str(e)) from e
    if not isinstance(out.get("sha256"), str):
        raise Failure("the identity of the checkpoint the server sees has no sha256")
    return out


def fill(template: list[str], **values) -> list[str]:
    """`template` with each placeholder replaced in one pass, so a value that itself holds a placeholder
    (a checkpoint directory named `{port}`) stays as it is."""
    names = "|".join(re.escape(k) for k in values)
    return [re.sub(r"\{(" + names + r")\}", lambda m: str(values[m.group(1)]), arg) if names else arg
            for arg in template]


# Placeholders whose values come from outside the harness (paths), and characters that make an
# argument something a shell or interpreter reads as code rather than one plain value.
OUTSIDE_PLACEHOLDERS = ("{checkpoint}", "{profile}")
_CODE_CHARS = re.compile(r"[\s;&|<>()$`'\"\\{}*?!#~]")


def placeholder_args(template: list[str]) -> list[str]:
    """The arguments of `template` that put {checkpoint} or {profile} inside text a shell or interpreter
    would read as code (`sh -c "vllm serve {checkpoint} ..."`): there a path holding `$`, a quote or a
    space would be expanded, split or run. Such a value must be an argument of its own, or a plain
    `--option=`/`NAME=`/`-v ...:` argument, and a wrapper takes it positionally (`sh -c '... "$1"' sh
    {checkpoint}`)."""
    out = []
    for arg in template:
        if any(p in arg for p in OUTSIDE_PLACEHOLDERS):
            rest = arg
            for p in OUTSIDE_PLACEHOLDERS:
                rest = rest.replace(p, "")
            if _CODE_CHARS.search(rest):
                out.append(arg)
    return out


class ServerFailed(Failure):
    """The server exited, or never became healthy, before it could be measured."""


def free_port() -> int:
    """A TCP port nothing listens on at 127.0.0.1 now, chosen by the kernel. Each launch takes a new
    one, so no forwarding route set up earlier (a reverse proxy whose upstream is a fixed local port)
    leads to the server."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def listening(port: int, timeout: float = 1) -> bool:
    """Whether anything accepts connections on 127.0.0.1:`port`."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def launch_processes(root: int, name: str) -> set[int]:
    """The processes that belong to one launch: `root` (the command started) and every process with an
    argument that is `name` or ends in `=name` (`--served-model-name=<name>`): the launch's own served name, which `vllm serve` carries even inside a
    container started or entered by the command, with every process under them. From
    `ps -A -ww -o pid= -o ppid= -o args=`, which lists other users' and containers' processes by host
    PID; empty when `ps` fails."""
    try:
        r = subprocess.run(["ps", "-A", "-ww", "-o", "pid=", "-o", "ppid=", "-o", "args="], capture_output=True,
                           text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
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


def http_get(port: int, path: str, timeout: float = 10, headers: dict | None = None) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def http_post(port: int, path: str, timeout: float = 60, headers: dict | None = None) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, body=b"", headers=headers or {})
        resp = conn.getresponse()
        resp.read()
        return resp.status
    finally:
        conn.close()


def counter(port: int, name: str, headers: dict | None = None) -> float | None:
    """The sum of a Prometheus counter's samples on /metrics, or None when the server has none."""
    try:
        status, body = http_get(port, "/metrics", headers=headers)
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
        """Starts the command and waits for /health. The log is created owner-only, as a new file, before
        the process exists, so nothing it writes is ever readable by others, and no file that was
        already there (another tool's log, a link, a FIFO) is changed."""
        self.log.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.log, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        except FileExistsError as e:
            raise OSError(f"{self.log} already exists; the server's log is always a new file") from e
        try:
            try:
                self.proc = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL, stdout=fd, stderr=subprocess.STDOUT,
                                             start_new_session=True, env=self.env)
            except OSError as e:
                raise ServerFailed("couldn't start the server command", f"{self.argv[0]!r}: {e}") from e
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
