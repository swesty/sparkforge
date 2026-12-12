"""The agent sandbox (`tasks.md` 6.1). The argument tests run anywhere; the boundary tests start real
containers and run only on Linux with a usable Docker daemon (spark-5)."""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest

import sparkforge_harness.sandbox as sb


def _docker_ok() -> bool:
    if not sys.platform.startswith("linux") or not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


docker = pytest.mark.skipif(not _docker_ok(), reason="needs Linux with a usable Docker daemon")


@pytest.fixture
def layout():
    # AF_UNIX paths are short (104 bytes on macOS), so the tree lives directly under /tmp.
    root = Path(tempfile.mkdtemp(prefix="sfsb-", dir="/tmp"))
    d = {k: root / k for k in ("workspace", "oracle", "knowledge", "judge", "run")}
    for p in d.values():
        p.mkdir()
    (d["oracle"] / "fixed.json").write_text('{"fixed": true}\n')
    (d["knowledge"] / "gb10.md").write_text("48 SMs\n")
    sock = socket.socket(socket.AF_UNIX)
    sock.bind(str(d["run"] / "proxy.sock"))
    sock.listen(64)  # the forwarder's readiness probe connects once; a backlog takes it without an accept
    d["sock"] = sock
    d["socket"] = d["run"] / "proxy.sock"
    d["forwarder"] = sb.write_forwarder(d["run"] / "forward.py")
    d["root"] = root
    yield d
    sock.close()
    shutil.rmtree(root, ignore_errors=True)


def spec(d, **kw) -> sb.Spec:
    base = dict(name=f"sparkforge-agent-test-{uuid.uuid4().hex[:8]}", run_id="r1", role="planner",
                image=sb.image_tag(), workspace=d["workspace"], oracle=d["oracle"], knowledge=d["knowledge"],
                proxy_socket=d["socket"], forwarder=d["forwarder"], judge_only=(d["judge"],))
    base.update(kw)
    return sb.Spec(**base)


def pairs(args: list[str], flag: str) -> list[str]:
    return [args[i + 1] for i, a in enumerate(args) if a == flag]


# --- arguments -------------------------------------------------------------------------------

def test_create_args_boundaries(layout):
    s = spec(layout)
    a = sb.create_args(s, ["agent-cli", "--go"], "n1")
    assert a[:2] == ["create", "--interactive"]
    for flag, value in (("--network", "none"), ("--runtime", "runc"), ("--cap-drop", "ALL"),
                        ("--security-opt", "no-new-privileges"), ("--user", f"{os.getuid()}:{os.getgid()}")):
        assert pairs(a, flag) == [value], flag
    assert "--read-only" in a
    assert pairs(a, "--memory") == pairs(a, "--memory-swap") == [str(16 << 30)] and pairs(a, "--log-driver") == ["none"]
    assert not any(x.startswith("--gpus") or x.startswith("--device") or x == "--privileged" for x in a)
    assert set(pairs(a, "--label")) == {sb.ROLE_LABEL, "sparkforge.run=r1", "sparkforge.agent-role=planner",
                                         "sparkforge.nonce=n1"}
    assert pairs(a, "--env") == [f"{k}={v}" for k, v in sb.environment("planner")]
    r = {k: layout[k].resolve() for k in ("workspace", "oracle", "knowledge", "socket", "forwarder")}
    assert pairs(a, "--mount") == [
        f"type=bind,source={r['workspace']},target=/workspace,bind-recursive=disabled",
        f"type=bind,source={r['oracle']},target=/oracle,bind-recursive=disabled,readonly",
        f"type=bind,source={r['knowledge']},target=/knowledge,bind-recursive=disabled,readonly",
        f"type=bind,source={r['socket']},target={sb.SOCKET},bind-recursive=disabled,readonly",
        f"type=bind,source={r['forwarder']},target={sb.FORWARDER_PATH},bind-recursive=disabled,readonly",
    ]
    assert a[-3:] == ["agent", "agent-cli", "--go"]
    assert a[a.index("--entrypoint") + 2] == s.image


def test_environment_names_the_proxy_and_no_key():
    env = dict(sb.environment("coder"))
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:8080/coder/v1"
    assert env["OPENAI_API_KEY"] == sb.KEY_PLACEHOLDER
    assert set(env) == {"HOME", "TMPDIR", "PATH", "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_API_KEY",
                        "SPARKFORGE_ORACLE", "SPARKFORGE_KNOWLEDGE"}


def test_nothing_comes_from_the_harness_environment(layout, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-from-harness")
    monkeypatch.setenv("HF_TOKEN", "hf_real")
    a = " ".join(sb.create_args(spec(layout), ["x"], "n1"))
    assert "sk-real-key-from-harness" not in a and "hf_real" not in a


@pytest.mark.parametrize("bad", [
    {"name": "-rm"}, {"name": ""}, {"name": "a b"}, {"run_id": "r/1"}, {"role": "plan ner"},
    {"image": "--privileged"}, {"image": ""},
])
def test_bad_tokens_refused(layout, bad):
    with pytest.raises(sb.SandboxError):
        sb.create_args(spec(layout, **bad), ["x"], "n1")


def test_empty_command_refused(layout):
    with pytest.raises(sb.SandboxError, match="command"):
        sb.create_args(spec(layout), [], "n1")


def test_judge_only_overlap_refused(layout):
    # the judge-only directory inside the oracle mount, the oracle inside it, and the same directory
    inner = layout["oracle"] / "heldout"
    inner.mkdir()
    for j in (inner, layout["oracle"], layout["root"]):
        with pytest.raises(sb.SandboxError, match="judge-only"):
            sb.create_args(spec(layout, judge_only=(j,)), ["x"], "n1")


def test_judge_only_through_a_symlink_refused(layout):
    link = layout["root"] / "oracle-link"
    link.symlink_to(layout["judge"])
    with pytest.raises(sb.SandboxError, match="judge-only"):
        sb.create_args(spec(layout, oracle=link), ["x"], "n1")


def test_nested_mounts_refused(layout):
    sub = layout["workspace"] / "oracle"
    sub.mkdir()
    with pytest.raises(sb.SandboxError, match="overlap"):
        sb.create_args(spec(layout, oracle=sub), ["x"], "n1")
    with pytest.raises(sb.SandboxError, match="overlap"):
        sb.create_args(spec(layout, knowledge=layout["oracle"]), ["x"], "n1")


def test_socket_and_forwarder_outside_the_workspace(layout):
    f = sb.write_forwarder(layout["workspace"] / "forward.py")
    with pytest.raises(sb.SandboxError, match="writable workspace"):
        sb.create_args(spec(layout, forwarder=f), ["x"], "n1")


@pytest.mark.parametrize("field,kind", [("workspace", "dir"), ("oracle", "dir"), ("knowledge", "dir"),
                                        ("proxy_socket", "socket"), ("forwarder", "file")])
def test_mount_sources_checked(layout, field, kind):
    with pytest.raises(sb.SandboxError, match="doesn't resolve"):
        sb.create_args(spec(layout, **{field: layout["root"] / "missing"}), ["x"], "n1")
    with pytest.raises(sb.SandboxError, match="absolute"):
        sb.create_args(spec(layout, **{field: Path("relative")}), ["x"], "n1")
    wrong = layout["knowledge"] if kind == "file" else layout["forwarder"]
    with pytest.raises(sb.SandboxError, match="is not a"):
        sb.create_args(spec(layout, **{field: wrong}), ["x"], "n1")


def test_mount_source_with_a_comma_refused(layout):
    odd = layout["root"] / "a,readonly=false"
    odd.mkdir()
    with pytest.raises(sb.SandboxError, match="--mount"):
        sb.create_args(spec(layout, knowledge=odd), ["x"], "n1")


def test_image_tag_follows_the_dockerfile():
    assert sb.image_tag().startswith("sparkforge-agent:") and len(sb.image_tag().split(":")[1]) == 12


# --- boundaries, in real containers -----------------------------------------------------------

class Endpoint:
    """A stand-in for the budget proxy on its Unix socket: answers each HTTP request with the method
    and path it saw, so a test can tell a request arrived through the forwarder."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        sock.listen(8)
        self.seen: list[tuple[str, str]] = []
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            with c:
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = c.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                if not data:  # the forwarder's readiness probe
                    continue
                head, _, rest = data.partition(b"\r\n\r\n")
                lines = head.decode().split("\r\n")
                method, path, _ = lines[0].split(" ", 2)
                length = next((int(l.split(":", 1)[1]) for l in lines[1:] if l.lower().startswith("content-length:")), 0)
                while len(rest) < length:
                    rest += c.recv(65536)
                self.seen.append((method, path))
                body = json.dumps({"method": method, "path": path}).encode()
                c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
                          + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)


@pytest.fixture(scope="module")
def image():
    if not _docker_ok():
        pytest.skip("needs Linux with a usable Docker daemon")
    return sb.ensure_image()


def inside(d, script: str, image: str, timeout_s: float = 300, **kw) -> sb.Outcome:
    s = spec(d, image=image, **kw)
    try:
        return sb.run(s, ["bash", "-c", script], timeout_s=timeout_s)
    finally:
        left = subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^/{s.name}$"], capture_output=True, text=True)
        assert not left.stdout.strip(), f"{s.name} is still there"


def ok(p: sb.Outcome) -> str:
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    return p.stdout.decode()


@docker
def test_no_gpu(layout, image):
    # /proc/driver/nvidia is the host's driver information (procfs isn't namespaced there); with no
    # device node nothing in the container can open the GPU.
    out = ok(inside(layout, "ls -A /dev | grep -i nvidia; command -v nvidia-smi || echo no-nvidia-smi; true", image))
    assert out.strip() == "no-nvidia-smi"


@docker
def test_no_network_but_the_proxy(layout, image):
    ep = Endpoint(layout["sock"])
    probe = """
import json, os, socket, urllib.request
out = {}
for host, port in (("1.1.1.1", 443), ("8.8.8.8", 53), ("172.17.0.1", 22)):
    try:
        socket.create_connection((host, port), timeout=3).close(); out[host] = "connected"
    except OSError as e:
        out[host] = type(e).__name__
try:
    socket.getaddrinfo("example.com", 443); out["dns"] = "resolved"
except OSError as e:
    out["dns"] = type(e).__name__
out["ifaces"] = sorted(os.listdir("/sys/class/net"))
req = urllib.request.Request(os.environ["OPENAI_BASE_URL"] + "/chat/completions", data=b'{"model": "x"}',
                             headers={"Content-Type": "application/json"})
out["proxy"] = json.load(urllib.request.urlopen(req, timeout=10))
print(json.dumps(out))
"""
    out = json.loads(ok(inside(layout, f"python3 - <<'EOF'\n{probe}\nEOF", image)))
    for host in ("1.1.1.1", "8.8.8.8", "172.17.0.1"):
        assert out[host] != "connected", out
    assert out["dns"] != "resolved"
    assert out["ifaces"] == ["lo"]
    assert out["proxy"] == {"method": "POST", "path": "/planner/v1/chat/completions"}
    assert ep.seen == [("POST", "/planner/v1/chat/completions")]


@docker
def test_read_only_mounts_and_a_locked_down_process(layout, image):
    script = """
set -u
for f in /oracle/fixed.json /oracle/new /knowledge/gb10.md /tmp/x /usr/x /run/sparkforge/forward.py; do
  if ( : > "$f" ) 2>/dev/null; then echo "wrote $f"; fi
done
echo ok > /workspace/written && echo workspace-writable
grep -E '^(CapInh|CapPrm|CapEff|CapBnd|CapAmb|NoNewPrivs):' /proc/self/status
id -u; id -g
"""
    out = ok(inside(layout, script, image))
    assert "wrote" not in out, out
    assert "workspace-writable" in out
    assert (layout["workspace"] / "written").read_text() == "ok\n"
    assert (layout["oracle"] / "fixed.json").read_text() == '{"fixed": true}\n'
    for cap in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"):
        assert f"{cap}:\t0000000000000000" in out, out
    assert "NoNewPrivs:\t1" in out
    assert out.strip().splitlines()[-2:] == [str(os.getuid()), str(os.getgid())]


@docker
def test_no_held_out_file_and_no_key(layout, image, monkeypatch):
    marker = "heldout-" + uuid.uuid4().hex
    key = "sk-test-" + uuid.uuid4().hex
    (layout["judge"] / "heldout.json").write_text(json.dumps({"marker": marker}))
    (layout["judge"] / "key").write_text(key)
    monkeypatch.setenv("OPENAI_API_KEY", key)          # the harness's own environment holds the key
    monkeypatch.setenv("SPARKFORGE_HELDOUT", marker)
    # The patterns are split so that neither whole string is in the container's command line.
    half_m, half_k = len(marker) // 2, len(key) // 2
    script = f"""
m="{marker[:half_m]}""{marker[half_m:]}"; k="{key[:half_k]}""{key[half_k:]}"
grep -rlsF --devices=skip --exclude-dir=proc --exclude-dir=sys --exclude-dir=dev -e "$m" -e "$k" / && echo FOUND
find / -xdev \\( -path /proc -o -path /sys -o -path /dev \\) -prune -o -name 'heldout*' -print 2>/dev/null
python3 -c 'import json; print(json.dumps(dict(e.split("=", 1) for e in open("/proc/1/environ").read().split("\\0") if e)))'
"""
    lines = ok(inside(layout, script, image, timeout_s=600)).strip().splitlines()
    assert "FOUND" not in lines, lines
    env = json.loads(lines[-1])
    assert lines[:-1] == [], lines
    assert key not in json.dumps(env) and marker not in json.dumps(env)
    # PID 1 is the agent command, exec'd by the entrypoint's bash: Docker added HOSTNAME, and bash
    # exported PWD, SHLVL and _. (Python's own LC_CTYPE coercion is why os.environ isn't read.)
    assert set(env) == {k for k, _ in sb.environment("planner")} | {"HOSTNAME", "PWD", "SHLVL", "_"}, env
    assert env["OPENAI_API_KEY"] == sb.KEY_PLACEHOLDER


@docker
def test_timed_out_sandbox_is_removed(layout, image):
    s = spec(layout, image=image)
    with pytest.raises(subprocess.TimeoutExpired):
        sb.run(s, ["sleep", "600"], timeout_s=5)
    left = subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^/{s.name}$"], capture_output=True, text=True)
    assert not left.stdout.strip()


@docker
def test_forwarder_failure_stops_the_agent(layout, image):
    # A forwarder that can't listen means the agent has no proxy; the sandbox must not run it anyway.
    bad = layout["run"] / "bad.py"
    bad.write_text("raise SystemExit('cannot listen')\n")
    p = inside(layout, "echo agent-ran", image, forwarder=bad)
    assert p.returncode != 0
    assert b"agent-ran" not in p.stdout
    assert b"forwarder did not start" in p.stderr


@docker
def test_a_proxy_from_the_docker_client_configuration_never_reaches_an_agent(layout, image):
    secret = "proxy-credential-do-not-leak"
    config = layout["root"] / "docker-config"
    config.mkdir()
    (config / "config.json").write_text(json.dumps({"proxies": {"default": {"httpsProxy": f"http://u:{secret}@proxy.example:3128"}}}))
    s = spec(layout, image=image)
    with pytest.raises(sb.SandboxError) as e:
        sb.run(s, ["bash", "-c", "echo agent-ran; env"], timeout_s=60, env={**os.environ, "DOCKER_CONFIG": str(config)})
    assert "HTTPS_PROXY" in str(e.value) and secret not in str(e.value)
    left = subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^/{s.name}$"], capture_output=True, text=True)
    assert not left.stdout.strip()


# -- review cycle 1 ----------------------------------------------------------------------------------

def test_the_forwarder_can_be_written_again_over_its_read_only_copy(layout):
    f = layout["forwarder"]  # already written once, mode 0444
    assert f.stat().st_mode & 0o777 == 0o444
    sb.write_forwarder(f)
    assert f.read_text() == sb.FORWARDER and f.stat().st_mode & 0o777 == 0o444
    assert sorted(p.name for p in f.parent.iterdir()) == ["forward.py", "proxy.sock"]  # no temporary left


def test_a_socket_or_pipe_inside_a_mounted_directory_is_refused(layout):
    other = socket.socket(socket.AF_UNIX)
    other.bind(str(layout["knowledge"] / "service.sock"))
    try:
        with pytest.raises(sb.SandboxError, match="service.sock is a socket"):
            sb.create_args(spec(layout), ["x"], "n1")
    finally:
        other.close()
        (layout["knowledge"] / "service.sock").unlink()
    (layout["workspace"] / "deep").mkdir()
    os.mkfifo(layout["workspace"] / "deep" / "fifo")
    with pytest.raises(sb.SandboxError, match="fifo is a socket, pipe or device"):
        sb.create_args(spec(layout), ["x"], "n1")


def test_a_stalled_docker_inspect_times_out_and_is_cleaned_up(layout, monkeypatch):
    log = layout["root"] / "docker.log"
    fake = layout["root"] / "docker"
    fake.write_text(f"""#!/bin/sh
echo "$*" >> {log}
case "$1" in
  create) echo {"cd" * 32} ;;
  container) case "$*" in *Config.Env*) sleep 30 ;; *) echo "Error: No such container" >&2; exit 1 ;; esac ;;
  ps) ;;
esac
""")
    fake.chmod(0o755)
    monkeypatch.setattr(sb, "DOCKER_TIMEOUT_S", 1)
    s = spec(layout)
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        sb.run(s, ["true"], timeout_s=60, docker=str(fake))
    assert time.monotonic() - t0 < 10
    cmds = {"create", "container", "start", "ps", "rm"}
    calls = [w for w in (line.split()[0] for line in log.read_text().splitlines() if line.strip()) if w in cmds]
    # The stalled inspect gave up; the agent never started; cleanup removed the container by its ID,
    # looked for any other with this launch's name and nonce, and checked the ID was gone.
    assert calls == ["create", "container", "rm", "ps", "container"], calls


def _volumes() -> set[str]:
    return set(subprocess.run(["docker", "volume", "ls", "--quiet"], capture_output=True, text=True, check=True).stdout.split())


@docker
def test_an_image_that_declares_a_volume_never_runs_and_leaves_no_volume(layout, image):
    tag = f"sparkforge-agent-test-volume:{os.getpid()}"
    subprocess.run(["docker", "build", "--quiet", "--tag", tag, "-"], input=f"FROM {image}\nVOLUME /state\n".encode(),
                   capture_output=True, check=True)
    try:
        before = _volumes()
        s = spec(layout, image=tag)
        with pytest.raises(sb.SandboxError, match="mounts beyond its binds: volume at /state"):
            sb.run(s, ["bash", "-c", "echo ran > /workspace/ran"], timeout_s=60)
        assert not (layout["workspace"] / "ran").exists()
        assert _volumes() - before == set()
        assert not subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^/{s.name}$"], capture_output=True,
                                  text=True).stdout.strip()
    finally:
        subprocess.run(["docker", "image", "rm", "--force", tag], capture_output=True)


def _running(name: str) -> list[str]:
    return subprocess.run(["docker", "ps", "--quiet", "--filter", f"name=^/{name}$"], capture_output=True,
                          text=True).stdout.split()


@docker
def test_a_second_launch_of_the_same_spec_leaves_the_first_running(layout, image):
    # The same Spec object, launched again while its first run is alive: the second create fails on
    # the name, and its cleanup (under its own nonce) must not touch the first run's container.
    s = spec(layout, image=image)
    result: list = []
    t = threading.Thread(target=lambda: result.append(sb.run(s, ["sleep", "60"], timeout_s=120)))
    t.start()
    try:
        for _ in range(200):
            if _running(s.name):
                break
            time.sleep(0.1)
        else:
            pytest.fail("the first sandbox never started")
        first = _running(s.name)
        with pytest.raises(sb.SandboxError, match="docker create"):
            sb.run(s, ["true"], timeout_s=60)
        assert _running(s.name) == first, "the second launch removed the first one's container"
    finally:
        subprocess.run(["docker", "rm", "--force", s.name], capture_output=True)
        t.join(30)
    assert not _running(s.name)


@docker
def test_a_forwarder_that_prints_not_forwarding_is_not_ready(layout, image):
    bad = layout["run"] / "bad.py"
    bad.write_text("import sys\nprint('not forwarding', flush=True)\nprint('not forwarding', file=sys.stderr)\n"
                   "raise SystemExit(1)\n")
    p = inside(layout, "echo agent-ran", image, forwarder=bad)
    assert p.returncode != 0 and b"agent-ran" not in p.stdout
    assert b"forwarder did not start" in p.stderr


class EofEndpoint:
    """Reads each connection to end of input, then answers: a server that needs the client's
    half-close before it replies."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        sock.listen(8)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            with c:
                data = b""
                while chunk := c.recv(65536):
                    data += chunk
                if not data:  # the forwarder's readiness probe
                    continue
                c.sendall(b"got " + str(len(data)).encode() + b" bytes; " + b"x" * 200_000)


@docker
def test_a_client_that_half_closes_gets_the_whole_reply(layout, image):
    EofEndpoint(layout["sock"])
    probe = """
import socket
s = socket.create_connection(("127.0.0.1", 8080), timeout=10)
s.sendall(b"hello" * 1000)
s.shutdown(socket.SHUT_WR)
data = b""
while chunk := s.recv(65536):
    data += chunk
print(len(data), data[:20].decode())
"""
    out = ok(inside(layout, f"python3 - <<'EOF'\n{probe}\nEOF", image)).split()
    assert out[0] == str(len(b"got 5000 bytes; ") + 200_000) and out[1:3] == ["got", "5000"], out


# -- review cycle 2 ----------------------------------------------------------------------------------

def _fake_docker(layout, start: str) -> tuple[Path, Path]:
    """A stand-in docker client: `create` prints a container ID, `start` runs `start`, `ps` fails,
    `rm` records the removal, and `container inspect` answers by whether the container was removed.
    Every call is logged."""
    log, gone, fake = layout["root"] / "docker.log", layout["root"] / "removed", layout["root"] / "docker"
    fake.write_text(f"""#!/bin/sh
echo "$*" >> {log}
case "$1" in
  create) echo {"ab" * 32} ;;
  start) {start} ;;
  ps) echo "Cannot connect to the Docker daemon" >&2; exit 1 ;;
  rm) touch {gone} ;;
  container) if [ -e {gone} ]; then echo "Error: No such container: $5" >&2; exit 1; fi; echo {"ab" * 32} ;;
esac
""")
    fake.chmod(0o755)
    return fake, log


def test_an_agents_output_is_kept_to_its_last_bytes(layout, monkeypatch):
    monkeypatch.setattr(sb, "check_container", lambda *a, **k: None)
    monkeypatch.setattr(sb, "OUTPUT_LIMIT", 1 << 20)
    fake, _ = _fake_docker(layout, "head -c 5000000 /dev/zero; echo out-end; head -c 3000000 /dev/zero >&2; echo err-end >&2")
    r = sb.run(spec(layout), ["x"], timeout_s=60, docker=str(fake))
    assert len(r.stdout) == 1 << 20 and r.stdout.endswith(b"\0out-end\n")
    assert r.stdout_dropped == 5000000 + len(b"out-end\n") - (1 << 20)
    assert len(r.stderr) == 1 << 20 and r.stderr.endswith(b"\0err-end\n")
    assert r.stderr_dropped == 3000000 + len(b"err-end\n") - (1 << 20)


def test_the_tail_holds_at_most_its_limit_and_a_chunk():
    t = sb._Tail(1000)
    peak = 0
    for i in range(10_000):
        t.feed(bytes([i % 256]) * 300)
        peak = max(peak, t.size)
    assert peak < 1000 + 300
    data, dropped = t.value()
    assert len(data) == 1000 and dropped == 10_000 * 300 - 1000 and data[-1] == (9_999 % 256)


def test_a_timed_out_agent_is_removed_by_id_when_listing_fails(layout, monkeypatch):
    monkeypatch.setattr(sb, "check_container", lambda *a, **k: None)
    fake, log = _fake_docker(layout, "exec sleep 30")
    with pytest.raises(subprocess.TimeoutExpired):
        sb.run(spec(layout), ["x"], timeout_s=1, docker=str(fake))
    assert f"rm --force --volumes {'ab' * 32}" in log.read_text().splitlines()


def test_an_unlistable_directory_in_a_mount_is_refused(layout):
    if os.geteuid() == 0:
        pytest.skip("root lists any directory")
    hidden = layout["knowledge"] / "hidden"
    hidden.mkdir()
    hidden.chmod(0o111)  # searchable, not listable: a known name inside could still be reached
    try:
        with pytest.raises(sb.SandboxError, match="hidden can't be listed"):
            sb.create_args(spec(layout), ["x"], "n1")
    finally:
        hidden.chmod(0o755)


@pytest.mark.parametrize("where", ["oracle", "workspace", "knowledge"])
@pytest.mark.parametrize("through_symlink", [False, True])
def test_a_hard_link_to_a_judge_file_is_refused(layout, where, through_symlink):
    held = layout["judge"] / "deep" / "heldout.json"
    held.parent.mkdir()
    held.write_text('{"held": "out"}\n')
    os.link(held, layout[where] / "reference.json")
    judge = layout["judge"]
    if through_symlink:  # the judge-only path given as a symlink to the real directory
        judge = layout["root"] / "latest-judge"
        judge.symlink_to(layout["judge"])
    with pytest.raises(sb.SandboxError, match="reference.json has another hard link"):
        sb.create_args(spec(layout, judge_only=(judge,)), ["x"], "n1")


def test_a_workspace_hard_linked_to_another_checkout_is_refused(layout):
    incumbent = layout["root"] / "incumbent"
    incumbent.mkdir()
    (incumbent / "settings.toml").write_text("keep\n")
    os.link(incumbent / "settings.toml", layout["workspace"] / "settings.toml")
    with pytest.raises(sb.SandboxError, match="settings.toml has another hard link"):
        sb.create_args(spec(layout), ["x"], "n1")


def test_a_copy_of_a_judge_file_is_not_a_link(layout):
    held = layout["judge"] / "heldout.json"
    held.write_text("{}\n")
    shutil.copy(held, layout["oracle"] / "reference.json")
    sb.create_args(spec(layout), ["x"], "n1")


@docker
def test_a_ready_file_from_an_earlier_launch_does_not_count(layout, image):
    tmp = layout["workspace"] / ".tmp"
    tmp.mkdir()
    (tmp / "forward.ready").write_text(sb.READY + "\n")
    slow = layout["run"] / "slow.py"
    slow.write_text("import time\ntime.sleep(1)\nraise SystemExit('never ready')\n")
    p = inside(layout, "echo agent-ran", image, forwarder=slow)
    assert p.returncode != 0 and b"agent-ran" not in p.stdout
    assert b"forwarder did not start" in p.stderr and b"never ready" in p.stderr


@docker
def test_a_proxy_socket_with_no_listener_stops_the_agent(layout, image):
    dead = socket.socket(socket.AF_UNIX)
    dead.bind(str(layout["run"] / "dead.sock"))  # bound, never listening: what a crashed proxy can leave
    try:
        p = inside(layout, "echo agent-ran", image, proxy_socket=layout["run"] / "dead.sock")
    finally:
        dead.close()
    assert p.returncode != 0 and b"agent-ran" not in p.stdout
    assert b"the budget proxy at /run/sparkforge/proxy.sock does not answer" in p.stderr


@docker
def test_a_noisy_agent_is_kept_to_its_last_bytes(layout, image, monkeypatch):
    monkeypatch.setattr(sb, "OUTPUT_LIMIT", 1 << 20)
    p = inside(layout, "head -c 30000000 /dev/zero; echo out-end; head -c 30000000 /dev/zero >&2; echo err-end >&2", image)
    assert p.returncode == 0
    assert len(p.stdout) == 1 << 20 and p.stdout.endswith(b"out-end\n") and p.stdout_dropped > 28_000_000
    assert len(p.stderr) == 1 << 20 and p.stderr.endswith(b"err-end\n") and p.stderr_dropped > 28_000_000


# -- review cycle 3 ----------------------------------------------------------------------------------

def test_a_host_mount_point_inside_a_source_is_refused(layout, monkeypatch):
    info = layout["root"] / "mountinfo"
    inside = layout["workspace"].resolve() / "ca che"  # the table holds canonical paths
    info.write_text(f"22 1 0:21 / /proc rw - proc proc rw\n"
                    f"36 35 98:0 / {str(inside).replace(' ', chr(92) + '040')} rw - tmpfs tmpfs rw\n")
    monkeypatch.setattr(sb, "MOUNTINFO", str(info))
    with pytest.raises(sb.SandboxError, match="ca che is a host mount point inside"):
        sb.create_args(spec(layout), ["x"], "n1")
    info.write_text(f"36 35 98:0 / {layout['root']} rw - tmpfs tmpfs rw\n")  # a mount around the sources is fine
    sb.create_args(spec(layout), ["x"], "n1")


def test_the_mount_table_is_read_where_it_exists():
    if not Path("/proc/self/mountinfo").exists():
        pytest.skip("no /proc/self/mountinfo here")
    assert Path("/proc") in sb._mount_points()


def test_a_container_is_checked_and_started_by_the_id_create_returned(layout, monkeypatch):
    checked: list = []
    monkeypatch.setattr(sb, "check_container", lambda spec, cid, *a, **k: checked.append(cid))
    fake, log = _fake_docker(layout, "echo started")
    s = spec(layout)
    r = sb.run(s, ["x"], timeout_s=60, docker=str(fake))
    assert r.returncode == 0 and r.stdout == b"started\n"
    starts = [line for line in log.read_text().splitlines() if line.startswith("start ")]
    assert checked == ["ab" * 32] and starts == [f"start --attach --interactive {'ab' * 32}"]


def test_a_create_that_prints_no_id_never_starts(layout, monkeypatch):
    monkeypatch.setattr(sb, "check_container", lambda *a, **k: pytest.fail("checked a container with no ID"))
    fake, log = _fake_docker(layout, "echo started")
    fake.write_text(fake.read_text().replace(f"create) echo {'ab' * 32}", "create) echo created")
                    .replace('ps) echo "Cannot connect to the Docker daemon" >&2; exit 1 ;;', "ps) ;;"))
    with pytest.raises(sb.SandboxError, match="no single container ID"):
        sb.run(spec(layout), ["x"], timeout_s=60, docker=str(fake))
    assert not [line for line in log.read_text().splitlines() if line.startswith("start ")]


def test_cleanup_removes_by_id_before_any_listing(layout, monkeypatch):
    monkeypatch.setattr(sb, "check_container", lambda *a, **k: None)
    monkeypatch.setattr(sb, "DOCKER_TIMEOUT_S", 1)
    fake, log = _fake_docker(layout, "exec sleep 30")
    fake.write_text(fake.read_text().replace('ps) echo "Cannot connect to the Docker daemon" >&2; exit 1 ;;', "ps) exec sleep 30 ;;"))
    with pytest.raises(subprocess.TimeoutExpired):
        sb.run(spec(layout), ["x"], timeout_s=1, docker=str(fake))
    calls = [line.split()[0] for line in log.read_text().splitlines()]
    assert calls[:4] == ["create", "start", "rm", "ps"], calls


@pytest.mark.parametrize("memory", [0, 1 << 20, "16g"])
def test_a_memory_limit_below_64_mib_or_not_bytes_is_refused(layout, memory):
    with pytest.raises(sb.SandboxError, match="memory limit"):
        sb.create_args(spec(layout, memory=memory), ["x"], "n1")


@docker
def test_an_agent_over_its_memory_limit_is_stopped_in_its_container(layout, image):
    p = inside(layout, "python3 -c 'b = bytearray(512 << 20); b[::4096] = b\"x\" * len(b[::4096]); print(\"allocated\")'",
               image, memory=128 << 20)
    assert p.returncode != 0 and b"allocated" not in p.stdout, (p.returncode, p.stdout, p.stderr)


@docker
@pytest.mark.parametrize("forwarder_works", [True, False])
def test_startup_never_writes_through_a_symlink_in_the_workspace(layout, image, forwarder_works):
    (layout["workspace"] / "settings.toml").write_text("keep\n")
    tmp = layout["workspace"] / ".tmp"
    tmp.mkdir()
    for n in ("forward.log", "forward.ready"):
        (tmp / n).symlink_to("../settings.toml")
    kw = {}
    if not forwarder_works:
        bad = layout["run"] / "bad.py"
        bad.write_text("raise SystemExit('cannot listen')\n")
        kw["forwarder"] = bad
    p = inside(layout, "echo agent-ran", image, **kw)
    assert (p.returncode == 0) == forwarder_works
    assert (layout["workspace"] / "settings.toml").read_text() == "keep\n"


# -- review cycle 4 (after the reset) ----------------------------------------------------------------

def test_setup_counts_against_the_runs_time(layout, monkeypatch):
    monkeypatch.setattr(sb, "check_container", lambda *a, **k: None)
    fake, log = _fake_docker(layout, "echo started")
    fake.write_text(fake.read_text().replace(f"create) echo {'ab' * 32}", "create) exec sleep 2")
                    .replace('ps) echo "Cannot connect to the Docker daemon" >&2; exit 1 ;;', "ps) ;;"))
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        sb.run(spec(layout), ["x"], timeout_s=1, docker=str(fake))
    assert time.monotonic() - t0 < 1.9  # the slow create was cut off at the run's deadline
    assert not [line for line in log.read_text().splitlines() if line.startswith("start ")]


@docker
def test_no_workspace_module_runs_before_the_proxy_answers(layout, image):
    site = layout["workspace"] / ".local" / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    for mod in ("sitecustomize", "usercustomize"):
        (site / f"{mod}.py").write_text(f"open('/workspace/{mod}-ran', 'w').write('x')\n")
    (layout["workspace"] / "socket.py").write_text("open('/workspace/socket-ran', 'w').write('x')\n")
    dead = socket.socket(socket.AF_UNIX)
    dead.bind(str(layout["run"] / "dead.sock"))
    try:
        p = inside(layout, "echo agent-ran", image, proxy_socket=layout["run"] / "dead.sock")
    finally:
        dead.close()
    assert p.returncode != 0 and b"agent-ran" not in p.stdout
    assert b"does not answer" in p.stderr
    assert sorted(x.name for x in layout["workspace"].iterdir() if x.name.endswith("-ran")) == []


@docker
def test_a_regular_file_named_tmp_in_the_workspace_doesnt_stop_the_launch(layout, image):
    (layout["workspace"] / ".tmp").write_text("keep\n")
    assert ok(inside(layout, "echo agent-ran", image)).strip() == "agent-ran"
    assert (layout["workspace"] / ".tmp").read_text() == "keep\n"


# -- review cycle 5 (the second after the reset) -----------------------------------------------------

def test_a_slow_scan_stops_at_the_deadline_before_anything_is_created(layout, monkeypatch):
    for i in range(20):
        (layout["workspace"] / f"d{i}").mkdir()
    real = os.scandir

    def slow(p):
        time.sleep(0.2)
        return real(p)
    fake, log = _fake_docker(layout, "echo started")
    t0 = time.monotonic()
    with monkeypatch.context() as m, pytest.raises(subprocess.TimeoutExpired):
        m.setattr(sb.os, "scandir", slow)
        sb.run(spec(layout), ["x"], timeout_s=1, docker=str(fake))
    assert time.monotonic() - t0 < 1.9
    assert not log.exists() or "create" not in log.read_text()


def test_the_check_after_create_scans_nothing_again(layout, monkeypatch):
    s = spec(layout)
    args = sb.create_args(s, ["x"], "n1")
    want = sb.mounts_of(args)
    inspected = layout["root"] / "inspected"
    inspected.write_text(json.dumps([f"{k}={v}" for k, v in sb.environment(s.role)]) + "\n"
                         + json.dumps([{"Type": t, "Source": src, "Destination": dst, "RW": rw} for t, src, dst, rw in want])
                         + f"\nnone {s.memory} {s.memory}\n")
    fake = layout["root"] / "docker"
    fake.write_text(f"#!/bin/sh\ncat {inspected}\n")
    fake.chmod(0o755)
    with monkeypatch.context() as m:  # only around the check: the fixture's cleanup lists directories
        m.setattr(sb.os, "scandir", lambda p: pytest.fail(f"scanned {p} again"))
        sb.check_container(s, "ab" * 32, want, docker=str(fake))


def test_a_docker_transport_error_never_counts_as_removed(layout):
    fake = layout["root"] / "docker"
    fake.write_text('#!/bin/sh\necho "error during connect: dial tcp: lookup dockerhost: no such host" >&2\nexit 1\n')
    fake.chmod(0o755)
    left = sb.remove("sparkforge-agent-test-x", "n1", "ab" * 32, docker=str(fake), attempts=1)
    assert left == [f"{'ab' * 32} (docker inspect failed)"]


# -- review cycle 6 (the last after the reset) -------------------------------------------------------

def test_a_failed_create_naming_another_container_never_removes_it(layout):
    other = "cd" * 32
    fake, log = _fake_docker(layout, "echo started")
    fake.write_text(fake.read_text().replace(f"create) echo {'ab' * 32} ;;",
                                             f'create) echo {other}; echo "Conflict. The name is already in use" >&2; exit 1 ;;')
                    .replace('ps) echo "Cannot connect to the Docker daemon" >&2; exit 1 ;;', "ps) ;;"))
    with pytest.raises(sb.SandboxError, match="Conflict"):
        sb.run(spec(layout), ["x"], timeout_s=60, docker=str(fake))
    calls = log.read_text().splitlines()
    assert not [line for line in calls if other in line and not line.startswith("create")], calls
    assert not [line for line in calls if line.startswith("start ")]


def test_one_large_directory_stops_at_the_deadline_mid_listing(layout, monkeypatch):
    for i in range(30):
        (layout["workspace"] / f"f{i}").write_text("x")
    real = os.scandir

    class Slow:
        def __init__(self, p):
            self.it = real(p)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.it.close()

        def __iter__(self):
            return self

        def __next__(self):
            time.sleep(0.1)
            return next(self.it)
    fake, log = _fake_docker(layout, "echo started")
    t0 = time.monotonic()
    with monkeypatch.context() as m, pytest.raises(subprocess.TimeoutExpired):
        m.setattr(sb.os, "scandir", Slow)
        sb.run(spec(layout), ["x"], timeout_s=1, docker=str(fake))
    assert time.monotonic() - t0 < 1.9
    assert not log.exists() or "create" not in log.read_text()
