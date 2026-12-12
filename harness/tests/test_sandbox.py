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
    a = sb.create_args(s, ["agent-cli", "--go"])
    assert a[:2] == ["create", "--interactive"]
    for flag, value in (("--network", "none"), ("--runtime", "runc"), ("--cap-drop", "ALL"),
                        ("--security-opt", "no-new-privileges"), ("--user", f"{os.getuid()}:{os.getgid()}")):
        assert pairs(a, flag) == [value], flag
    assert "--read-only" in a
    assert not any(x.startswith("--gpus") or x.startswith("--device") or x == "--privileged" for x in a)
    assert set(pairs(a, "--label")) == {sb.ROLE_LABEL, "sparkforge.run=r1", "sparkforge.agent-role=planner",
                                         f"sparkforge.nonce={s.nonce}"}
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
    a = " ".join(sb.create_args(spec(layout), ["x"]))
    assert "sk-real-key-from-harness" not in a and "hf_real" not in a


@pytest.mark.parametrize("bad", [
    {"name": "-rm"}, {"name": ""}, {"name": "a b"}, {"run_id": "r/1"}, {"role": "plan ner"},
    {"image": "--privileged"}, {"image": ""},
])
def test_bad_tokens_refused(layout, bad):
    with pytest.raises(sb.SandboxError):
        sb.create_args(spec(layout, **bad), ["x"])


def test_empty_command_refused(layout):
    with pytest.raises(sb.SandboxError, match="command"):
        sb.create_args(spec(layout), [])


def test_judge_only_overlap_refused(layout):
    # the judge-only directory inside the oracle mount, the oracle inside it, and the same directory
    inner = layout["oracle"] / "heldout"
    inner.mkdir()
    for j in (inner, layout["oracle"], layout["root"]):
        with pytest.raises(sb.SandboxError, match="judge-only"):
            sb.create_args(spec(layout, judge_only=(j,)), ["x"])


def test_judge_only_through_a_symlink_refused(layout):
    link = layout["root"] / "oracle-link"
    link.symlink_to(layout["judge"])
    with pytest.raises(sb.SandboxError, match="judge-only"):
        sb.create_args(spec(layout, oracle=link), ["x"])


def test_nested_mounts_refused(layout):
    sub = layout["workspace"] / "oracle"
    sub.mkdir()
    with pytest.raises(sb.SandboxError, match="overlap"):
        sb.create_args(spec(layout, oracle=sub), ["x"])
    with pytest.raises(sb.SandboxError, match="overlap"):
        sb.create_args(spec(layout, knowledge=layout["oracle"]), ["x"])


def test_socket_and_forwarder_outside_the_workspace(layout):
    f = sb.write_forwarder(layout["workspace"] / "forward.py")
    with pytest.raises(sb.SandboxError, match="writable workspace"):
        sb.create_args(spec(layout, forwarder=f), ["x"])


@pytest.mark.parametrize("field,kind", [("workspace", "dir"), ("oracle", "dir"), ("knowledge", "dir"),
                                        ("proxy_socket", "socket"), ("forwarder", "file")])
def test_mount_sources_checked(layout, field, kind):
    with pytest.raises(sb.SandboxError, match="doesn't resolve"):
        sb.create_args(spec(layout, **{field: layout["root"] / "missing"}), ["x"])
    with pytest.raises(sb.SandboxError, match="absolute"):
        sb.create_args(spec(layout, **{field: Path("relative")}), ["x"])
    wrong = layout["knowledge"] if kind == "file" else layout["forwarder"]
    with pytest.raises(sb.SandboxError, match="is not a"):
        sb.create_args(spec(layout, **{field: wrong}), ["x"])


def test_mount_source_with_a_comma_refused(layout):
    odd = layout["root"] / "a,readonly=false"
    odd.mkdir()
    with pytest.raises(sb.SandboxError, match="--mount"):
        sb.create_args(spec(layout, knowledge=odd), ["x"])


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


def inside(d, script: str, image: str, timeout_s: float = 300, **kw) -> subprocess.CompletedProcess:
    s = spec(d, image=image, **kw)
    try:
        return sb.run(s, ["bash", "-c", script], timeout_s=timeout_s)
    finally:
        left = subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^/{s.name}$"], capture_output=True, text=True)
        assert not left.stdout.strip(), f"{s.name} is still there"


def ok(p: subprocess.CompletedProcess) -> str:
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
            sb.create_args(spec(layout), ["x"])
    finally:
        other.close()
        (layout["knowledge"] / "service.sock").unlink()
    (layout["workspace"] / "deep").mkdir()
    os.mkfifo(layout["workspace"] / "deep" / "fifo")
    with pytest.raises(sb.SandboxError, match="fifo is a socket, pipe or device"):
        sb.create_args(spec(layout), ["x"])


def test_a_stalled_docker_inspect_times_out_and_is_cleaned_up(layout, monkeypatch):
    log = layout["root"] / "docker.log"
    fake = layout["root"] / "docker"
    fake.write_text(f"""#!/bin/sh
echo "$*" >> {log}
case "$1" in
  create) echo 0123456789abcdef ;;
  container) sleep 30 ;;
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
    # The stalled inspect gave up; the agent never started; cleanup looked for this launch's container.
    assert calls == ["create", "container", "ps", "ps"], calls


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
        assert sb.remove(s) == []
    finally:
        subprocess.run(["docker", "image", "rm", "--force", tag], capture_output=True)


@docker
def test_a_second_launch_under_the_same_name_leaves_the_first_running(layout, image):
    first = spec(layout, image=image)
    result: list = []
    t = threading.Thread(target=lambda: result.append(sb.run(first, ["sleep", "60"], timeout_s=120)))
    t.start()
    try:
        for _ in range(200):
            if subprocess.run(["docker", "ps", "--quiet", "--filter", f"name=^/{first.name}$"], capture_output=True,
                              text=True).stdout.strip():
                break
            time.sleep(0.1)
        else:
            pytest.fail("the first sandbox never started")
        second = spec(layout, image=image, name=first.name)  # same name, its own nonce
        assert second.nonce != first.nonce
        with pytest.raises(sb.SandboxError, match="docker create"):
            sb.run(second, ["true"], timeout_s=60)
        running = subprocess.run(["docker", "ps", "--quiet", "--filter", f"label=sparkforge.nonce={first.nonce}"],
                                 capture_output=True, text=True).stdout.strip()
        assert running, "the second launch removed the first one's container"
    finally:
        sb.remove(first)
        t.join(30)
    assert sb.remove(first) == []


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
