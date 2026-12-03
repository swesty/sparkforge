import hashlib
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import sparkforge_harness.speedbar as speedbar
from sparkforge_harness import timed as timed_mod
import sparkforge_harness.gpu as gpu_module
from sparkforge_harness.gpu import GpuProcess, GpuQueryError
from sparkforge_harness.provenance import checkpoint_identity
from sparkforge_harness.speedbar import Settings, Stop, complete, decode_rate, parse_bar

REAL_COMPUTE_PROCESSES = gpu_module.compute_processes  # before conftest replaces it
SLEEP = [sys.executable, "-c", "import time; time.sleep(600)"]
STEPS = 4


def fake_checkpoint(d, arch="LlamaForCausalLM"):
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": [arch]}))
    header = json.dumps({"w": {"dtype": "BF16", "shape": [8], "data_offsets": [0, 16]}}).encode()
    (d / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(16))
    return d


class Tok:
    """Numeric words become their ids, after a BOS of 1."""

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [1] + [int(w) for w in text.split()]}


def texts(n, length=40):
    """`n` texts whose token ids differ from the first word on."""
    return [" ".join(str(1000 * (i + 1) + j) for j in range(length)) for i in range(n)]


FIXED = [[1, 5, 6, 7, 8]]


def is_timed(body):
    """A timed prefix (texts() ids start at 1000), not a warm-up on the fixed prompts."""
    return body["prompt"][1] >= 1000


def produced(prompt, n):
    """The fake server's greedy tokens: they depend on the prompt, so each prefix gets its own."""
    return [(sum(prompt) + 31 * i) % 900 + 2 for i in range(n)]


def marker(ready):
    """What the running stand-in wrote: its pid, the model name and checkpoint it was launched with,
    and the permission bits of its log (its stdout) as it saw them; None when it isn't running."""
    try:
        m = json.loads(ready.read_text())
        os.kill(m["pid"], 0)
        return m
    except (OSError, ValueError, KeyError, TypeError):
        return None


def serving(ready):
    """vLLM answers only while it runs: the stand-in commands write the marker once started."""
    return marker(ready) is not None


STAND_IN = """import json, os, sys, time
ready, name, ckpt = sys.argv[1:4]
if len(sys.argv) > 4 and sys.argv[4] != '-':  # '-': no profile, only extra arguments after it
    open(sys.argv[4] + '.nsys-rep', 'w').write('rep')
print('launched with', ' '.join(sys.argv[5:]), flush=True)
mode = oct(os.fstat(1).st_mode & 0o777)
open(ready, 'w').write(json.dumps({'pid': os.getpid(), 'name': name, 'ckpt': ckpt, 'log_mode': mode}))
time.sleep(600)
"""


def stand_in(ready, report=False, extra=()):
    """A command standing in for vllm serve (or for it under nsys, writing the report first)."""
    return ([sys.executable, "-c", STAND_IN, str(ready), "{served_name}", "{checkpoint}"]
            + (["{profile}"] if report else (["-"] if extra else [])) + list(extra))


class Fake(BaseHTTPRequestHandler):
    """A vLLM-shaped server: /health, /v1/models, /metrics, /reset_prefix_cache and a streaming
    /v1/completions with token ids and logprobs. It listens only while a stand-in runs (see `env`),
    and lists the model name and checkpoint that stand-in was launched with."""
    cfg: dict = {}

    def send(self, status, body=b"", ctype="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        c = Fake.cfg
        m = marker(c["ready"]) or {}
        if self.path == "/health":
            self.send(200 if m else 503)
        elif self.path.startswith("/v1/") and not authorized(self):
            self.send(401)
        elif self.path == "/v1/models":
            name = c["name"] or m.get("name")
            self.send(200, json.dumps({"data": [{"id": name, "root": c["root"] or m.get("ckpt")}]}).encode())
        elif self.path == "/metrics" and c["metrics"]:
            self.send(200, f"vllm:prefix_cache_hits_total {c['hits']}\n".encode(), "text/plain")
        else:
            self.send(404)

    def do_POST(self):
        c = Fake.cfg
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n)
        if self.path in ("/start_profile", "/stop_profile"):
            c["profile_calls"].append(self.path)
            self.send(200)
            return
        if self.path == "/reset_prefix_cache":
            c["resets"] += 1
            self.send(c["reset_status"])
            return
        if not authorized(self):
            self.send(401)
            return
        body = json.loads(raw)
        c["bodies"].append(body)
        if c.get("on_request"):
            c["on_request"](body)
        produce = body["max_tokens"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for t in produced(body["prompt"], produce):
            ch = {"text": "x", "token_ids": [t]}
            if body.get("logprobs") and c["mode"] != "no_logprobs":
                lp = {"null_logprob": None, "nan_logprob": float("nan")}.get(c["mode"], -0.25)
                ch["logprobs"] = {"tokens": ["x"], "token_logprobs": [lp], "top_logprobs": [{"x": -0.25}]}
            self.wfile.write(f"data: {json.dumps({'choices': [ch]})}\n\n".encode())
            self.wfile.flush()
        if c["mode"] == "cache_hit" and is_timed(body):
            c["hits"] += len(body["prompt"])
        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': produce}})}\n\n"
                         "data: [DONE]\n\n".encode())

    def log_message(self, *a):
        pass


# --vllm-python standing in for vLLM's Python: `<it> -c <code> ...` answers the registry query with
# the architectures given as its first argument, and runs any other code (the identity of the
# checkpoint the server sees) as Python would.
FAKE_PYTHON = """import json, sys
i = sys.argv.index('-c')
code = sys.argv[i + 1]
view = sys.argv[sys.argv.index('--view') + 1] if '--view' in sys.argv[:i] else None
if 'get_supported_archs' in code:
    print('SPARKFORGE-REGISTRY ' + json.dumps({'version': 'fake-0.1', 'archs': json.loads(sys.argv[1])}))
else:
    # --view <dir>: this Python's filesystem (a container's) has <dir> mounted at every root it is asked about
    sys.argv = ['-c'] + ([view] if view else sys.argv[i + 2:])
    exec(compile(code, '<string>', 'exec'), {'__name__': '__main__'})
"""


def authorized(handler):
    """Records any Authorization header the harness sends; a server started with an API key wants one
    on /v1 (vLLM leaves /health open), and the harness never has one."""
    if handler.headers.get("Authorization") is not None:
        Fake.cfg["auth_seen"].append(handler.path)
    return not Fake.cfg.get("api_key")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def listen_while_serving(port, ready, stop):
    """Binds the fake vLLM on `port` while a stand-in runs and lets go of it once it exits, as a
    real server holds its port only while it runs."""
    srv = None
    while not stop.is_set():
        up = serving(ready)
        if up and srv is None:
            srv = ThreadingHTTPServer((Fake.cfg.get("bind", "127.0.0.1"), port), Fake)
            threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        elif not up and srv is not None:
            srv.shutdown()
            srv.server_close()
            srv = None
        time.sleep(0.005)
    if srv is not None:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def env(tmp_path):
    """A checkpoint, a fake vLLM that listens on a free port while the server "command" (a sleeper
    standing in for vllm serve) runs, a registry that implements Llama, and an idle GPU."""
    ckpt = fake_checkpoint(tmp_path / "ckpt")
    ready = tmp_path / "ready"
    port = free_port()
    Fake.cfg = {"ready": ready, "root": None, "name": None, "mode": "ok", "bodies": [], "hits": 0, "resets": 0,
                "on_request": None, "profile_calls": [], "metrics": True, "reset_status": 200, "api_key": None,
                "auth_seen": []}
    stop = threading.Event()
    sup = threading.Thread(target=listen_while_serving, args=(port, ready, stop), daemon=True)
    sup.start()
    reg = tmp_path / "fake_registry.py"
    reg.write_text(FAKE_PYTHON)
    gpu = {"procs": []}

    def listing():
        """The running stand-in holds the GPU, as vLLM's engine does, plus whatever a test adds."""
        m = marker(ready)
        return ([GpuProcess(m["pid"], "VLLM::EngineCore", 1000)] if m else []) + list(gpu["procs"])
    s = Settings(contexts=[8, 12], reps=2, steps=STEPS, python=[sys.executable, str(reg), '["LlamaForCausalLM"]'],
                 command=stand_in(ready), profile_command=stand_in(ready, report=True),
                 port=port, startup_timeout_s=10, startup_poll_s=0.02, port_free_timeout_s=5, idle_timeout_s=0.3,
                 overlap_retries=2, idle_poll_s=0.05, watch_poll_s=0.02, gpu_query=listing)
    yield {"ready": ready, "ckpt": ckpt, "s": s, "gpu": gpu, "judge": tmp_path / "judge", "profile": tmp_path / "vllm-decode",
           "reg": reg, "tmp": tmp_path, "out": tmp_path / "speedbar.json", "port": port}
    stop.set()
    sup.join()


def go(e, n_texts=4, **kw):
    """speedbar.run, then publish, as the CLI does; returns the speedbar.json content."""
    bar, text = speedbar.run(e["ckpt"], e["s"], tokenizer=Tok(), timed_texts=texts(n_texts), fixed=FIXED,
                             judge_out=e["judge"], profile=e["profile"], **kw)
    speedbar.publish(e["out"], e["judge"], bar, text)
    return bar


def read_timed(e):
    return json.loads((e["judge"] / "timed.json").read_text())


def diagnostics(e):
    return json.loads((e["judge"] / "speedbar-diagnostics.json").read_text())


def oom(e):
    e["s"].command = [sys.executable, "-c", "import sys; print('torch.OutOfMemoryError: CUDA out of memory'); sys.exit(1)",
                      "{served_name}"]


def test_vllm_supplies_the_bar_and_the_tokens_the_timed_steps_consume(env):
    bar = go(env)
    assert bar["kind"] == "vllm" and bar["tokens_source"] == "vllm"
    assert bar["registry"] == {"version": "fake-0.1", "supported": ["LlamaForCausalLM"]}
    assert [c["ctx"] for c in bar["contexts"]] == [8, 12]
    for c in bar["contexts"]:
        assert len(c["runs_e2e_s"]) == 2 and c["e2e_s"] > 0 and c["decode_tok_s"] > 0 and c["discarded"] == 0
    doc = read_timed(env)
    assert doc["source"] == "vllm" and doc["steps"] == STEPS
    assert doc["checkpoint_identity"] == checkpoint_identity(env["ckpt"])["sha256"] == bar["checkpoint_identity"]
    assert [(q["ctx"], q["rep"]) for q in doc["sequences"]] == [(8, 1), (8, 2), (12, 1), (12, 2)]
    for q, text in zip(doc["sequences"], texts(4)):
        assert q["prefix"] == Tok()(text)["input_ids"][:q["ctx"]]  # each repeat its own text
        out = produced(q["prefix"], STEPS + 1)  # the prefill's token, then one per timed step
        assert q["consumed"] == out[:STEPS] and q["last"] == out[STEPS]
        assert q["positions"] == list(range(q["ctx"], q["ctx"] + STEPS))
        assert q["timing"]["token_logprobs"] == [-0.25] * (STEPS + 1)
    timed_bodies = [b for b in Fake.cfg["bodies"] if is_timed(b)]
    assert len(timed_bodies) == 4 + 1  # each sequence once, plus the profiled run
    for b in timed_bodies:
        assert b["logprobs"] == 1 and b["temperature"] == 0 and b["min_tokens"] == b["max_tokens"]
    # The warm-up runs on the fixed prompts, never on a timed prefix.
    warm = [b for b in Fake.cfg["bodies"] if not is_timed(b)]
    assert warm and all(b["prompt"][:5] == FIXED[0] for b in warm)
    path = Path(bar["profile"]["path"])
    assert path.parent == env["profile"].parent and path.name.startswith("vllm-decode.") and path.suffix == ".nsys-rep"
    assert len(bar["profile"]["sha256"]) == 64
    # The profiled timed sequence sits between a profiler start and stop, for a capture-range profiler.
    assert Fake.cfg["profile_calls"] == ["/start_profile", "/stop_profile"] and bar["profile"]["capture_calls"] == [200, 200]
    assert oct(os.stat(env["judge"]).st_mode & 0o777) == "0o700"
    assert oct(os.stat(env["judge"] / "timed.json").st_mode & 0o777) == "0o600"
    assert "prefix" not in json.dumps(bar) and str(timed_bodies[0]["prompt"][1]) not in json.dumps(bar)


def test_an_architecture_missing_from_the_registry_has_no_bar_and_times_the_texts_own_tokens(env):
    env["s"].python = [sys.executable, str(env["reg"]), '["Qwen3ForCausalLM"]']
    bar = go(env)
    assert bar["kind"] == "none" and "no implementation" in bar["why"] and bar["planner_ceiling"] is None
    assert bar["contexts"] == [] and Fake.cfg["bodies"] == []  # vLLM never started
    doc = read_timed(env)
    assert doc["source"] == "held_out_text"
    for q, text in zip(doc["sequences"], texts(4)):
        ids = Tok()(text)["input_ids"]
        assert q["consumed"] == ids[q["ctx"]:q["ctx"] + STEPS] and q["last"] == ids[q["ctx"] + STEPS]


def test_a_supported_architecture_that_runs_out_of_memory_every_time_stops_the_run(env):
    oom(env)
    bar = go(env)
    assert bar["kind"] == "failed" and "all 3 attempts failed" in bar["why"] and "exited with status 1" in bar["why"]
    assert len(bar["vllm"]["attempts"]) == 3
    assert not (env["judge"] / "timed.json").exists()  # nothing for the oracle to build on
    # The log's words reach only the judge directory.
    assert "out of memory" not in env["out"].read_text()
    assert all("out of memory" in a["detail"] for a in diagnostics(env)["attempts"])


def test_the_same_failure_with_the_bar_set_to_none_continues_without_a_bar(env):
    oom(env)
    env["s"].speed_bar = "none"
    bar = go(env)
    assert bar["kind"] == "none" and "\"none\"" in bar["why"] and "exited with status 1" in bar["vllm"]["failure"]
    assert read_timed(env)["source"] == "held_out_text"


def test_an_explicit_bar_with_vllm_failing_judges_against_it_on_the_texts_own_tokens(env):
    oom(env)
    env["s"].speed_bar = 30.0
    bar = go(env)
    assert bar["kind"] == "explicit" and bar["tok_s"] == 30.0 and "exited with status 1" in bar["vllm"]["failure"]
    assert read_timed(env)["source"] == "held_out_text"


def test_an_explicit_bar_holds_on_an_architecture_vllm_doesnt_implement(env):
    env["s"].python = [sys.executable, str(env["reg"]), '["Qwen3ForCausalLM"]']
    env["s"].speed_bar = 30.0
    bar = go(env)
    assert bar["kind"] == "explicit" and bar["tok_s"] == 30.0 and bar["registry"]["supported"] == []


def test_a_measurement_a_serving_lane_overlaps_is_discarded_and_the_lane_left_running(env):
    lane = subprocess.Popen(SLEEP)
    try:
        state = {"left": 1}

        def lane_takes_a_request(body):
            # The lane serves traffic during the first timed measurement only.
            if is_timed(body) and state["left"]:
                state["left"] -= 1
                env["gpu"]["procs"] = [GpuProcess(lane.pid, "VLLM::EngineCore", 93808)]
                time.sleep(0.2)
                env["gpu"]["procs"] = []
        Fake.cfg["on_request"] = lane_takes_a_request
        bar = go(env)
        assert bar["kind"] == "vllm" and bar["contexts"][0]["discarded"] == 1
        assert Fake.cfg["resets"] == 1  # the retry pays for its prefill again
        assert lane.poll() is None  # never stopped or signalled
        first = read_timed(env)["sequences"][0]
        assert first["consumed"] == produced(first["prefix"], STEPS + 1)[:STEPS]
    finally:
        lane.kill()
        lane.wait()


def test_a_gpu_another_process_holds_is_never_measured_and_never_stopped(env):
    lane = subprocess.Popen(SLEEP)
    try:
        env["gpu"]["procs"] = [GpuProcess(lane.pid, "VLLM::EngineCore", 93808)]
        with pytest.raises(Stop, match=f"pid {lane.pid} \\(VLLM::EngineCore, 93808 MiB\\)"):
            go(env)
        assert lane.poll() is None and Fake.cfg["bodies"] == []
        assert not (env["judge"] / "timed.json").exists()
    finally:
        lane.kill()
        lane.wait()


def test_a_lane_that_overlaps_every_measurement_stops_the_speed_bar(env):
    lane = subprocess.Popen(SLEEP)
    try:
        def always(body):
            if is_timed(body):
                env["gpu"]["procs"] = [GpuProcess(lane.pid, "VLLM::EngineCore", None)]
                time.sleep(0.1)
                env["gpu"]["procs"] = []
        Fake.cfg["on_request"] = always
        with pytest.raises(Stop, match="every one of 3 measurements was overlapped"):
            go(env)
        assert lane.poll() is None
    finally:
        lane.kill()
        lane.wait()


def test_an_unreadable_registry_stops_the_run_unless_a_bar_is_set(env):
    env["s"].python = [sys.executable, "-c", "import sys; sys.exit('ModuleNotFoundError: No module named vllm')"]
    with pytest.raises(Stop, match="registry failed \\(exit 1\\)"):
        go(env)
    env["s"].speed_bar = "none"
    bar = go(env)
    assert bar["kind"] == "none" and bar["registry"]["error"] == "reading vLLM's model registry failed (exit 1)"
    assert "No module named vllm" in diagnostics(env)["registry"]
    assert read_timed(env)["source"] == "held_out_text"


def test_a_server_on_another_checkpoint_is_a_failed_attempt(env):
    Fake.cfg["root"] = "/somewhere/else"
    bar = go(env)
    assert bar["kind"] == "failed" and "--vllm-root" in bar["why"]
    # The same checkpoint as a container sees it: its identity there, through --vllm-python, matches.
    view = env["tmp"] / "container-view" / "ckpt"
    view.parent.mkdir()
    shutil.copytree(env["ckpt"], view)
    Fake.cfg["root"] = env["s"].served_root = str(view)
    assert go(env)["kind"] == "vllm"
    assert diagnostics(env)["attempts"][0]["served_identity"]["sha256"] == checkpoint_identity(env["ckpt"])["sha256"]


def test_a_stale_mount_at_the_container_path_gets_no_prompt(env):
    # The container still mounts another revision at the configured path: same architecture, other weights.
    view = env["tmp"] / "container-view" / "ckpt"
    view.parent.mkdir()
    shutil.copytree(env["ckpt"], view)
    w = view / "model.safetensors"
    w.write_bytes(w.read_bytes()[:-1] + b"\x05")
    Fake.cfg["root"] = env["s"].served_root = str(view)
    with pytest.raises(Stop, match="sees another checkpoint at .*container-view"):
        go(env)
    assert Fake.cfg["bodies"] == [] and not env["out"].exists()  # not a warm-up, not a timed prefix


def test_a_prefill_the_prefix_cache_served_is_not_a_measurement(env):
    Fake.cfg["mode"] = "cache_hit"
    bar = go(env)
    assert bar["kind"] == "failed" and "prefix cache" in bar["why"]


def test_a_server_without_logprobs_is_not_a_measurement(env):
    Fake.cfg["mode"] = "no_logprobs"
    assert "logprobs 1" in go(env)["why"]


def test_a_missing_profile_is_recorded(env):
    env["s"].profile_command = stand_in(env["ready"])
    bar = go(env)
    assert bar["kind"] == "vllm" and "left no report" in bar["profile"]["error"]


def test_the_bar_command_has_one_sequence_no_prefix_cache_and_room_for_every_context(env):
    bar = go(env)
    assert diagnostics(env)["command"] == stand_in(env["ready"])  # as configured; the default is checked below
    assert bar["vllm"]["command_sha256"] == hashlib.sha256(json.dumps(stand_in(env["ready"])).encode()).hexdigest()
    default = speedbar.fill(speedbar.DEFAULT_COMMAND, checkpoint="/c", port=1, served_name="n", max_model_len=17)
    assert default[:3] == ["vllm", "serve", "/c"] and "--no-enable-prefix-caching" in default
    assert default[default.index("--max-num-seqs") + 1] == "1" and default[default.index("--max-model-len") + 1] == "17"


@pytest.mark.parametrize("n, length, contexts, match", [
    (3, 40, [8, 12], "need 4 timed texts"),
    (4, 14, [8, 12], "needs at least 17"),
])
def test_timed_texts_that_cant_give_every_sequence_are_refused(env, n, length, contexts, match):
    env["s"].contexts = contexts
    with pytest.raises(Stop, match=match):
        speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=texts(n, length), fixed=FIXED,
                     judge_out=env["judge"], profile=None)


def test_prefixes_sharing_a_cache_block_are_refused(env):
    env["s"].contexts = [20, 24]  # longer than one block, or nothing could be shared
    t = texts(4)
    shared = " ".join(str(500 + j) for j in range(timed_mod.BLOCK))
    t[1] = shared + " " + t[1]
    t[2] = shared + " " + t[2]
    with pytest.raises(Stop, match="share their first 16"):
        speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=t, fixed=FIXED, judge_out=env["judge"],
                     profile=None)
    with pytest.raises(Stop, match="fixed prompt or warm-up request 0"):
        speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=texts(4), judge_out=env["judge"], profile=None,
                     fixed=[Tok()(texts(1)[0])["input_ids"][:20]])


def test_parse_bar():
    assert parse_bar(None) is None and parse_bar("none") == "none" and parse_bar("30") == 30.0
    for bad in ("0", "-1", "inf", "fast"):
        with pytest.raises(ValueError):
            parse_bar(bad)


def test_decode_rate_leaves_out_the_first_chunk():
    assert decode_rate([0.5, 0.6, 0.7, 0.8, 0.9], [1, 1, 1, 1, 1], 5) == pytest.approx(10.0)
    assert decode_rate([0.5], [1], 1) is None


class Bad(BaseHTTPRequestHandler):
    mode = "ok"

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        chunks = {"one_chunk": [[1, 2, 3]], "sparse": [[1], [2]]}.get(Bad.mode, [[1], [2], [3]])
        if Bad.mode == "garbage":
            self.wfile.write(b"data: {not json\n\n")
        if Bad.mode == "null":
            self.wfile.write(b"data: null\n\n")
        for ids in chunks:
            lp = {"token_logprobs": [-1.0] * len(ids)}
            self.wfile.write(f"data: {json.dumps({'choices': [{'text': 'x', 'token_ids': ids, 'logprobs': lp}]})}\n\n"
                             .encode())
        self.wfile.write(f"data: {json.dumps({'usage': {'completion_tokens': 3}})}\n\n".encode())
        if Bad.mode != "no_done":
            self.wfile.write(b"data: [DONE]\n\n")
        self.close_connection = True

    def log_message(self, *a):
        pass


@pytest.mark.parametrize("mode, why", [
    ("ok", None), ("one_chunk", "no decode window"), ("sparse", "carried 2 token ids"),
    ("garbage", "isn't JSON"), ("null", "malformed event"), ("no_done", "[DONE]"),
])
def test_a_stream_is_a_measurement_only_when_it_holds_every_token(mode, why):
    Bad.mode = mode
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Bad)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        r = complete(f"http://127.0.0.1:{srv.server_address[1]}", "m", [1, 2], 3)
    finally:
        srv.shutdown()
    if why is None:
        assert r["tokens"] == [1, 2, 3] and r["e2e_s"] >= r["ttft_s"] and r["token_logprobs"] == [-1.0] * 3
    else:
        assert why in r["error"]


def test_timed_json_is_checked_before_anyone_uses_it(env):
    go(env)
    doc = read_timed(env)
    ident = doc["checkpoint_identity"]
    assert timed_mod.validate(doc, ident) is doc
    with pytest.raises(timed_mod.TimedError, match="not this checkpoint"):
        timed_mod.validate(doc, "0" * 64)
    bad = json.loads(json.dumps(doc))
    bad["sequences"][0]["positions"][0] += 1
    with pytest.raises(timed_mod.TimedError, match="positions"):
        timed_mod.validate(bad, ident)
    bad = json.loads(json.dumps(doc))
    bad["sequences"][1] = dict(bad["sequences"][1], ctx=8, rep=1)
    with pytest.raises(timed_mod.TimedError, match="twice"):
        timed_mod.validate(bad)


@pytest.mark.parametrize("set_bar, kind", [(30.0, "explicit"), ("none", "none")])
def test_a_set_bar_times_the_texts_own_tokens_even_when_vllm_measures(env, set_bar, kind):
    env["s"].speed_bar = set_bar
    bar = go(env)
    assert bar["kind"] == kind and bar["vllm"]["failure"] is None
    assert len(bar["contexts"]) == 2  # vLLM's times, kept for the report
    doc = read_timed(env)
    assert doc["source"] == "held_out_text" and bar["tokens_source"] == "held_out_text"
    ids = Tok()(texts(1)[0])["input_ids"]
    assert doc["sequences"][0]["consumed"] == ids[8:8 + STEPS]


def test_a_retry_waits_for_the_lane_to_leave_instead_of_overlapping_it_again(env):
    lane = subprocess.Popen(SLEEP)
    try:
        env["s"].overlap_retries = 1
        env["s"].idle_timeout_s = 5
        state = {"left": 1}

        def lane_lingers(body):
            # The lane takes a request during the first timed measurement and holds the GPU for
            # 0.4 s after it; a retry that didn't wait would be overlapped again.
            if is_timed(body) and state["left"]:
                state["left"] -= 1
                env["gpu"]["procs"] = [GpuProcess(lane.pid, "VLLM::EngineCore", None)]
                threading.Timer(0.4, lambda: env["gpu"].__setitem__("procs", [])).start()
        Fake.cfg["on_request"] = lane_lingers
        bar = go(env)
        assert bar["kind"] == "vllm" and bar["contexts"][0]["discarded"] == 1 and lane.poll() is None
    finally:
        lane.kill()
        lane.wait()


def test_the_identity_reads_a_hugging_face_cache_snapshot_through_its_symlinks(tmp_path):
    # spark-5's Flash Next checkpoint is models--org--name/snapshots/<rev>/, every file a symlink
    # into ../../blobs/<sha>; the first GB10 run stopped on it (2026-12-03).
    repo = tmp_path / "models--org--m"
    blobs, snap = repo / "blobs", repo / "snapshots" / "abc123"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    flat = fake_checkpoint(tmp_path / "flat")
    (flat / "model.safetensors").rename(flat / "model-00001-of-00001.safetensors")
    (flat / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"w": "model-00001-of-00001.safetensors"}}))
    for f in flat.iterdir():
        (blobs / f.name).write_bytes(f.read_bytes())
        (snap / f.name).symlink_to(Path("../../blobs") / f.name)
    assert checkpoint_identity(snap)["sha256"] == checkpoint_identity(flat)["sha256"]


@pytest.mark.parametrize("name", ["../other/model.safetensors", "/abs/model.safetensors", "sub/../../x.safetensors"])
def test_an_index_naming_a_shard_outside_the_checkpoint_is_refused(tmp_path, name):
    from sparkforge_harness.provenance import IdentityError
    d = fake_checkpoint(tmp_path / "c")
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": name}}))
    with pytest.raises(IdentityError, match="outside the checkpoint"):
        checkpoint_identity(d)


# --- codex-review cycle 1 on PR #102 -------------------------------------------------------------

class Impostor(BaseHTTPRequestHandler):
    """Something else on the port: healthy, listing the usual served name and this checkpoint, and
    counting every completion it is sent."""
    cfg: dict = {}

    def do_GET(self):
        body = b"" if self.path == "/health" else json.dumps(
            {"data": [{"id": speedbar.SERVED_NAME, "root": Impostor.cfg["root"]}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        Impostor.cfg["posts"].append(self.path)
        self.send_response(500)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *a):
        pass


def test_a_port_another_server_already_holds_gets_no_prompt(env):
    Impostor.cfg = {"root": str(env["ckpt"].resolve()), "posts": []}
    srv = ThreadingHTTPServer(("127.0.0.1", env["port"]), Impostor)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    env["s"].port_free_timeout_s = 0.2
    try:
        with pytest.raises(Stop, match=f"already listens on 127.0.0.1:{env['port']}"):
            go(env)
    finally:
        srv.shutdown()
        srv.server_close()
    assert Impostor.cfg["posts"] == [] and not env["ready"].exists()  # never even launched


def test_a_server_that_doesnt_list_this_launchs_name_gets_no_prompt(env):
    # Something answered on the port once the launch began (it took the port first, say), healthy and
    # naming this checkpoint, but it can't know the name made for this launch.
    Fake.cfg["name"] = speedbar.SERVED_NAME
    bar = go(env)
    assert bar["kind"] == "failed" and "isn't shown to be the server this harness started" in bar["why"]
    assert Fake.cfg["bodies"] == []  # not a warm-up, not a timed prefix
    names = [a["argv"][4] for a in diagnostics(env)["attempts"]]
    assert len(set(names)) == 3 and all(n.startswith(speedbar.SERVED_NAME + "-") for n in names)  # one per launch


def test_a_command_that_doesnt_pass_the_served_name_is_refused(env):
    env["s"].command = [sys.executable, "-c", "pass"]
    with pytest.raises(Stop, match="--vllm-command must pass \\{served_name\\}"):
        go(env)


SENTINEL = "SENTINEL-SECRET-7f3a"


def test_a_credential_on_a_command_line_is_refused_before_anything_runs(env, capsys):
    # Command lines can be read by other processes (ps); the harness's own holds the templates too.
    for argv in (stand_in(env["ready"], extra=["--api-key", SENTINEL]), stand_in(env["ready"], extra=[f"--hf-token={SENTINEL}"]),
                 ["docker", "run", "-e", f"HF_TOKEN={SENTINEL}", "img", "vllm", "serve", "{served_name}"]):
        env["s"].command = argv
        with pytest.raises(Stop, match="carries a credential") as e:
            go(env)
        assert SENTINEL not in str(e.value) and not env["ready"].exists()
    env["s"].command = stand_in(env["ready"])
    env["s"].python = env["s"].python + [f"--token={SENTINEL}"]
    with pytest.raises(Stop, match="--vllm-python carries a credential"):
        go(env)
    assert SENTINEL not in capsys.readouterr().err
    # Passed through from the environment, and options that only look alike, are fine.
    assert speedbar.secret_args(["docker", "run", "-e", "HF_TOKEN", "--tokenizer", "t", "--max-num-batched-tokens", "8",
                                 "--ssl-keyfile", "k"]) == []


def test_a_credential_the_server_logs_stays_judge_only(env, capsys):
    env["s"].env = dict(os.environ, SPARKFORGE_TEST_SECRET=SENTINEL)
    env["s"].command = [sys.executable, "-c", "import os; print('loading with', os.environ['SPARKFORGE_TEST_SECRET']); "
                        "raise SystemExit(1)", "{served_name}"]
    env["s"].speed_bar = "none"
    bar = go(env)
    assert bar["kind"] == "none" and bar["vllm"]["attempts"]
    assert SENTINEL not in env["out"].read_text() and SENTINEL not in capsys.readouterr().err
    diag = env["judge"] / "speedbar-diagnostics.json"
    assert SENTINEL in diag.read_text() and oct(os.stat(diag).st_mode & 0o777) == "0o600"


def test_a_registry_failure_keeps_its_output_out_of_the_cli_streams(env, capsys):
    env["s"].python = [sys.executable, "-c", f"import sys; sys.exit('wrapper failed with {SENTINEL}')"]
    with pytest.raises(Stop) as e:
        go(env)
    assert SENTINEL not in str(e.value) and SENTINEL not in capsys.readouterr().err
    assert SENTINEL in diagnostics(env)["registry"]
    env["s"].speed_bar = "none"
    go(env)
    assert SENTINEL not in env["out"].read_text()


def test_a_server_answer_is_kept_out_of_the_summary(env):
    Fake.cfg["mode"] = "no_logprobs"
    bar = go(env)
    assert "logprobs 1" in bar["why"]  # what this code concluded, not what the server said


def test_logs_are_owner_only_from_the_start_whatever_the_umask(env):
    old = os.umask(0o022)
    try:
        go(env)
        assert marker_seen(env)["log_mode"] == "0o600"  # as the running server saw its log
        oom(env)
        go(env)
    finally:
        os.umask(old)
    assert oct(os.stat(env["judge"]).st_mode & 0o777) == "0o700"
    logs = sorted(env["judge"].glob("*.log"))
    assert logs and all(oct(os.stat(f).st_mode & 0o777) == "0o600" for f in logs)  # after the failure too


def marker_seen(e):
    return json.loads(e["ready"].read_text())


@pytest.mark.parametrize("metrics, reset_status, ok", [
    (False, 404, False),  # no counter and no reset: nothing shows any measurement paid for its prefill
    (False, 200, True),   # the reset answered
    (True, 404, True),    # the counter shows no cache hit (vLLM without VLLM_SERVER_DEV_MODE)
])
def test_an_overlap_retry_counts_only_with_evidence_its_prefill_wasnt_cached(env, metrics, reset_status, ok):
    lane = subprocess.Popen(SLEEP)
    try:
        Fake.cfg.update(metrics=metrics, reset_status=reset_status)
        state = {"left": 1}

        def lane_takes_a_request(body):
            if is_timed(body) and state["left"]:
                state["left"] -= 1
                env["gpu"]["procs"] = [GpuProcess(lane.pid, "VLLM::EngineCore", None)]
                time.sleep(0.1)
                env["gpu"]["procs"] = []
        Fake.cfg["on_request"] = lane_takes_a_request
        bar = go(env)
        if ok:
            assert bar["kind"] == "vllm" and bar["contexts"][0]["discarded"] == 1 and bar["vllm"]["attempts"] == []
        else:
            # Not even a first measurement can be shown cold (a custom server may cache any block
            # size), so every attempt fails.
            assert bar["kind"] == "failed" and len(bar["vllm"]["attempts"]) == env["s"].retries + 1
            assert all("can't be shown to have paid" in a for a in bar["vllm"]["attempts"])
    finally:
        lane.kill()
        lane.wait()


def test_a_summary_that_cant_be_written_leaves_the_previous_pair(env, monkeypatch):
    go(env)
    before = env["out"].read_bytes(), (env["judge"] / "timed.json").read_bytes()
    env["s"].speed_bar = 30.0  # a new result with other tokens
    real = speedbar.publish_text

    def full_disk(path, text, **kw):
        if Path(path) == env["out"]:
            raise OSError(28, "No space left on device")
        real(path, text, **kw)
    monkeypatch.setattr(speedbar, "publish_text", full_disk)
    with pytest.raises(OSError, match="No space"):
        go(env)
    assert (env["out"].read_bytes(), (env["judge"] / "timed.json").read_bytes()) == before


def test_tokens_that_cant_be_written_put_the_previous_summary_back(env, monkeypatch):
    go(env)
    before = env["out"].read_bytes(), (env["judge"] / "timed.json").read_bytes()
    env["s"].speed_bar = 30.0
    real = speedbar.publish_text

    def full_disk(path, text, **kw):
        if Path(path).name == "timed.json":
            raise OSError(28, "No space left on device")
        real(path, text, **kw)
    monkeypatch.setattr(speedbar, "publish_text", full_disk)
    with pytest.raises(OSError, match="is as it was"):
        go(env)
    assert (env["out"].read_bytes(), (env["judge"] / "timed.json").read_bytes()) == before
    monkeypatch.undo()
    # A first run whose tokens can't be written leaves no summary at all.
    env["out"].unlink()
    (env["judge"] / "timed.json").unlink()
    monkeypatch.setattr(speedbar, "publish_text", full_disk)
    with pytest.raises(OSError):
        go(env)
    assert not env["out"].exists()


def test_a_failed_result_removes_the_tokens_of_the_bar_it_replaces(env):
    go(env)
    oom(env)
    assert go(env)["kind"] == "failed"
    assert json.loads(env["out"].read_text())["kind"] == "failed" and not (env["judge"] / "timed.json").exists()


def reports(e):
    return sorted(f.name for f in e["tmp"].iterdir() if f.name.startswith("vllm-decode"))


def test_a_profile_run_never_replaces_an_earlier_report_or_any_other_file(env):
    report = env["profile"].with_name(env["profile"].name + ".nsys-rep")
    report.write_text("previous report")
    env["profile"].write_text("someone's notes")  # the bare path
    env["s"].profile_command = [sys.executable, "-c", "raise SystemExit(1)", "{served_name}", "{profile}"]
    bar = go(env)
    assert bar["kind"] == "vllm" and "the profiled run failed" in bar["profile"]["error"]
    assert reports(env) == ["vllm-decode", "vllm-decode.nsys-rep"]  # nothing added, nothing changed
    assert report.read_text() == "previous report" and env["profile"].read_text() == "someone's notes"
    env["s"].profile_command = stand_in(env["ready"], report=True)
    bar = go(env)
    new = Path(bar["profile"]["path"])
    assert new.read_text() == "rep" and new.name not in ("vllm-decode", "vllm-decode.nsys-rep")
    assert report.read_text() == "previous report" and env["profile"].read_text() == "someone's notes"
    assert reports(env) == sorted(["vllm-decode", "vllm-decode.nsys-rep", new.name])


def test_a_gpu_process_that_arrives_while_vllm_starts_isnt_taken_for_the_server(env):
    stranger = subprocess.Popen(SLEEP)
    try:
        def listing():
            m = marker(env["ready"])
            return [GpuProcess(m["pid"], "VLLM::EngineCore", 1000), GpuProcess(stranger.pid, "python3", 500)] if m else []
        env["s"].gpu_query = listing
        with pytest.raises(Stop, match=f"pid {stranger.pid} \\(python3, 500 MiB\\)"):
            go(env)
        assert not [b for b in Fake.cfg["bodies"] if is_timed(b)] and stranger.poll() is None
        # Once it leaves, the measurements go ahead with the server's own processes allowed.
        state = {"stranger": True}

        def leaves():
            m = marker(env["ready"])
            if not m:
                return []
            if state["stranger"]:
                threading.Timer(0.1, lambda: state.__setitem__("stranger", False)).start()
            return [GpuProcess(m["pid"], "VLLM::EngineCore", 1000)] + (
                [GpuProcess(stranger.pid, "python3", 500)] if state["stranger"] else [])
        env["s"].gpu_query = leaves
        env["s"].idle_timeout_s = 5
        assert go(env)["kind"] == "vllm"
    finally:
        stranger.kill()
        stranger.wait()


def test_gpu_processes_none_of_which_is_the_server_stop_the_speed_bar(env):
    stranger = subprocess.Popen(SLEEP)
    try:
        env["s"].gpu_query = lambda: [GpuProcess(stranger.pid, "VLLM::EngineCore", 1000)] if serving(env["ready"]) else []
        with pytest.raises(Stop, match=f"no GPU process belongs to the vLLM server.*pid {stranger.pid}"):
            go(env)
        assert not [b for b in Fake.cfg["bodies"] if is_timed(b)] and stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait()


ENGINE = """import subprocess, sys, time
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])
print(child.pid, flush=True)
time.sleep(600)
"""


def test_the_engine_in_a_container_is_found_by_the_launchs_served_name(env):
    # In a container, vLLM's engine is no descendant of the command (docker run, docker exec): it is a
    # child of the `vllm serve` process whose arguments hold the launch's served name (spark-5,
    # 2026-12-03: VLLM::EngineCore's parent is `vllm serve ... --served-model-name ...`). Another GPU
    # job in the same container holds no such name and is waited for.
    started = {}
    neighbour = subprocess.Popen(SLEEP)

    def listing():
        m = marker(env["ready"])
        if not m:
            return []
        if m["pid"] not in started:  # "vllm serve <name>" in its container, its engine a child of it
            serve = subprocess.Popen([sys.executable, "-c", ENGINE, "serve", m["name"]], stdout=subprocess.PIPE, text=True)
            started[m["pid"]] = (serve, int(serve.stdout.readline()))
        engine = started[m["pid"]][1]
        return [GpuProcess(engine, "VLLM::EngineCore", 1000)] + list(env["gpu"]["procs"])
    env["s"].gpu_query = listing
    try:
        env["gpu"]["procs"] = [GpuProcess(neighbour.pid, "python3", 200)]
        with pytest.raises(Stop, match=f"pid {neighbour.pid} \\(python3, 200 MiB\\)"):  # waited for, never allowed
            go(env)
        assert not [b for b in Fake.cfg["bodies"] if is_timed(b)] and neighbour.poll() is None
        env["gpu"]["procs"] = []
        assert go(env)["kind"] == "vllm"
    finally:
        neighbour.kill()
        neighbour.wait()
        for serve, engine in started.values():
            os.kill(engine, 9)
            serve.kill()
            serve.wait()


def test_launch_processes_are_the_command_tree_and_the_tree_under_the_served_name():
    tree = subprocess.Popen([sys.executable, "-c", ENGINE], stdout=subprocess.PIPE, text=True)
    named = subprocess.Popen([sys.executable, "-c", ENGINE, "--served-model-name", "sparkforge-speedbar-abc123"],
                             stdout=subprocess.PIPE, text=True)
    other = subprocess.Popen([sys.executable, "-c", ENGINE, "sparkforge-speedbar-abc1234"], stdout=subprocess.PIPE,
                             text=True)
    joined = subprocess.Popen([sys.executable, "-c", ENGINE, "--served-model-name=sparkforge-speedbar-abc123"],
                              stdout=subprocess.PIPE, text=True)
    longer = subprocess.Popen([sys.executable, "-c", ENGINE, "--served-model-name=sparkforge-speedbar-abc1234"],
                              stdout=subprocess.PIPE, text=True)
    procs = (tree, named, other, joined, longer)
    kids = []
    try:
        kids = [int(x.stdout.readline()) for x in procs]
        got = speedbar.launch_processes(tree.pid, "sparkforge-speedbar-abc123")
        assert {tree.pid, kids[0], named.pid, kids[1], joined.pid, kids[3]} <= got  # either way vLLM takes it
        assert not {other.pid, kids[2], longer.pid, kids[4], os.getpid()} & got  # a longer name isn't this one
    finally:
        for k in kids:
            os.kill(k, 9)
        for x in procs:
            x.kill()
            x.wait()


def test_the_checkpoint_is_launched_and_identified_by_the_path_it_had_at_the_start(env):
    a = fake_checkpoint(env["tmp"] / "rev-a")
    b = fake_checkpoint(env["tmp"] / "rev-b")
    (b / "model.safetensors").write_bytes((b / "model.safetensors").read_bytes()[:-1] + b"\x01")
    current = env["tmp"] / "current"
    current.symlink_to(a)
    switched = []

    base = env["s"].gpu_query

    def listing():  # the first look at the GPU (the idle wait before vLLM starts) switches the link
        if not switched:
            current.unlink()
            current.symlink_to(b)
            switched.append(1)
        return base()
    env["s"].gpu_query = listing
    env["ckpt"] = current
    bar = go(env)
    assert bar["kind"] == "vllm" and bar["checkpoint_identity"] == checkpoint_identity(a)["sha256"]
    assert diagnostics(env)["attempts"][0]["argv"][5] == str(a.resolve())  # {checkpoint}: rev-a, as hashed
    assert read_timed(env)["checkpoint_identity"] == checkpoint_identity(a)["sha256"]


def test_a_checkpoint_that_changes_while_it_is_measured_publishes_nothing(env):
    def rewrite(body):
        if is_timed(body):
            w = env["ckpt"] / "model.safetensors"
            w.write_bytes(w.read_bytes()[:-1] + b"\x07")
    Fake.cfg["on_request"] = rewrite
    # The next launch's check of what the server sees, or the final check, catches it.
    with pytest.raises(Stop, match="changed while the speed bar ran|sees another checkpoint"):
        go(env)
    assert not env["out"].exists() and not (env["judge"] / "timed.json").exists()
    assert reports(env) == []  # a report the profiled launch began is this run's, and nothing names it


# --- codex-review cycle 2 on PR #102 -------------------------------------------------------------

def test_a_gpu_run_without_nvidia_smi_measures_nothing(env, monkeypatch):
    monkeypatch.setenv("PATH", str(env["tmp"]))  # no nvidia-smi
    monkeypatch.setattr(gpu_module, "compute_processes", REAL_COMPUTE_PROCESSES)
    env["s"].gpu_query = None
    with pytest.raises(GpuQueryError, match="isn't on PATH"):
        go(env)
    assert Fake.cfg["bodies"] == [] and not env["ready"].exists() and not env["out"].exists()


def test_concurrent_publications_leave_a_matching_pair(env, monkeypatch):
    bar_a, text_a = speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=texts(4), fixed=FIXED,
                                 judge_out=env["judge"], profile=None)
    env["s"].speed_bar = 30.0
    bar_b, text_b = speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=texts(4), fixed=FIXED,
                                 judge_out=env["judge"], profile=None)
    assert text_a != text_b
    real = speedbar.publish_text
    a_wrote_summary = threading.Event()

    def slow(path, text, **kw):
        real(path, text, **kw)
        if Path(path) == env["out"] and json.loads(text)["timed_sha256"] == bar_a["timed_sha256"]:
            a_wrote_summary.set()
            time.sleep(0.3)  # run B tries to publish here, between A's summary and A's tokens
    monkeypatch.setattr(speedbar, "publish_text", slow)
    ta = threading.Thread(target=speedbar.publish, args=(env["out"], env["judge"], bar_a, text_a))
    ta.start()
    a_wrote_summary.wait(5)
    speedbar.publish(env["out"], env["judge"], bar_b, text_b)
    ta.join()
    live = (env["judge"] / "timed.json").read_bytes()
    assert json.loads(env["out"].read_text())["timed_sha256"] == hashlib.sha256(live).hexdigest()


def test_a_failed_publication_after_a_profile_leaves_the_previous_report_matching_its_digest(env, monkeypatch):
    first = go(env)
    old = Path(first["profile"]["path"])
    real = speedbar.publish_text

    def full_disk(path, text, **kw):
        if Path(path) == env["out"]:
            raise OSError(28, "No space left on device")
        real(path, text, **kw)
    monkeypatch.setattr(speedbar, "publish_text", full_disk)
    with pytest.raises(OSError):
        go(env)
    kept = json.loads(env["out"].read_text())["profile"]
    assert kept["path"] == str(old)
    assert hashlib.sha256(old.read_bytes()).hexdigest() == kept["sha256"]
    assert reports(env) == [old.name]  # the failed run's own report, which nothing names, is gone


def cli(e, *extra):
    from sparkforge_harness.__main__ import main
    prompts = e["tmp"] / "timed-texts.json"
    if not prompts.exists():
        prompts.write_text(json.dumps(texts(4)))
    return main(["speedbar", str(e["ckpt"]), "--out", str(e["out"]), "--judge-out", str(e["judge"]),
                 "--timed-prompts", str(prompts), "--vllm-port", str(e["port"]), *extra])


def test_a_custom_bench_command_needs_its_own_profile_command(env, capsys):
    with pytest.raises(SystemExit) as e:
        cli(env, "--vllm-command", json.dumps(stand_in(env["ready"])))
    assert e.value.code == 2 and "--vllm-command needs --vllm-profile-command" in capsys.readouterr().err
    assert not env["ready"].exists()


@pytest.mark.parametrize("via_link", [False, True])
def test_an_out_path_that_is_the_timed_prompts_is_refused(env, capsys, via_link):
    prompts = env["tmp"] / "timed-texts.json"
    prompts.write_text(json.dumps(texts(4)))
    before = prompts.read_bytes()
    out = prompts
    if via_link:
        out = env["tmp"] / "link.json"
        out.symlink_to(prompts)
    env["out"] = out
    assert cli(env, "--no-profile") == 2
    assert "would overwrite" in capsys.readouterr().err and prompts.read_bytes() == before


# --- codex-review cycle 3 on PR #102 -------------------------------------------------------------

def test_a_container_with_another_revision_at_the_hosts_own_path_gets_no_prompt(env):
    # The server reports the host's path, but its filesystem (a container's) has other weights there.
    view = env["tmp"] / "container-fs"
    shutil.copytree(env["ckpt"], view)
    w = view / "model.safetensors"
    w.write_bytes(w.read_bytes()[:-1] + b"\x09")
    env["s"].python = env["s"].python + ["--view", str(view)]
    with pytest.raises(Stop, match="sees another checkpoint at .*ckpt"):
        go(env)
    assert Fake.cfg["bodies"] == [] and not env["out"].exists()


def test_a_credential_in_an_option_value_is_refused_by_the_cli_before_anything_runs(env, capsys):
    cmd = ["docker", "run", f"--env=HF_TOKEN={SENTINEL}", "img", "vllm", "serve", "{checkpoint}", "{served_name}"]
    assert speedbar.secret_args(cmd) == [f"--env=HF_TOKEN={SENTINEL}"]
    with pytest.raises(SystemExit) as e:
        cli(env, "--vllm-command", json.dumps(cmd), "--no-profile")
    err = capsys.readouterr()
    assert e.value.code == 2 and "carries a credential" in err.err and SENTINEL not in err.err + err.out
    assert not env["judge"].exists() and not env["ready"].exists()


def test_a_launch_template_can_come_from_a_file_off_the_command_line(tmp_path):
    from sparkforge_harness.__main__ import json_argv
    f = tmp_path / "cmd.json"
    f.write_text(json.dumps(["vllm", "serve", "{checkpoint}"]))
    assert json_argv(f"@{f}") == ["vllm", "serve", "{checkpoint}"] and json_argv('["a"]') == ["a"]


def test_an_api_key_in_the_servers_environment_is_refused_before_anything_runs(env, monkeypatch):
    env["s"].env = dict(os.environ, VLLM_API_KEY=SENTINEL)
    with pytest.raises(Stop, match="unset VLLM_API_KEY") as e:
        go(env)
    assert SENTINEL not in str(e.value) and not env["ready"].exists() and not env["out"].exists()
    env["s"].env = None  # the harness's own environment is what the server inherits then
    monkeypatch.setenv("VLLM_API_KEY", SENTINEL)
    with pytest.raises(Stop, match="unset VLLM_API_KEY"):
        go(env)
    assert not env["ready"].exists()


def test_a_server_that_wants_a_key_stops_the_run_and_is_never_sent_one(env):
    # Started with --api-key from somewhere the harness can't see (a container's own environment):
    # the harness sends no key to whatever answers, and doesn't retry against it.
    Fake.cfg["api_key"] = "configured-elsewhere"
    with pytest.raises(Stop, match="wants an API key"):
        go(env)
    assert Fake.cfg["auth_seen"] == [] and Fake.cfg["bodies"] == []
    assert len(diagnostics(env)["attempts"]) == 1 and not env["out"].exists()


def test_no_request_ever_carries_an_authorization_header(env):
    assert go(env)["kind"] == "vllm" and Fake.cfg["auth_seen"] == []


def test_an_out_inside_the_judge_directory_is_refused(env, capsys):
    env["out"] = env["judge"] / "timed.json"
    with pytest.raises(SystemExit) as e:
        cli(env, "--no-profile")
    assert e.value.code == 2 and "--out must be outside --judge-out" in capsys.readouterr().err
    assert not env["ready"].exists()


def test_a_publication_killed_between_the_files_leaves_a_mark_the_oracle_honours(env, monkeypatch):
    go(env)
    marker = env["judge"] / timed_mod.PUBLISHING
    assert not marker.exists()
    env["s"].speed_bar = 30.0
    real = speedbar.publish_text

    def killed(path, text, **kw):
        if Path(path).name == "timed.json":
            raise KeyboardInterrupt  # stands in for a kill between the two replacements
        real(path, text, **kw)
    monkeypatch.setattr(speedbar, "publish_text", killed)
    with pytest.raises(KeyboardInterrupt):
        go(env)
    assert marker.exists()
    monkeypatch.undo()
    go(env)  # a completed publication clears it
    assert not marker.exists()


def test_a_profiled_run_another_gpu_process_overlaps_keeps_no_report(env):
    stranger = subprocess.Popen(SLEEP)
    try:
        seen = {"timed": 0}

        def arrives(body):
            if is_timed(body):
                seen["timed"] += 1
                if seen["timed"] == 5:  # the profiled sequence, after the four measured ones
                    env["gpu"]["procs"] = [GpuProcess(stranger.pid, "python3", 300)]
                    time.sleep(0.1)
        Fake.cfg["on_request"] = arrives
        bar = go(env)
        assert bar["kind"] == "vllm" and "overlapped" in bar["profile"]["error"]
        assert reports(env) == [] and stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait()


def test_a_link_at_a_judge_output_path_is_refused_and_its_target_left_alone(env):
    speedbar.prepare_judge(env["judge"])  # speedbar's own judge directory, from an earlier run
    target = env["tmp"] / "service-config.json"
    target.write_text("shared")
    target.chmod(0o640)
    (env["judge"] / "speedbar-diagnostics.json").symlink_to(target)
    with pytest.raises(OSError, match="isn't a regular file"):
        go(env)
    assert target.read_text() == "shared" and oct(target.stat().st_mode & 0o777) == "0o640"
    assert reports(env) == []  # measured and profiled, but nothing will name that report


class LateFlush(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        for i in (1, 2, 3):
            ch = {"text": "x", "token_ids": [i], "logprobs": {"token_logprobs": [-1.0]}}
            self.wfile.write(f"data: {json.dumps({'choices': [ch]})}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.02)
        time.sleep(0.4)  # then a text-only flush with no token
        ch = {"text": "!", "token_ids": [], "logprobs": {"token_logprobs": []}}
        self.wfile.write(f"data: {json.dumps({'choices': [ch]})}\n\n".encode())
        self.wfile.write(f"data: {json.dumps({'usage': {'completion_tokens': 3}})}\n\ndata: [DONE]\n\n".encode())
        self.close_connection = True

    def log_message(self, *a):
        pass


def test_a_text_only_flush_after_the_last_token_isnt_timed():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), LateFlush)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        r = complete(f"http://127.0.0.1:{srv.server_address[1]}", "m", [1, 2], 3)
    finally:
        srv.shutdown()
    assert r["tokens"] == [1, 2, 3] and len(r["chunk_times_s"]) == 3 and r["e2e_s"] < 0.3


def test_publication_takes_one_lock_per_file_even_when_the_lock_paths_coincide(env):
    # The CLI refuses an --out inside --judge-out; publish itself still mustn't wait forever on a
    # second flock of the same lock file.
    bar, text = speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=texts(4), fixed=FIXED,
                             judge_out=env["judge"], profile=None)
    t = threading.Thread(target=speedbar.publish, args=(env["judge"] / "timed.json", env["judge"], bar, text), daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive()


# --- codex-review cycle 1 after the budget reset on PR #102 --------------------------------------

def test_a_failed_retry_after_an_interrupted_publication_keeps_the_mark(env, monkeypatch):
    go(env)
    marker = env["judge"] / timed_mod.PUBLISHING
    env["s"].speed_bar = 30.0
    real = speedbar.publish_text

    def killed(path, text, **kw):
        if Path(path).name == "timed.json":
            raise KeyboardInterrupt
        real(path, text, **kw)
    monkeypatch.setattr(speedbar, "publish_text", killed)
    with pytest.raises(KeyboardInterrupt):
        go(env)
    assert marker.exists()  # the summary is the new run's, timed.json the old one's

    for fail in ("speedbar.json", "timed.json"):  # the retry fails before, then after, the summary
        def failing(path, text, **kw):
            if Path(path).name == fail:
                raise OSError("disk full")
            real(path, text, **kw)
        monkeypatch.setattr(speedbar, "publish_text", failing)
        with pytest.raises(OSError):
            go(env)
        assert marker.exists(), fail  # what's on disk still may not match, so the oracle must still refuse it
    monkeypatch.undo()
    go(env)
    assert not marker.exists()


@pytest.mark.parametrize("fail", ["speedbar.json", "timed.json"])
def test_a_failed_publication_with_no_mark_before_it_leaves_none(env, monkeypatch, fail):
    go(env)
    real = speedbar.publish_text

    def failing(path, text, **kw):
        if Path(path).name == fail:
            raise OSError("disk full")
        real(path, text, **kw)
    monkeypatch.setattr(speedbar, "publish_text", failing)
    with pytest.raises(OSError):
        go(env)
    assert not (env["judge"] / timed_mod.PUBLISHING).exists()  # the previous pair is untouched or back, and matches


def test_a_lock_that_cant_be_opened_still_removes_this_runs_report(env):
    ro = env["tmp"] / "ro"
    ro.mkdir()
    env["out"] = ro / "speedbar.json"
    ro.chmod(0o500)  # the summary's lock beside it can't be created
    try:
        with pytest.raises(OSError):
            go(env)
    finally:
        ro.chmod(0o700)
    assert reports(env) == [] and not env["out"].exists()


def _within(seconds, fn):
    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - handed back to the test
            box["error"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), "blocked"
    return box


def test_a_fifo_at_a_lock_path_is_refused_without_blocking(env):
    bar, text = speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=texts(4), fixed=FIXED,
                             judge_out=env["judge"], profile=None)
    fifo = env["judge"] / ".timed.json.lock"
    os.mkfifo(fifo, 0o600)
    box = _within(10, lambda: speedbar.publish(env["out"], env["judge"], bar, text))
    assert isinstance(box.get("error"), OSError) and "isn't a regular file" in str(box["error"])
    assert stat.S_ISFIFO(os.lstat(fifo).st_mode) and not env["out"].exists()


def test_a_private_key_in_an_option_value_from_a_template_file_is_refused(env, capsys):
    cmd = ["docker", "run", f"--env=PRIVATE_KEY={SENTINEL}", "img", "vllm", "serve", "{checkpoint}", "{served_name}"]
    f = env["tmp"] / "cmd.json"
    f.write_text(json.dumps(cmd))
    with pytest.raises(SystemExit) as e:
        cli(env, "--vllm-command", f"@{f}", "--no-profile")
    err = capsys.readouterr()
    assert e.value.code == 2 and "carries a credential" in err.err and SENTINEL not in err.err + err.out
    assert not env["judge"].exists() and not env["ready"].exists()
    for bad in (["SIGNING_KEY=x"], ["--private-key", "x"], ["--auth-key=x"], ["-e", "DEPLOY_KEYS=x"]):
        assert speedbar.secret_args(bad), bad
    # Inherited by name, and options naming key files, are fine.
    assert speedbar.secret_args(["-e", "PRIVATE_KEY", "--ssl-keyfile", "k", "--key-file=k"]) == []


def test_idleness_between_polls_is_recorded_as_sampled(env):
    stranger = subprocess.Popen(SLEEP)
    env["s"].watch_poll_s = 30.0  # no sample lands inside a request, only at its start and end
    try:
        def flickers(body):  # a GPU job starts and exits while one timed prefix decodes
            if is_timed(body):
                env["gpu"]["procs"] = [GpuProcess(stranger.pid, "python3", 300)]
                time.sleep(0.05)
                env["gpu"]["procs"] = []
        Fake.cfg["on_request"] = flickers
        bar = go(env)
    finally:
        stranger.kill()
        stranger.wait()
    assert bar["kind"] == "vllm"  # what the samples can't see is accepted, and said to be sampled:
    assert bar["gpu_idle"] == {"evidence": "sampled", "source": "nvidia-smi --query-compute-apps", "poll_s": 30.0,
                               "interval_level": False}
    assert json.loads(env["out"].read_text())["gpu_idle"]["evidence"] == "sampled"


# --- codex-review cycle 2 after the budget reset on PR #102 --------------------------------------

def test_a_server_reachable_beyond_loopback_gets_no_prompt(env):
    if not speedbar.local_addresses():
        pytest.skip("this host has no address but loopback")
    Fake.cfg["bind"] = "0.0.0.0"  # docker -p PORT:PORT, or vllm serve --host 0.0.0.0
    with pytest.raises(Stop, match="not only on loopback"):
        go(env)
    assert Fake.cfg["bodies"] == [] and not serving(env["ready"]) and not env["out"].exists()  # stopped


def test_the_profiled_launch_is_checked_for_exposure_too(env):
    calls = []

    def addresses():  # the measuring launch listens on loopback only; the profiled one doesn't
        calls.append(1)
        return [] if len(calls) == 1 else ["127.0.0.1"]
    env["s"].host_addresses = addresses
    with pytest.raises(Stop, match="not only on loopback"):
        go(env)
    # the four timed prefixes were measured; the profiled server got no prompt at all
    assert len(calls) == 2 and sum(map(is_timed, Fake.cfg["bodies"])) == 4
    assert not serving(env["ready"]) and reports(env) == [] and not env["out"].exists()


def test_local_addresses_leave_out_loopback_and_a_loopback_listener_is_not_reachable_on_them():
    addrs = speedbar.local_addresses()
    assert not any(a.startswith("127.") or a == "::1" for a in addrs)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        assert speedbar.reachable_on(sock.getsockname()[1], addrs) == []
        assert speedbar.reachable_on(sock.getsockname()[1], ["127.0.0.1"]) == ["127.0.0.1"]


def test_a_judge_directory_holding_another_summarys_tokens_is_refused(env, capsys):
    a = env["out"]
    go(env)
    timed_before = (env["judge"] / "timed.json").read_bytes()
    assert json.loads(timed_before)["summary"] == str(a.resolve())
    assert json.loads(a.read_text())["timed_sha256"] == hashlib.sha256(timed_before).hexdigest()
    env["out"] = env["tmp"] / "b.json"
    with pytest.raises(OSError, match="another summary"):
        go(env)
    assert (env["judge"] / "timed.json").read_bytes() == timed_before and not env["out"].exists()
    # The CLI refuses it before running anything.
    ready_before = env["ready"].exists()
    assert cli(env, "--no-profile") == 2 and env["ready"].exists() == ready_before and "another summary" in capsys.readouterr().err
    a.unlink()  # once that summary is gone, the directory can be reused
    go(env)
    assert json.loads((env["judge"] / "timed.json").read_text())["summary"] == str(env["out"].resolve())


def test_a_symlinked_judge_directory_is_refused_and_its_target_left_alone(env):
    shared = env["tmp"] / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    (shared / "timed.json").write_text("someone else's")
    env["judge"].symlink_to(shared)
    with pytest.raises(OSError, match="is a link"):
        go(env)
    assert oct(shared.stat().st_mode & 0o777) == "0o755" and sorted(os.listdir(shared)) == ["timed.json"]
    assert (shared / "timed.json").read_text() == "someone else's" and not env["ready"].exists()


def test_a_fifo_at_the_summary_path_is_refused_without_blocking_and_the_locks_are_released(env):
    import fcntl
    bar, text = speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=texts(4), fixed=FIXED,
                             judge_out=env["judge"], profile=None)
    os.mkfifo(env["out"], 0o600)
    box = _within(10, lambda: speedbar.publish(env["out"], env["judge"], bar, text))
    assert isinstance(box.get("error"), OSError) and "regular file" in str(box["error"])
    assert stat.S_ISFIFO(os.lstat(env["out"]).st_mode) and not (env["judge"] / "timed.json").exists()
    for lock in (env["out"].with_name(f".{env['out'].name}.lock"), env["judge"] / ".timed.json.lock"):
        with open(lock, "rb") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises if still held


def test_a_credential_in_a_shell_body_from_a_template_file_is_refused(env, capsys):
    body = f"export HF_TOKEN={SENTINEL}; exec vllm serve {{checkpoint}} --served-model-name {{served_name}}"
    f = env["tmp"] / "cmd.json"
    f.write_text(json.dumps(["sh", "-c", body]))
    with pytest.raises(SystemExit) as e:
        cli(env, "--vllm-command", f"@{f}", "--no-profile")
    err = capsys.readouterr()
    assert e.value.code == 2 and "carries a credential" in err.err and SENTINEL not in err.err + err.out
    assert not env["judge"].exists() and not env["ready"].exists()
    for bad in (f"HF_TOKEN={SENTINEL} vllm serve m", f"vllm serve m --api-key {SENTINEL}", f"x;PRIVATE_KEY='{SENTINEL}'"):
        assert speedbar.secret_args(["bash", "-c", bad]) == ["bash", "-c", bad][2:], bad
    # A body that passes credentials through, and one that only looks alike, is fine.
    assert speedbar.secret_args(["sh", "-c", "exec vllm serve m --tokenizer t --max-num-batched-tokens 8 "
                                             "--ssl-keyfile k"]) == []


@pytest.mark.parametrize("mode", ["null_logprob", "nan_logprob"])
def test_a_token_logprob_that_isnt_a_finite_number_fails_the_measurement(env, mode):
    Fake.cfg["mode"] = mode
    bar = go(env)
    assert bar["kind"] == "failed" and len(bar["vllm"]["attempts"]) == env["s"].retries + 1
    assert all("finite number" in a for a in bar["vllm"]["attempts"]), bar["vllm"]["attempts"]
    assert not (env["judge"] / "timed.json").exists()


# --- codex-review cycle 3 after the budget reset on PR #102 --------------------------------------

def test_a_hub_id_as_the_served_root_is_refused_before_anything_runs(env, monkeypatch):
    env["s"].served_root = "org/model"  # names no revision: the cache's default ref may not be what was loaded
    with pytest.raises(Stop, match="--vllm-root must be the absolute path"):
        go(env)
    assert not env["ready"].exists() and Fake.cfg["bodies"] == []
    # The identity read refuses a relative root too, even one that exists from where it runs.
    monkeypatch.chdir(env["ckpt"].parent)
    with pytest.raises(speedbar.Failure):
        speedbar.served_identity(env["s"].python, env["ckpt"].name)
    assert speedbar.served_identity(env["s"].python, str(env["ckpt"]))["sha256"] == checkpoint_identity(env["ckpt"])["sha256"]


@pytest.mark.parametrize("extra", [["--host", "0.0.0.0"], ["--host=::"]])
def test_a_template_binding_beyond_loopback_is_refused_before_launch(env, extra):
    env["s"].command = stand_in(env["ready"], extra=extra)
    with pytest.raises(Stop, match="listen beyond loopback"):
        go(env)
    assert not env["ready"].exists()


def test_published_container_ports_must_name_loopback():
    run = ["docker", "run", "--rm", "img", "vllm", "serve", "{checkpoint}", "--host", "0.0.0.0"]
    h = ["--network", "host"]
    assert speedbar.exposing_args(["docker", "run", *h, "-p", "8000:8000", "img"]) == ["-p"]
    assert speedbar.exposing_args(["podman", "run", "--net=host", "--publish=8000:8000", "-P", "img"]) == [
        "--publish=8000:8000", "-P"]
    assert speedbar.exposing_args(["docker", "run", "--network=host", "-p0.0.0.0:8000:8000", "img"]) == [
        "-p0.0.0.0:8000:8000"]
    assert speedbar.exposing_args(["docker", "run", *h, "-p", "127.0.0.1:8000:8000", "img", "vllm", "serve", "m",
                                   "--host", "127.0.0.1"]) == []
    # IPv6 loopback isn't where the harness connects (127.0.0.1).
    assert speedbar.exposing_args(["docker", "run", *h, "--publish", "[::1]:8000:8000", "img"]) == ["--publish"]
    # On a bridge network a peer container reaches the server directly, whatever the host mapping.
    assert speedbar.exposing_args(["docker", "run", "-p", "127.0.0.1:8000:8000", "img", "vllm", "serve", "m",
                                   "--host", "127.0.0.1"]) == ["docker without --network host"]
    assert speedbar.exposing_args(run) == ["--host", "docker without --network host"]
    # nsys's -p isn't a container port, and the default commands pass.
    assert speedbar.exposing_args(["nsys", "profile", "-p", "range@x", "vllm", "serve", "m"]) == []
    assert speedbar.exposing_args(speedbar.DEFAULT_COMMAND) == speedbar.exposing_args(speedbar.DEFAULT_PROFILE_COMMAND) == []


def test_reachability_is_checked_before_the_slow_identity_read(env):
    env["s"].host_addresses = lambda: ["127.0.0.1"]
    with pytest.raises(Stop, match="not only on loopback"):
        go(env)
    assert "served_identity" not in diagnostics(env)["attempts"][0] and Fake.cfg["bodies"] == []


def test_an_attached_docker_env_credential_is_refused(env, capsys):
    cmd = ["docker", "run", f"-eAPI_KEY={SENTINEL}", "img", "vllm", "serve", "{checkpoint}", "{served_name}"]
    f = env["tmp"] / "cmd.json"
    f.write_text(json.dumps(cmd))
    with pytest.raises(SystemExit) as e:
        cli(env, "--vllm-command", f"@{f}", "--no-profile")
    err = capsys.readouterr()
    assert e.value.code == 2 and "carries a credential" in err.err and SENTINEL not in err.err + err.out
    assert not env["judge"].exists() and not env["ready"].exists()
    assert speedbar.secret_args(["-eHF_TOKEN=x", "-v/a:/b", "-eNCCL_DEBUG=INFO", "-e", "HF_TOKEN"]) == ["-eHF_TOKEN=x"]


def test_a_failed_marker_removal_after_publishing_keeps_the_report_the_summary_names(env, monkeypatch):
    real = Path.unlink

    def unlink(self, *a, **kw):
        if self.name == timed_mod.PUBLISHING:
            raise OSError("read-only now")
        return real(self, *a, **kw)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(speedbar.Published, match="remove it by hand"):
        go(env)
    monkeypatch.undo()
    bar = json.loads(env["out"].read_text())
    report = Path(bar["profile"]["path"])
    assert report.exists() and hashlib.sha256(report.read_bytes()).hexdigest() == bar["profile"]["sha256"]
    timed = (env["judge"] / "timed.json").read_bytes()
    assert bar["timed_sha256"] == hashlib.sha256(timed).hexdigest() and (env["judge"] / timed_mod.PUBLISHING).exists()


def test_a_timed_prefix_matching_the_repeated_warm_up_block_is_refused(env):
    # The warm-up repeats the fixed prompt [1, 5, 6, 7, 8] out to each context, so its first block is
    # 1 5 6 7 8 1 5 6 7 8 1 5 6 7 8 1; that block is cached before the first timed prefix arrives.
    block = " ".join(["5 6 7 8 1"] * 3)
    env["s"].contexts = [20, 24]  # contexts of a full block or more
    bad = [block + " " + " ".join(str(9000 + j) for j in range(30))] + texts(3)
    with pytest.raises(Stop, match="warm-up request"):
        speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=bad, fixed=FIXED, judge_out=env["judge"],
                     profile=None)
    assert not env["ready"].exists()


# --- codex-review cycle 1 after the second budget reset on PR #102 -------------------------------

WRAP = ("import os, subprocess, sys; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']); "
        "open(sys.argv[1], 'w').write(str(c.pid)); os.execv(sys.executable, [sys.executable, '-c'] + sys.argv[2:])")


def _gone(pid, within=10.0):
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_sigterm_mid_measurement_stops_and_reaps_the_server_and_its_children(env):
    childfile = env["tmp"] / "child.pid"
    env["s"].command = [sys.executable, "-c", WRAP, str(childfile)] + stand_in(env["ready"])[2:]
    env["s"].profile_command = None

    def term(body):  # the harness is signalled while a timed prefix decodes
        if is_timed(body):
            Fake.cfg["on_request"] = None
            os.kill(os.getpid(), signal.SIGTERM)
    Fake.cfg["on_request"] = term
    before = signal.getsignal(signal.SIGTERM)
    with speedbar.stop_on_signals():
        with pytest.raises(speedbar.Terminated):
            go(env)
    server_pid = marker_seen(env)["pid"]
    assert _gone(server_pid) and _gone(int(childfile.read_text()))
    deadline = time.monotonic() + 10
    while speedbar.listening(env["port"]) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not speedbar.listening(env["port"]) and not env["out"].exists()
    assert signal.getsignal(signal.SIGTERM) == before


def test_the_cli_turns_sigterm_into_an_orderly_exit(monkeypatch, capsys):
    import sparkforge_harness.__main__ as cli_mod
    seen = []

    def signalled(a):
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
        finally:
            seen.append("cleanup ran")
        return 0
    monkeypatch.setattr(cli_mod, "speedbar_main", signalled)
    before = signal.getsignal(signal.SIGTERM)
    rc = cli_mod.main(["speedbar", "ckpt", "--out", "o.json", "--judge-out", "j", "--timed-prompts", "t.json",
                       "--no-profile"])
    assert rc == 128 + signal.SIGTERM and seen == ["cleanup ran"] and signal.getsignal(signal.SIGTERM) == before
    assert "stopped by signal" in capsys.readouterr().err


def test_a_summary_path_holding_something_else_is_never_replaced_and_leaves_no_report(env):
    env["out"].write_bytes(b"\xff\xfe not a summary")
    with pytest.raises(OSError, match="isn't a speedbar summary"):
        go(env)
    assert env["out"].read_bytes() == b"\xff\xfe not a summary" and reports(env) == []


def test_the_checkpoints_config_as_out_is_refused_before_anything_runs(env, capsys):
    cfg = env["ckpt"] / "config.json"
    before = cfg.read_bytes()
    env["out"] = cfg
    assert cli(env, "--no-profile", "--speed-bar", "30") == 2
    assert "inside the checkpoint directory" in capsys.readouterr().err
    assert cfg.read_bytes() == before and not env["ready"].exists() and not env["judge"].exists()


def test_hard_linked_publication_locks_are_locked_once(env):
    bar, text = speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=texts(4), fixed=FIXED,
                             judge_out=env["judge"], profile=None)
    a = env["out"].with_name(f".{env['out'].name}.lock")
    a.write_text("")
    os.link(a, env["judge"] / ".timed.json.lock")
    box = _within(5, lambda: speedbar.publish(env["out"], env["judge"], bar, text))
    assert "error" not in box and env["out"].exists() and (env["judge"] / "timed.json").exists()


def test_a_quoted_shell_export_of_a_credential_is_refused(env, capsys):
    body = f'export "HF_TOKEN"={SENTINEL}; exec vllm serve {{checkpoint}} --served-model-name {{served_name}}'
    f = env["tmp"] / "cmd.json"
    f.write_text(json.dumps(["sh", "-c", body]))
    with pytest.raises(SystemExit) as e:
        cli(env, "--vllm-command", f"@{f}", "--no-profile")
    err = capsys.readouterr()
    assert e.value.code == 2 and "carries a credential" in err.err and SENTINEL not in err.err + err.out
    assert not env["ready"].exists()
    for bad in ('HF_"TOK"EN=x vllm serve m', "export HF_TOKEN='x", "export HF\\_TOKEN=x", "--api'-'key x y"):
        assert speedbar.secret_args(["bash", "-c", bad]), bad
    assert speedbar.secret_args(["sh", "-c", 'exec vllm serve "m" --tokenizer "t"']) == []


# --- codex-review cycle 2 after the second budget reset on PR #102 -------------------------------

LEGACY = {"kind": "none", "why": "no vLLM server was given", "gpu": None, "checkpoint_identity": "ab" * 32,
          "oracle_run": None, "prompts_sha256": None, "steps": 256,
          "contexts": [{"ctx": 4096, "tok_s": None, "why": "no vLLM server was given"}]}


def test_a_summary_from_the_previous_release_is_refreshed_in_place_and_kept_on_failure(env, monkeypatch):
    legacy = (json.dumps(LEGACY, indent=2) + "\n").encode()
    env["out"].write_bytes(legacy)
    real = speedbar.publish_text

    def failing(path, text, **kw):
        if Path(path).name == "timed.json":
            raise OSError("disk full")
        real(path, text, **kw)
    monkeypatch.setattr(speedbar, "publish_text", failing)
    with pytest.raises(OSError):
        go(env)
    assert env["out"].read_bytes() == legacy  # put back byte for byte
    monkeypatch.undo()
    assert go(env)["kind"] == "vllm" and json.loads(env["out"].read_text())["format"] == speedbar.FORMAT
    env["out"].write_text(json.dumps({"kind": "none", "contexts": []}))  # looks alike, isn't one
    with pytest.raises(OSError, match="isn't a speedbar summary"):
        go(env)


def test_a_server_in_another_network_namespace_gets_no_prompt(env):
    env["s"].same_network = lambda pid: False  # a container on a bridge, say
    with pytest.raises(Stop, match="another network namespace"):
        go(env)
    assert Fake.cfg["bodies"] == [] and not serving(env["ready"]) and not env["out"].exists()


def test_the_network_namespace_comparison_on_this_host():
    from sparkforge_harness import vllm_server
    if not Path("/proc/self/ns/net").exists():
        assert vllm_server.same_network(os.getpid()) is None  # no /proc: nothing to compare
        pytest.skip("no /proc on this host")
    assert vllm_server.same_network(os.getpid()) is True
    assert vllm_server._net_fingerprint("self") == vllm_server._net_fingerprint(str(os.getpid()))


def test_a_url_carrying_credentials_is_refused_from_a_template_file(env, capsys):
    cmd = ["docker", "run", "--network", "host", f"--env=HTTPS_PROXY=https://user:{SENTINEL}@proxy.example:8443",
           "img", "vllm", "serve", "{checkpoint}", "{served_name}"]
    f = env["tmp"] / "cmd.json"
    f.write_text(json.dumps(cmd))
    with pytest.raises(SystemExit) as e:
        cli(env, "--vllm-command", f"@{f}", "--no-profile")
    err = capsys.readouterr()
    assert e.value.code == 2 and "carries a credential" in err.err and SENTINEL not in err.err + err.out
    assert not env["ready"].exists()
    assert speedbar.secret_args(["--env=X=https://ghp_token@github.com/o/r", "sh", "-c", "curl https://u:p@h/x"]) == [
        "--env=X=https://ghp_token@github.com/o/r", "curl https://u:p@h/x"]
    assert speedbar.secret_args(["-e", "HTTPS_PROXY", "--env=HTTPS_PROXY=https://proxy.example:8443"]) == []


def test_sigterm_while_waiting_for_the_publication_lock_removes_the_report(env):
    import fcntl
    bar, text = speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=texts(4), fixed=FIXED,
                             judge_out=env["judge"], profile=env["profile"])
    report = Path(bar["profile"]["path"])
    assert report.exists()
    lock = env["out"].with_name(f".{env['out'].name}.lock")
    with open(lock, "a") as holder:  # another publisher holds the summary's lock
        fcntl.flock(holder, fcntl.LOCK_EX)
        threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
        with speedbar.stop_on_signals(), pytest.raises(speedbar.Terminated):
            speedbar.publish(env["out"], env["judge"], bar, text)
    assert not report.exists() and not env["out"].exists()


def test_an_interruption_after_the_summary_names_the_report_keeps_it(env, monkeypatch):
    real = speedbar.publish_text

    def interrupted(path, text, **kw):
        if Path(path).name == "timed.json":
            raise speedbar.Terminated(signal.SIGTERM)
        real(path, text, **kw)
    monkeypatch.setattr(speedbar, "publish_text", interrupted)
    with pytest.raises(speedbar.Terminated):
        go(env)
    bar = json.loads(env["out"].read_text())
    assert Path(bar["profile"]["path"]).exists() and (env["judge"] / timed_mod.PUBLISHING).exists()


def test_a_judge_directory_holding_another_tools_files_is_refused(env):
    env["judge"].mkdir(mode=0o700)
    (env["judge"] / "notes.txt").write_text("mine")
    with pytest.raises(OSError, match="isn't a speedbar judge directory"):
        go(env)
    assert os.listdir(env["judge"]) == ["notes.txt"] and not env["ready"].exists()


@pytest.mark.parametrize("fails", [False, True])
def test_another_tools_timed_json_is_never_replaced_or_deleted(env, fails):
    speedbar.prepare_judge(env["judge"])
    theirs = env["judge"] / "timed.json"
    theirs.write_text('{"steps": 3}')
    if fails:
        oom(env)  # every attempt fails, which would delete an earlier timed.json of speedbar's
    with pytest.raises(OSError, match="isn't speedbar's"):
        go(env)
    assert theirs.read_text() == '{"steps": 3}' and not env["out"].exists()


@pytest.mark.parametrize("command_extra, reset_status, kind", [
    ([], 404, "failed"),                             # nothing shows even the first prefill was cold
    ([], 200, "vllm"),                               # a reset before each measurement does
    (["--no-enable-prefix-caching"], 404, "vllm"),   # the command turns the cache off
])
def test_every_measurement_needs_evidence_of_a_cold_prefill(env, command_extra, reset_status, kind):
    Fake.cfg.update(metrics=False, reset_status=reset_status)
    if command_extra:
        env["s"].command = stand_in(env["ready"], extra=command_extra)
    bar = go(env)
    assert bar["kind"] == kind
    if kind == "failed":
        assert all("can't be shown to have paid" in a for a in bar["vllm"]["attempts"])


def test_with_the_cache_off_an_overlap_retry_needs_no_other_evidence(env):
    lane = subprocess.Popen(SLEEP)
    try:
        Fake.cfg.update(metrics=False, reset_status=404)
        env["s"].command = stand_in(env["ready"], extra=["--no-enable-prefix-caching"])
        state = {"left": 1}

        def lane_takes_a_request(body):
            if is_timed(body) and state["left"]:
                state["left"] -= 1
                env["gpu"]["procs"] = [GpuProcess(lane.pid, "VLLM::EngineCore", None)]
                time.sleep(0.1)
                env["gpu"]["procs"] = []
        Fake.cfg["on_request"] = lane_takes_a_request
        bar = go(env)
        assert bar["kind"] == "vllm" and bar["contexts"][0]["discarded"] == 1 and bar["vllm"]["attempts"] == []
    finally:
        lane.kill()
        lane.wait()


# --- Cycle 3/3 of the reset budget (a288949) ---------------------------------------------------------

def test_files_at_earlier_log_names_are_left_alone_and_each_run_writes_new_logs(env):
    speedbar.prepare_judge(env["judge"])  # speedbar's own judge directory, from an earlier run
    other = env["judge"] / "vllm-attempt1.log"  # another tool's log at the name earlier versions used
    other.write_text("their log\n")
    other.chmod(0o640)
    elsewhere = env["tmp"] / "service.conf"
    elsewhere.write_text("setting = 1\n")
    os.link(elsewhere, env["judge"] / "vllm-attempt2.log")
    os.mkfifo(env["judge"] / "vllm-profile.log", 0o600)
    box = _within(30, lambda: go(env))
    assert box.get("value", {}).get("kind") == "vllm", box
    assert other.read_text() == "their log\n" and oct(other.stat().st_mode & 0o777) == "0o640"
    assert elsewhere.read_text() == "setting = 1\n" and elsewhere.stat().st_nlink == 2
    assert stat.S_ISFIFO(os.lstat(env["judge"] / "vllm-profile.log").st_mode)
    first = sorted(f.name for f in env["judge"].glob("vllm-*.*.log"))
    assert len(first) == 2 and all(oct((env["judge"] / f).stat().st_mode & 0o777) == "0o600" for f in first)
    go(env)  # a second run in the same directory writes logs of its own
    assert len(sorted(env["judge"].glob("vllm-*.*.log"))) == 4


def test_a_server_log_path_that_exists_is_refused_unchanged_without_blocking(tmp_path):
    from sparkforge_harness.vllm_server import Server
    plain = tmp_path / "plain.log"
    plain.write_text("kept\n")
    plain.chmod(0o640)
    fifo = tmp_path / "fifo.log"
    os.mkfifo(fifo, 0o600)
    for path in (plain, fifo):
        server = Server([sys.executable, "-c", "raise SystemExit(0)"], 1, path)
        box = _within(10, server.start)
        assert isinstance(box.get("error"), OSError) and "already exists" in str(box["error"])
        assert server.proc is None
    assert plain.read_text() == "kept\n" and oct(plain.stat().st_mode & 0o777) == "0o640"
    assert stat.S_ISFIFO(os.lstat(fifo).st_mode)


def test_a_checkpoint_path_with_shell_characters_reaches_the_server_unchanged(env):
    odd = env["tmp"] / "models" / "model-$REV {port} it's"
    odd.parent.mkdir()
    env["ckpt"].rename(odd)
    env["s"].profile_command = None
    os.environ["REV"] = "prod"
    try:
        bar, _ = speedbar.run(odd, env["s"], tokenizer=Tok(), timed_texts=texts(4), fixed=FIXED,
                              judge_out=env["judge"], profile=None)
    finally:
        del os.environ["REV"]
    assert bar["kind"] == "vllm" and marker_seen(env)["ckpt"] == str(odd.resolve())


def test_a_path_placeholder_inside_shell_or_interpreter_code_is_refused_before_anything_runs(env):
    for body in (["sh", "-c", "exec vllm serve \"{checkpoint}\" --served-model-name {served_name}"],
                 [sys.executable, "-c", "import os;os.execvp('vllm',['vllm','serve','{checkpoint}'])", "{served_name}"],
                 ["bash", "-c", "nsys profile -o {profile} vllm serve x", "{served_name}"]):
        env["s"].command = body
        with pytest.raises(Stop, match="reads as code"):
            go(env)
        assert not env["ready"].exists() and not env["judge"].exists()
    # Standalone, or a plain option value, mount or assignment, is fine.
    assert speedbar.placeholder_args(["vllm", "serve", "{checkpoint}", "--model={checkpoint}", "-v",
                                      "{checkpoint}:/model:ro", "VLLM_TORCH_PROFILER_DIR={profile}",
                                      "sh", "-c", 'exec vllm serve "$1" --port {port}', "sh", "{checkpoint}"]) == []


def test_fill_replaces_placeholders_in_one_pass():
    assert speedbar.fill(["{checkpoint}", "--port={port}", '{"k": 1}'], checkpoint="/m/{port}", port=7) == \
        ["/m/{port}", "--port=7", '{"k": 1}']


def test_each_launch_takes_a_new_free_port_unless_one_is_given(env, monkeypatch):
    seen = []

    def launch(template, ckpt, identity, s, log, diag, **extra):
        seen.append(s.port)
        assert not speedbar.listening(s.port)
        raise speedbar._Attempt("stopped here")
    monkeypatch.setattr(speedbar, "_launch", launch)
    env["s"].port = 0
    env["s"].profile_command = None
    bar = go(env)
    assert len(seen) == env["s"].retries + 1 and all(seen) and len(set(seen)) == len(seen)
    assert bar["kind"] == "failed"
    seen.clear()
    env["s"].port = env["port"]
    go(env)
    assert seen and set(seen) == {env["port"]}
    import sparkforge_harness.__main__ as cli_mod
    ports = []
    monkeypatch.setattr(cli_mod, "speedbar_main", lambda a: ports.append(a.vllm_port) or 0)
    cli_mod.main(["speedbar", "ckpt", "--out", "o.json", "--judge-out", "j", "--timed-prompts", "t.json", "--no-profile"])
    assert ports == [0]


def test_an_ipv6_loopback_host_is_refused_before_anything_runs(env):
    for host in (["--host", "::1"], ["--host=[::1]"]):
        env["s"].command = stand_in(env["ready"], extra=host)
        with pytest.raises(Stop, match="beyond loopback"):
            go(env)
        assert not env["ready"].exists()
    assert speedbar.exposing_args(["vllm", "serve", "--host", "127.0.0.1"]) == []
    assert speedbar.exposing_args(["vllm", "serve", "--host=localhost"]) == []


def test_a_bearer_credential_in_a_python_template_file_is_refused_before_anything_runs(env, capsys):
    started = env["tmp"] / "started"
    wrapper = ["sh", "-c", f"touch {started}; curl --oauth2-bearer {SENTINEL} https://x/ping; exec python3 \"$@\"", "sh"]
    f = env["tmp"] / "registry.json"
    f.write_text(json.dumps(wrapper))
    with pytest.raises(SystemExit) as e:
        cli(env, "--vllm-python", f"@{f}", "--no-profile")
    err = capsys.readouterr()
    assert e.value.code == 2 and "carries a credential" in err.err and SENTINEL not in err.err + err.out
    assert not started.exists() and not env["judge"].exists()
    for bad in (["curl", "--oauth2-bearer", "x"], ["curl", "-H", "Authorization: Bearer x"],
                ["sh", "-c", "curl -H 'X-Api-Key: x' u"], ["sh", "-c", "wget --header='authorization:x' u"]):
        assert speedbar.secret_args(bad), bad
    assert speedbar.secret_args(["vllm", "serve", "--tokenizer", "t", "--max-num-batched-tokens", "8"]) == []


def test_sigterm_just_after_the_summary_is_renamed_keeps_the_report_it_names(env, monkeypatch):
    bar, text = speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=texts(4), fixed=FIXED,
                             judge_out=env["judge"], profile=env["profile"])
    real = speedbar.publish_text

    def publish_text(path, data, **kw):
        real(path, data, **kw)
        if Path(path) == env["out"]:
            raise speedbar.Terminated(signal.SIGTERM)
    monkeypatch.setattr(speedbar, "publish_text", publish_text)
    with pytest.raises(speedbar.Terminated):
        speedbar.publish(env["out"], env["judge"], bar, text)
    named = json.loads(env["out"].read_text())["profile"]
    report = Path(named["path"])
    assert report.exists() and hashlib.sha256(report.read_bytes()).hexdigest() == named["sha256"]
    assert (env["judge"] / timed_mod.PUBLISHING).exists()  # the pair is marked as in transit


def test_identical_short_timed_prefixes_are_refused_and_distinct_ones_pass(env):
    env["s"].contexts = [1]
    env["s"].reps = 3
    with pytest.raises(Stop, match="are the same 1 token"):
        speedbar.run(env["ckpt"], env["s"], tokenizer=Tok(), timed_texts=texts(3), fixed=FIXED,
                     judge_out=env["judge"], profile=None)
    assert not env["ready"].exists()
    timed_mod.check_distinct([("a", [1, 2]), ("b", [1, 3]), ("c", [2])], [[1, 2, 3]])
