import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import sparkforge_harness.speedbar as speedbar
from sparkforge_harness import timed as timed_mod
from sparkforge_harness.gpu import GpuProcess
from sparkforge_harness.provenance import checkpoint_identity
from sparkforge_harness.speedbar import Settings, Stop, complete, decode_rate, parse_bar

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


def serving(ready):
    """Healthy only while the process that wrote the marker runs, as vLLM is healthy only while it
    runs: the stand-in commands write their pid there once started."""
    try:
        os.kill(int(ready.read_text()), 0)
        return True
    except (OSError, ValueError):
        return False


def stand_in(ready, report=False):
    """A command standing in for vllm serve (or for it under nsys, writing the report first)."""
    code = "import os, sys, time\n"
    if report:
        code += "open(sys.argv[2] + '.nsys-rep', 'w').write('rep')\n"
    code += "open(sys.argv[1], 'w').write(str(os.getpid()))\ntime.sleep(600)\n"
    return [sys.executable, "-c", code, str(ready)] + (["{profile}"] if report else [])


class Fake(BaseHTTPRequestHandler):
    """A vLLM-shaped server: /health, /v1/models, /metrics, /reset_prefix_cache and a streaming
    /v1/completions with token ids and logprobs."""
    cfg: dict = {}

    def send(self, status, body=b"", ctype="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        c = Fake.cfg
        if self.path == "/health":
            self.send(200 if serving(c["ready"]) else 503)
        elif self.path == "/v1/models":
            self.send(200, json.dumps({"data": [{"id": speedbar.SERVED_NAME, "root": c["root"]}]}).encode())
        elif self.path == "/metrics":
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
            self.send(200)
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
                ch["logprobs"] = {"tokens": ["x"], "token_logprobs": [-0.25], "top_logprobs": [{"x": -0.25}]}
            self.wfile.write(f"data: {json.dumps({'choices': [ch]})}\n\n".encode())
            self.wfile.flush()
        if c["mode"] == "cache_hit" and is_timed(body):
            c["hits"] += len(body["prompt"])
        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': produce}})}\n\n"
                         "data: [DONE]\n\n".encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def env(tmp_path):
    """A checkpoint, a fake vLLM listening on a free port, a registry that implements Llama, and an
    idle GPU. The server "command" is a sleeper standing in for vllm serve."""
    ckpt = fake_checkpoint(tmp_path / "ckpt")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    ready = tmp_path / "ready"
    Fake.cfg = {"ready": ready, "root": str(ckpt), "mode": "ok", "bodies": [], "hits": 0, "resets": 0, "on_request": None,
                "profile_calls": []}
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    reg = tmp_path / "fake_registry.py"
    reg.write_text("import json, sys\n"
                   "print('SPARKFORGE-REGISTRY ' + json.dumps({'version': 'fake-0.1', 'archs': json.loads(sys.argv[1])}))\n")
    gpu = {"procs": []}
    s = Settings(contexts=[8, 12], reps=2, steps=STEPS, python=[sys.executable, str(reg), '["LlamaForCausalLM"]'],
                 command=stand_in(ready), profile_command=stand_in(ready, report=True),
                 port=srv.server_address[1], startup_timeout_s=10, startup_poll_s=0.02, idle_timeout_s=0.3, overlap_retries=2,
                 idle_poll_s=0.05, watch_poll_s=0.02, gpu_query=lambda: list(gpu["procs"]))
    yield {"ready": ready, "ckpt": ckpt, "s": s, "gpu": gpu, "judge": tmp_path / "judge", "profile": tmp_path / "vllm-decode",
           "reg": reg, "tmp": tmp_path}
    srv.shutdown()


def go(e, n_texts=4, **kw):
    return speedbar.run(e["ckpt"], e["s"], tokenizer=Tok(), timed_texts=texts(n_texts), fixed=FIXED,
                        judge_out=e["judge"], profile=e["profile"], **kw)


def read_timed(e):
    return json.loads((e["judge"] / "timed.json").read_text())


def oom(e):
    e["s"].command = [sys.executable, "-c", "import sys; print('torch.OutOfMemoryError: CUDA out of memory'); sys.exit(1)"]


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
    assert bar["profile"]["path"] == str(env["profile"]) + ".nsys-rep" and len(bar["profile"]["sha256"]) == 64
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
    assert bar["kind"] == "failed" and "all 3 attempts failed" in bar["why"] and "out of memory" in bar["why"]
    assert len(bar["vllm"]["attempts"]) == 3
    assert not (env["judge"] / "timed.json").exists()  # nothing for the oracle to build on


def test_the_same_failure_with_the_bar_set_to_none_continues_without_a_bar(env):
    oom(env)
    env["s"].speed_bar = "none"
    bar = go(env)
    assert bar["kind"] == "none" and "\"none\"" in bar["why"] and "out of memory" in bar["vllm"]["failure"]
    assert read_timed(env)["source"] == "held_out_text"


def test_an_explicit_bar_with_vllm_failing_judges_against_it_on_the_texts_own_tokens(env):
    oom(env)
    env["s"].speed_bar = 30.0
    bar = go(env)
    assert bar["kind"] == "explicit" and bar["tok_s"] == 30.0 and "out of memory" in bar["vllm"]["failure"]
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
    with pytest.raises(Stop, match="No module named vllm"):
        go(env)
    env["s"].speed_bar = "none"
    bar = go(env)
    assert bar["kind"] == "none" and "No module named vllm" in bar["registry"]["error"]
    assert read_timed(env)["source"] == "held_out_text"


def test_a_server_on_another_checkpoint_is_a_failed_attempt(env):
    Fake.cfg["root"] = "/somewhere/else"
    bar = go(env)
    assert bar["kind"] == "failed" and "--vllm-root" in bar["why"]
    Fake.cfg["root"] = "/models/ckpt"  # the same checkpoint, as a container sees it
    env["s"].served_root = "/models/ckpt"
    assert go(env)["kind"] == "vllm"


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
    cmd = bar["vllm"]["command"]
    assert cmd == stand_in(env["ready"])  # as configured; the default is checked below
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
    with pytest.raises(Stop, match="fixed prompt 0"):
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
