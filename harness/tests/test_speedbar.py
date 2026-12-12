import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

import sparkforge_harness.speedbar as speedbar
from sparkforge_harness import recipe as recipe_mod
from sparkforge_harness import timed as timed_mod
from sparkforge_harness import vllm_server
from sparkforge_harness.gpu import GpuProcess
from sparkforge_harness.recipe import Recipe, RecipeError
from sparkforge_harness.speedbar import Settings, Stop, context_prompt, decode_rate, parse_bar

STEPS = 4
CONTEXTS = [8, 12]


def fake_checkpoint(d, arch="LlamaForCausalLM"):
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": [arch]}))
    header = json.dumps({"w": {"dtype": "BF16", "shape": [8], "data_offsets": [0, 16]}}).encode()
    (d / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(16))
    return d


class Tok:
    """Numeric words become their ids after a BOS of 1; any other word a small id of its own."""

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [1] + [int(w) if w.isdigit() else 2 + sum(map(ord, w)) % 500 for w in text.split()]}


def texts(n, length=40):
    """`n` texts whose token ids differ from the first word on (and are all at least 1000)."""
    return [" ".join(str(1000 * (i + 1) + j) for j in range(length)) for i in range(n)]


FIXED = [[1, 5, 6, 7, 8]]


def produced(prompt, n):
    """The stand-in's greedy tokens: they depend on the prompt, so each prefix gets its own."""
    return [(sum(prompt) + 31 * i) % 900 + 2 for i in range(n)]


# A stand-in for vLLM's command line program: `serve <ckpt> --port P --served-model-name N ...` runs a
# vLLM-shaped server on 127.0.0.1:P. Its behaviour comes from the JSON file named by $STANDIN_CFG
# (passed through the recipe's env); it records each launch and each request body under cfg["state"].
STAND_IN = textwrap.dedent("""\
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    a = sys.argv[1:]
    assert a[0] == "serve", a
    ckpt = a[1]
    opt = lambda n: a[a.index(n) + 1]
    port, name = int(opt("--port")), opt("--served-model-name")
    cfg = json.load(open(os.environ["STANDIN_CFG"]))
    st = cfg["state"]
    with open(os.path.join(st, "launches.jsonl"), "a") as f:
        f.write(json.dumps({"pid": os.getpid(), "argv": a, "probe": os.environ.get("STANDIN_PROBE")}) + "\\n")
    mode = cfg.get("mode", "ok")
    if mode == "oom":
        print("torch.OutOfMemoryError: CUDA out of memory", flush=True)
        sys.exit(1)
    def produced(prompt, n):
        return [(sum(prompt) + 31 * i) % 900 + 2 for i in range(n)]
    class H(BaseHTTPRequestHandler):
        def send(self, status, body=b""):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.path == "/health":
                self.send(200)
            elif self.path == "/v1/models":
                entry = {"id": cfg.get("name") or name, "root": cfg.get("root") or ckpt}
                doc = {"models_null": None, "models_data_not_a_list": {"data": entry}}.get(mode, {"data": [entry]})
                self.send(200, json.dumps(doc).encode())
            else:
                self.send(404)
        def event(self, **kw):
            with open(os.path.join(st, "events.jsonl"), "a") as f:
                f.write(json.dumps({"pid": os.getpid(), **kw}) + "\\n")
        def do_POST(self):
            if self.path in ("/start_profile", "/stop_profile"):
                # vLLM has these only with --profiler-config; under the profiler, stopping the capture
                # ends the server before it answers (nsys --capture-range-end=stop-shutdown)
                if "--profiler-config" not in a or cfg.get("profile_404"):
                    return self.send(404)
                self.event(profile=self.path[1:].split("_")[0])
                if self.path == "/stop_profile":
                    os._exit(0)
                return self.send(200)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with open(os.path.join(st, "bodies.jsonl"), "a") as f:
                f.write(json.dumps(body) + "\\n")
            self.event(prompt=body["prompt"], max_tokens=body["max_tokens"])
            timed = body["prompt"][1] >= 1000
            if timed and mode == "hang":
                import time
                time.sleep(600)
            if timed and cfg.get("touch"):
                with open(cfg["touch"], "ab") as f:
                    f.write(b"x")
            first_timed = timed and sum(json.loads(x)["prompt"][1] >= 1000 for x in open(os.path.join(st, "bodies.jsonl"))) == 1
            n = body["max_tokens"] - (1 if timed and (mode == "short" or (mode == "short_first" and first_timed)) else 0)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            toks = produced(body["prompt"], n)
            # cfg "one_event" "all" (or "first", only the first timed request) sends a timed completion
            # as one event, as a server batching its stream would
            one = cfg.get("one_event")
            if timed and (one == "all" or (one == "first" and first_timed)):
                groups = [toks]
            else:
                groups = [[t] for t in toks]
            for g in groups:
                ch = {"text": "x" * len(g), "token_ids": [-1 if mode == "bad_token" and timed else t for t in g]}
                if not (mode == "no_logprobs" and timed):
                    lp = float("nan") if mode == "nan_logprob" and timed else -0.25
                    ch["logprobs"] = {"tokens": ["x"] * len(g), "token_logprobs": [lp] * len(g)}
                self.wfile.write(("data: " + json.dumps({"choices": [ch]}) + "\\n\\n").encode())
                self.wfile.flush()
            self.wfile.write(("data: " + json.dumps({"choices": [], "usage": {"completion_tokens": n}}) + "\\n\\n").encode())
            if not (mode == "no_done" and timed):
                self.wfile.write(b"data: [DONE]\\n\\n")
            self.close_connection = True
        def log_message(self, *a):
            pass
    print("serving", name, "on", port, flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
    except KeyboardInterrupt:
        pass
    """)

# A stand-in for the recipe's Python: answers the registry query with the architectures in its first
# argument, or fails when that argument is "fail".
FAKE_PYTHON = textwrap.dedent("""\
    import json, sys
    if sys.argv[1] == "fail":
        print("ModuleNotFoundError: No module named 'vllm'", file=sys.stderr)
        sys.exit(1)
    print("SPARKFORGE-REGISTRY " + json.dumps({"version": "fake-0.1", "archs": json.loads(sys.argv[1])}))
    """)


# A stand-in for `<installation>/bin/nsys`: `profile -o <base> --options... <command...>` runs the
# command and, once it ends after a capture (the vLLM stand-in logged a profile stop), writes
# <base>.nsys-rep. cfg["nsys"] makes it misbehave.
FAKE_NSYS = textwrap.dedent("""\
    #!{python}
    import json, os, subprocess, sys, time
    a = sys.argv[1:]
    assert a[:2] == ["profile", "-o"], a
    base, i = a[2], 3
    while a[i].startswith("--"):
        i += 1
    cfg = json.load(open(os.environ["STANDIN_CFG"]))
    st, mode = cfg["state"], cfg.get("nsys", "ok")
    log = os.path.join(st, "nsys.jsonl")
    n = sum(1 for _ in open(log)) + 1 if os.path.exists(log) else 1
    with open(log, "a") as f:
        f.write(json.dumps({{"pid": os.getpid(), "base": base, "options": a[3:i], "command": a[i:]}}) + "\\n")
    if mode == "fail_first" and n == 1:
        print("nsys: cannot start the target", flush=True)
        sys.exit(1)
    p = subprocess.Popen(a[i:])
    try:
        p.wait()
    except KeyboardInterrupt:
        p.wait()
    events = os.path.join(st, "events.jsonl")
    stopped = os.path.exists(events) and any(
        json.loads(x).get("profile") == "stop" and json.loads(x)["pid"] == p.pid for x in open(events))
    if mode == "hang":
        time.sleep(600)
    if os.environ.get("FAKE_DOCKER_LOG"):  # inside the docker stand-in: what an image's own user could do here
        with open(os.path.join(st, "work_mode"), "w") as f:
            f.write(oct(os.stat(os.path.dirname(base)).st_mode & 0o777))
    if stopped and mode != "no_report":
        report = base + ".nsys-rep"
        if mode == "symlink":
            os.symlink(cfg["secret"], report)
        else:
            with open(report, "wb") as f:
                f.write(b"" if mode == "empty" else b"nsys report of launch %d" % n)
    if mode == "export_fails":
        print("nsys: the report could not be exported", flush=True)
        sys.exit(1)
    """)


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a zombie isn't running
        return "Z" not in subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True,
                                         text=True).stdout
    except OSError:
        return True


class Env:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.ckpt = fake_checkpoint(tmp / "ckpt")
        self.state = tmp / "state"
        self.state.mkdir()
        self.cfg_path = tmp / "standin.json"
        self.cfg = {"state": str(self.state)}
        (tmp / "standin.py").write_text(STAND_IN)
        (tmp / "registry.py").write_text(FAKE_PYTHON)
        self.archs = '["LlamaForCausalLM"]'
        self.extra_procs: list[GpuProcess] = []
        self.listing_hook = None
        self.out, self.judge = tmp / "bar", tmp / "judge"
        self.s = Settings(contexts=CONTEXTS, reps=2, steps=STEPS, recipe=self.recipe(), startup_timeout_s=10,
                          startup_poll_s=0.02, idle_timeout_s=0.3, idle_poll_s=0.02, overlap_retries=2,
                          watch_poll_s=0.02, gpu_query=self.listing)

    def recipe(self, **kw) -> Recipe:
        r = Recipe(vllm=[sys.executable, str(self.tmp / "standin.py")],
                   python=[sys.executable, str(self.tmp / "registry.py"), self.archs],
                   env={"STANDIN_CFG": str(self.cfg_path)})
        for k, v in kw.items():
            setattr(r, k, v)
        return r

    def launches(self):
        f = self.state / "launches.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def with_nsys(self) -> Path:
        """Gives the recipe a stand-in Nsight Systems installation; returns its directory."""
        root = self.tmp / "nsight-systems"
        (root / "bin").mkdir(parents=True)
        exe = root / "bin" / "nsys"
        exe.write_text(FAKE_NSYS.format(python=sys.executable))
        exe.chmod(0o755)
        self.s.recipe.nsys = str(root)
        return root

    def nsys_launches(self):
        f = self.state / "nsys.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def events(self):
        f = self.state / "events.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def bodies(self):
        f = self.state / "bodies.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def timed_bodies(self):
        return [b for b in self.bodies() if b["prompt"][1] >= 1000]

    def listing(self):
        """Each running stand-in holds the GPU, as vLLM's engine does, plus whatever a test adds."""
        procs = [GpuProcess(x["pid"], "VLLM::EngineCore", 1000) for x in self.launches() if alive(x["pid"])]
        procs += self.extra_procs
        if self.listing_hook:
            procs += self.listing_hook()
        return procs

    def go(self, n_texts=4, **kw):
        """speedbar.run, then finish, as the CLI does; returns speedbar.json's content."""
        self.cfg_path.write_text(json.dumps(self.cfg))
        timed_mod.create_dir(self.out, 0o755)
        timed_mod.create_dir(self.judge, 0o700)
        diag = {}
        bar, text = speedbar.run(self.ckpt, self.s, tokenizer=Tok(), timed_texts=texts(n_texts), fixed=FIXED,
                                 logs=self.judge, diag=diag, run_id="run-1", profile_dir=self.out, **kw)
        speedbar.finish(self.out, self.judge, bar, text, diag)
        return bar

    def read_timed(self):
        return json.loads((self.judge / "timed.json").read_text())

    def diagnostics(self):
        return json.loads((self.judge / "speedbar-diagnostics.json").read_text())


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    for x in e.launches() + e.nsys_launches():  # nothing a test started outlives it
        assert not alive(x["pid"]), f"stand-in {x['pid']} still running"


# --- What the bar is (spec 5.4's host tests) ----------------------------------------------------------

def test_vllm_supplies_the_bar_and_the_tokens_the_timed_steps_consume(env):
    bar = env.go()
    assert bar["kind"] == "vllm" and bar["tokens_source"] == "vllm" and bar["vllm"]["runner"] == "host"
    assert [c["ctx"] for c in bar["contexts"]] == CONTEXTS and all(len(c["runs_e2e_s"]) == 2 for c in bar["contexts"])
    doc = env.read_timed()
    assert doc["source"] == "vllm" and len(doc["sequences"]) == 4
    for q in doc["sequences"]:
        out = produced(q["prefix"], STEPS + 1)
        assert len(q["prefix"]) == q["ctx"] and q["consumed"] == out[:STEPS] and q["last"] == out[STEPS]
        assert q["positions"] == list(range(q["ctx"], q["ctx"] + STEPS))
    # each timed prefix went to vLLM once, greedy, logprobs 1, steps+1 tokens
    timed = env.timed_bodies()
    assert sorted(b["prompt"][1] for b in timed) == sorted(q["prefix"][1] for q in doc["sequences"])
    assert all(b["temperature"] == 0 and b["logprobs"] == 1 and b["max_tokens"] == STEPS + 1 for b in timed)
    # greedy over the model's own logits: every request sets the penalties to neutral
    assert all((b["repetition_penalty"], b["presence_penalty"], b["frequency_penalty"]) == (1.0, 0.0, 0.0)
               for b in env.bodies())
    # the judge directory is sealed and readable by the oracle; the summary holds no token
    raw, read, manifest = timed_mod.read(env.judge)
    assert read == doc and manifest["kind"] == "vllm" and manifest["run"] == "run-1"
    assert sorted(manifest["files"]) == ["speedbar-diagnostics.json", "timed.json", "vllm-attempt1.log"]
    assert "consumed" not in (env.out / "speedbar.json").read_text()
    assert stat.S_IMODE(env.judge.stat().st_mode) == 0o700


def test_the_harness_owns_the_launch_and_the_recipe_adds_to_it(env):
    env.s.recipe.args = ["--gpu-memory-utilization", "0.5"]
    env.s.recipe.env["STANDIN_PROBE"] = "from-the-recipe"
    env.go()
    (launch,) = env.launches()
    argv = launch["argv"]
    assert argv[:2] == ["serve", str(env.ckpt.resolve())] and argv[-2:] == ["--gpu-memory-utilization", "0.5"]
    pairs = dict(zip(argv[2::2], argv[3::2]))
    assert pairs["--host"] == "127.0.0.1" and pairs["--max-model-len"] == str(max(CONTEXTS) + STEPS + 1)
    assert pairs["--max-num-seqs"] == "1" and "--no-enable-prefix-caching" in argv
    i = argv.index("--generation-config")  # no sampling defaults from generation_config.json
    assert argv[i + 1] == "vllm"
    assert pairs["--served-model-name"].startswith("sparkforge-speedbar-")
    assert launch["probe"] == "from-the-recipe"  # the recipe's env reached the server


def test_each_launch_takes_a_new_port_and_name(env):
    env.cfg["mode"] = "short"  # every attempt fails, so there are three launches
    env.s.speed_bar = "none"
    env.go()
    launches = env.launches()
    assert len(launches) == 3
    ports = {dict(zip(x["argv"][2::2], x["argv"][3::2]))["--port"] for x in launches}
    names = {dict(zip(x["argv"][2::2], x["argv"][3::2]))["--served-model-name"] for x in launches}
    assert len(ports) == 3 and len(names) == 3


def test_an_architecture_missing_from_the_registry_has_no_bar_and_times_the_texts_own_tokens(env):
    env.archs = '["MistralForCausalLM"]'
    env.s.recipe = env.recipe()
    bar = env.go()
    assert bar["kind"] == "none" and "no implementation" in bar["why"] and env.launches() == []
    doc = env.read_timed()
    assert doc["source"] == "held_out_text"
    t = Tok()(texts(4)[0])["input_ids"]
    assert doc["sequences"][0]["consumed"] == t[8:8 + STEPS] and doc["sequences"][0]["last"] == t[8 + STEPS]


def test_a_supported_architecture_that_runs_out_of_memory_every_time_stops_the_run(env):
    env.cfg["mode"] = "oom"
    bar = env.go()
    assert bar["kind"] == "failed" and "all 3 attempts failed" in bar["why"] and len(env.launches()) == 3
    assert not (env.judge / "timed.json").exists()
    with pytest.raises(timed_mod.TimedError, match="no timed tokens"):
        timed_mod.read(env.judge)
    assert "OutOfMemoryError" in json.dumps(env.diagnostics()) and "OutOfMemory" not in json.dumps(bar)


def test_the_same_failure_with_the_bar_set_to_none_continues_without_a_bar(env):
    env.cfg["mode"] = "oom"
    env.s.speed_bar = "none"
    bar = env.go()
    assert bar["kind"] == "none" and bar["vllm"]["failure"] and env.read_timed()["source"] == "held_out_text"


def test_an_explicit_bar_with_vllm_failing_judges_against_it_on_the_texts_own_tokens(env):
    env.cfg["mode"] = "oom"
    env.s.speed_bar = 30.0
    bar = env.go()
    assert bar["kind"] == "explicit" and bar["tok_s"] == 30.0 and env.read_timed()["source"] == "held_out_text"


def die_before_the_gpu_listing(env):
    """Every stand-in exits after it answered /health and /v1/models, before the GPU listing shows it."""
    real = env.listing

    def listing():
        for x in env.launches():
            if alive(x["pid"]):
                os.kill(x["pid"], signal.SIGKILL)
                while alive(x["pid"]):
                    time.sleep(0.01)
        return real()
    env.s.gpu_query = listing


def test_a_server_that_exits_before_it_reaches_the_gpu_is_a_failed_attempt_and_the_explicit_bar_holds(env):
    die_before_the_gpu_listing(env)
    env.s.speed_bar = 30.0
    bar = env.go()
    assert bar["kind"] == "explicit" and bar["tok_s"] == 30.0 and len(env.launches()) == 3
    assert "exited before" in bar["vllm"]["failure"] and env.read_timed()["source"] == "held_out_text"


def test_a_server_that_exits_before_it_reaches_the_gpu_every_time_fails_the_vllm_bar(env):
    die_before_the_gpu_listing(env)
    bar = env.go()
    assert bar["kind"] == "failed" and "all 3 attempts failed" in bar["why"] and len(env.launches()) == 3


def test_a_live_server_missing_from_the_gpu_listing_still_stops_the_run(env):
    env.s.gpu_query = lambda: list(env.extra_procs)  # the stand-in runs but never shows on the GPU
    with pytest.raises(Stop, match="no GPU process belongs"):
        env.go()


@pytest.mark.parametrize("where", ["served_root", "_attribute", "_complete"])
def test_an_interrupt_anywhere_from_launch_to_measurement_stops_the_server(env, monkeypatch, where):
    real = getattr(speedbar, where)

    def interrupted(*a, **k):
        real(*a, **k)
        raise KeyboardInterrupt
    monkeypatch.setattr(speedbar, where, interrupted)
    with pytest.raises(KeyboardInterrupt):
        env.go()
    assert len(env.launches()) == 1 and not alive(env.launches()[0]["pid"])


@pytest.mark.parametrize("mode", ["models_null", "models_data_not_a_list"])
def test_a_malformed_model_list_is_a_failed_attempt_and_the_explicit_bar_holds(env, mode):
    env.cfg["mode"] = mode
    env.s.speed_bar = 30.0
    bar = env.go()
    assert bar["kind"] == "explicit" and len(env.launches()) == 3 and env.read_timed()["source"] == "held_out_text"


def test_an_explicit_bar_holds_on_an_architecture_vllm_doesnt_implement(env):
    env.archs = '["MistralForCausalLM"]'
    env.s.recipe = env.recipe()
    env.s.speed_bar = 30.0
    bar = env.go()
    assert bar["kind"] == "explicit" and env.launches() == []


@pytest.mark.parametrize("set_bar,kind", [(30.0, "explicit"), ("none", "none")])
def test_a_set_bar_times_the_texts_own_tokens_even_when_vllm_measures(env, set_bar, kind):
    env.s.speed_bar = set_bar
    bar = env.go()
    assert bar["kind"] == kind and bar["contexts"] and env.read_timed()["source"] == "held_out_text"


def test_an_unreadable_registry_stops_the_run_unless_a_bar_is_set(env):
    env.archs = "fail"
    env.s.recipe = env.recipe()
    with pytest.raises(Stop, match="registry"):
        env.go()
    assert not (env.judge / timed_mod.MANIFEST).exists()
    env.s.speed_bar = 30.0
    env.out, env.judge = env.tmp / "bar2", env.tmp / "judge2"
    assert env.go()["kind"] == "explicit"


# --- What counts as a measurement ---------------------------------------------------------------------

@pytest.mark.parametrize("mode,why", [
    ("no_logprobs", "token_logprobs"), ("nan_logprob", "finite"), ("bad_token", "token ids"),
    ("short", "not the 5 requested"), ("no_done", "DONE")])
def test_a_stream_that_isnt_a_full_measurement_fails_the_attempt(env, mode, why):
    env.cfg["mode"] = mode
    env.s.retries = 0
    bar = env.go()
    assert bar["kind"] == "failed" and why in bar["vllm"]["attempts"][0]


def test_a_server_on_another_checkpoint_is_a_failed_attempt(env):
    env.cfg["root"] = "/models/other"
    env.s.retries = 0
    bar = env.go()
    assert bar["kind"] == "failed" and "another checkpoint" in bar["why"] and env.timed_bodies() == []


def test_a_server_that_doesnt_list_this_launchs_name_gets_no_prompt(env):
    env.cfg["name"] = "someone-else"
    env.s.retries = 0
    bar = env.go()
    assert bar["kind"] == "failed" and "served name" in bar["why"] and env.bodies() == []


def test_a_checkpoint_that_changes_while_it_is_measured_publishes_nothing(env):
    env.cfg["touch"] = str(env.ckpt / "model.safetensors")
    with pytest.raises(Stop, match="changed while the speed bar ran"):
        env.go()
    assert not (env.judge / timed_mod.MANIFEST).exists()


def test_the_warm_up_uses_the_fixed_prompts_never_a_timed_prefix(env):
    env.go()
    warm = [b for b in env.bodies() if b["prompt"][1] < 1000]
    assert [len(b["prompt"]) for b in warm] == CONTEXTS
    assert all(b["prompt"] == context_prompt(FIXED[0], len(b["prompt"])) for b in warm)


# --- The GPU-idle check -------------------------------------------------------------------------------

def lane_process():
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def test_a_measurement_a_serving_lane_overlaps_is_discarded_and_the_lane_left_running(env):
    lane = lane_process()
    seen = {"n": 0}

    def during_first_timed():  # listed from the first timed request until the watch has seen it once
        if len(env.timed_bodies()) >= 1 and seen["n"] == 0:
            seen["n"] = 1
            return [GpuProcess(lane.pid, "VLLM::EngineCore", 93808)]
        return []
    env.listing_hook = during_first_timed
    try:
        bar = env.go()
        assert bar["kind"] == "vllm" and sum(c["discarded"] for c in bar["contexts"]) == 1
        assert len(env.timed_bodies()) == 5 and lane.poll() is None
    finally:
        lane.kill()
        lane.wait()


def test_a_completion_sent_as_one_event_is_a_measurement_with_no_decode_rate(env):
    """A server that batches its stream sends every timed token in one event: request to last token is
    still the bar, and the decode rate, which is information only, is null (SHA-1180)."""
    env.cfg["one_event"] = "all"
    env.s.retries = 0
    bar = env.go()
    assert bar["kind"] == "vllm" and bar["vllm"]["attempts"] == []
    for c in bar["contexts"]:
        assert c["decode_tok_s"] is None and c["runs_decode_tok_s"] == [None, None]
        assert c["e2e_s"] > 0 and len(c["runs_e2e_s"]) == 2
    for q in env.read_timed()["sequences"]:  # the timed tokens are the same as from a token-by-token stream
        out = produced(q["prefix"], STEPS + 1)
        assert q["consumed"] == out[:STEPS] and q["last"] == out[STEPS]
    assert json.loads((env.out / "speedbar.json").read_text())["contexts"][0]["decode_tok_s"] is None


@pytest.mark.parametrize("mode,why", [("short", "not the 5 requested"), ("no_done", "DONE")])
def test_a_completion_sent_as_one_event_still_has_to_be_whole(env, mode, why):
    env.cfg["one_event"], env.cfg["mode"] = "all", mode
    env.s.retries = 0
    bar = env.go()
    assert bar["kind"] == "failed" and why in bar["vllm"]["attempts"][0]


def test_a_context_reports_the_median_rate_of_the_runs_that_have_one(env):
    env.cfg["one_event"] = "first"  # only the first timed request comes back as one event
    bar = env.go()
    assert bar["kind"] == "vllm"
    (mixed,) = [c for c in bar["contexts"] if None in c["runs_decode_tok_s"]]
    (rate,) = [r for r in mixed["runs_decode_tok_s"] if r is not None]
    assert mixed["decode_tok_s"] == rate > 0
    assert all(c["decode_tok_s"] > 0 and None not in c["runs_decode_tok_s"] for c in bar["contexts"] if c is not mixed)


def test_an_overlapped_request_that_fails_is_an_overlap_retry_not_a_server_attempt(env):
    env.cfg["mode"] = "short_first"  # only the first timed request comes back short
    seen = {"n": 0}

    def during_first_timed():
        if len(env.timed_bodies()) >= 1 and seen["n"] == 0:
            seen["n"] = 1
            return [GpuProcess(4244, "python3", 512)]
        return []
    env.listing_hook = during_first_timed
    env.s.retries = 0
    bar = env.go()
    assert bar["kind"] == "vllm" and sum(c["discarded"] for c in bar["contexts"]) == 1
    assert len(env.launches()) == 1 and bar["vllm"]["attempts"] == []


def test_a_retry_waits_for_the_lane_to_leave_instead_of_overlapping_it_again(env):
    looks = {"n": 0, "from": None}

    def stays_a_while():  # arrives during the first timed request and stays for 5 more looks
        if len(env.timed_bodies()) >= 1 and looks["from"] is None:
            looks["from"] = 0
        if looks["from"] is not None and looks["from"] <= 5:
            looks["from"] += 1
            return [GpuProcess(4242, "python3", 512)]
        return []
    env.listing_hook = stays_a_while
    env.s.idle_timeout_s = 5
    bar = env.go()
    assert bar["kind"] == "vllm" and sum(c["discarded"] for c in bar["contexts"]) == 1


def test_a_gpu_another_process_holds_is_never_measured_and_never_stopped(env):
    lane = lane_process()
    env.extra_procs = [GpuProcess(lane.pid, "VLLM::EngineCore", 93808)]
    try:
        with pytest.raises(Stop, match=f"pid {lane.pid}"):
            env.go()
        assert env.launches() == [] and lane.poll() is None
    finally:
        lane.kill()
        lane.wait()


def test_a_lane_that_overlaps_every_measurement_stops_the_speed_bar(env):
    seen = {"n": 0}

    def every_timed():
        n = len(env.timed_bodies())
        if n > seen["n"]:
            seen["n"] = n
            return [GpuProcess(4243, "python3", 512)]
        return []
    env.listing_hook = every_timed
    with pytest.raises(Stop, match="every one of 3 measurements was overlapped"):
        env.go()
    assert len(env.timed_bodies()) == 3


# --- The inputs ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("n,length,match", [(3, 40, "need 4 timed texts"), (4, 10, "needs at least")])
def test_timed_texts_that_cant_give_every_sequence_are_refused(env, n, length, match):
    with pytest.raises(Stop, match=match):
        speedbar.run(env.ckpt, env.s, tokenizer=Tok(), timed_texts=texts(n, length), fixed=FIXED, logs=env.tmp,
                     diag={}, run_id="r")


def test_a_timed_prefix_matching_the_repeated_warm_up_block_is_refused(env):
    env.s.contexts = [16, 20]  # a prefix shorter than a 16-token cache block can't share one
    warm = context_prompt(FIXED[0], 30)
    bad = [" ".join(map(str, warm[1:30]))] + texts(3)  # starts like the warm-up request, after the BOS
    with pytest.raises(Stop, match="warm-up"):
        speedbar.run(env.ckpt, env.s, tokenizer=Tok(), timed_texts=bad, fixed=FIXED, logs=env.tmp, diag={}, run_id="r")


def test_parse_bar():
    assert parse_bar(None) is None and parse_bar("none") == "none" and parse_bar("30") == 30.0
    for bad in ("0", "-1", "nan", "inf", "fast"):
        with pytest.raises(ValueError):
            parse_bar(bad)


def test_decode_rate_leaves_out_the_first_chunk():
    assert decode_rate([0.5, 1.5], [1, 10], 11) == 10.0
    assert decode_rate([0.5], [11], 11) is None
    assert decode_rate([0.5, 0.5], [1, 10], 11) is None  # no time between the first chunk and the last


# --- The recipe ---------------------------------------------------------------------------------------

def recipe_doc(**kw):
    return {"format": recipe_mod.FORMAT, **kw}


@pytest.mark.parametrize("arg", ["--port", "--port=8000", "--host", "--served-model-name", "--served_model_name=x",
                                 "--max-model-len", "--max-num-seqs", "--enable-prefix-caching", "--api-key",
                                 "--uds", "--root-path", "--generation-config", "--generation_config=auto",
                                 "--override-generation-config", "--profiler-config",
                                 "--profiler-config.profiler=cuda", "--profiler_config"])
def test_a_recipe_that_sets_what_the_harness_owns_is_refused(arg):
    with pytest.raises(RecipeError, match="the harness sets itself"):
        recipe_mod.parse(recipe_doc(args=[arg, "1"]))


def test_a_refused_option_is_named_without_its_value():
    for args in (["--api-key=SENTINEL-KEY"], ["--api-key", "SENTINEL-KEY"], ["--api_key=SENTINEL-KEY"]):
        with pytest.raises(RecipeError, match="--api-key") as e:
            recipe_mod.parse(recipe_doc(args=args))
        assert "SENTINEL" not in str(e.value)


@pytest.mark.parametrize("arg", ["--network", "--net=bridge", "-p", "--publish", "--name", "--rm", "--entrypoint",
                                 "--gpus", "-d", "-v", "-v/SENTINEL:/y", "--volume", "--mount=type=bind,src=/SENTINEL",
                                 "-e", "-eHF_TOKEN=SENTINEL", "--env", "--env=HF_TOKEN=SENTINEL", "--env-file",
                                 "--volumes-from", "--tmpfs", "--restart", "-dp", "SENTINEL"])
def test_docker_options_outside_the_allow_list_are_refused_without_their_values(arg):
    with pytest.raises(RecipeError, match="isn't one a recipe may set") as e:
        recipe_mod.parse(recipe_doc(runner="docker", image="img", docker_args=[arg, "SENTINEL-VALUE"]))
    assert "SENTINEL" not in str(e.value)


@pytest.mark.parametrize("args,ok", [
    (["--ipc", "host", "--ulimit", "nofile=1048576:1048576", "--privileged"], True),
    (["--ipc=host", "--shm-size", "16g"], True),
    (["--privileged=true"], False), (["--ipc"], False)])
def test_the_allowed_docker_options_parse_in_both_forms(args, ok):
    doc = recipe_doc(runner="docker", image="img", docker_args=args)
    if ok:
        assert recipe_mod.parse(doc).docker_args == args
    else:
        with pytest.raises(RecipeError):
            recipe_mod.parse(doc)


# The two recipes verified on spark-5 (sparkforge-probes SHA-969-speedbar/recipes.json), minus the
# image ids and env: they must keep parsing and launching the same way.
VERIFIED = {
    "flashnext-nospec": {"docker_args": ["--ipc", "host", "--ulimit", "nofile=1048576:1048576", "--privileged"],
                         "mounts": ["/home/spark/.cache/b12x:/root/.cache/b12x",
                                    "/home/spark/.cache/flashinfer:/root/.cache/flashinfer",
                                    "/home/spark/.cache/vllm:/root/.cache/vllm", "/home/spark/.tilelang:/root/.tilelang",
                                    "/home/spark/.triton:/root/.triton"]},
    "llama-8b": {"docker_args": ["--ipc", "host"], "mounts": ["/home/spark/.cache/vllm:/root/.cache/vllm"]}}


@pytest.mark.parametrize("which", sorted(VERIFIED))
def test_the_recipes_verified_on_gb10_still_parse_and_launch_the_same_way(tmp_path, which):
    _, snap = hf_snapshot(tmp_path)
    r = recipe_mod.parse(recipe_doc(runner="docker", image="img", **VERIFIED[which]))
    recipe_mod.check_mounts(r, snap.resolve())
    argv = recipe_mod.serve_argv(r, snap.resolve(), port=8123, name="n", max_model_len=64)
    i = argv.index("--gpus") + 2
    n = len(VERIFIED[which]["docker_args"])
    assert argv[i:i + n] == VERIFIED[which]["docker_args"]
    vols = [argv[j + 1] for j in range(len(argv)) if argv[j] == "-v"]
    assert vols[1:] == VERIFIED[which]["mounts"]


def test_a_mount_over_the_checkpoint_is_refused_before_anything_starts(tmp_path):
    repo, snap = hf_snapshot(tmp_path)
    root = repo.resolve()
    for dst in (root, root / "snapshots" / "abc123", root / "blobs", root.parent):
        r = recipe_mod.parse(recipe_doc(runner="docker", image="img", mounts=[f"/other:{dst}:ro"]))
        with pytest.raises(RecipeError, match="overlaps the checkpoint mount"):
            recipe_mod.check_mounts(r, snap.resolve())
    recipe_mod.check_mounts(recipe_mod.parse(recipe_doc(runner="docker", image="img",
                                                         mounts=["/c:/root/.cache/vllm"])), snap.resolve())
    for bad in ("relative-only", "vol:/x", "/a:x", f"/other:/{root}/blobs", "/a:/b/../c", "/a:/b/./c", "/a:/b:z",
                "/a/:/b"):
        with pytest.raises(RecipeError, match="form"):
            recipe_mod.parse(recipe_doc(runner="docker", image="img", mounts=[bad]))


@pytest.mark.parametrize("doc,match", [
    ({"runner": "docker"}, "needs an image"), ({"image": "img"}, "for runner"), ({"args": "--x"}, "list"),
    ({"env": {"A": 1}}, "env"), ({"runner": "k8s"}, "runner"), ({"vllm": []}, "not empty"),
    ({"command": ["sh"]}, "unknown recipe key")])
def test_a_malformed_recipe_is_refused(doc, match):
    with pytest.raises(RecipeError, match=match):
        recipe_mod.parse(recipe_doc(**doc))
    with pytest.raises(RecipeError, match="format"):
        recipe_mod.parse({"runner": "host"})


def hf_snapshot(tmp_path):
    repo = tmp_path / "hub" / "models--org--m"
    (repo / "blobs").mkdir(parents=True)
    snap = repo / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    for name, data in (("config.json", b"{}"), ("model.safetensors", b"w")):
        (repo / "blobs" / name).write_bytes(data)
        (snap / name).symlink_to(Path("../../blobs") / name)
    return repo, snap


def test_a_docker_launch_mounts_the_snapshot_read_only_and_keeps_the_env_off_the_command_line(tmp_path):
    repo, snap = hf_snapshot(tmp_path)
    assert recipe_mod.checkpoint_mount(snap) == repo.resolve()
    r = recipe_mod.parse(recipe_doc(runner="docker", image="vllm-img", vllm=["/usr/local/bin/vllm"],
                                    env={"HF_TOKEN": "secret-value"}, mounts=["/c:/root/.cache/vllm"],
                                    docker_args=["--ipc", "host"], args=["--enforce-eager"]))
    argv = recipe_mod.serve_argv(r, snap.resolve(), port=8123, name="sparkforge-speedbar-x", max_model_len=64)
    assert argv[:9] == ["docker", "run", "--rm", "--name", "sparkforge-speedbar-x", "--network", "host", "--gpus", "all"]
    i = argv.index("--entrypoint")
    assert argv[i + 1:i + 5] == ["/usr/local/bin/vllm", "vllm-img", "serve", str(snap.resolve())]
    assert f"{repo.resolve()}:{repo.resolve()}:ro" in argv and "/c:/root/.cache/vllm" in argv
    assert argv[argv.index("-e") + 1] == "HF_TOKEN" and "secret-value" not in " ".join(argv)
    assert argv[-1] == "--enforce-eager" and "--ipc" in argv[:i]
    py = recipe_mod.python_argv(r, "print(1)")
    assert py[py.index("--network") + 1] == "none" and "--name" not in py and py[-2:] == ["-c", "print(1)"]


# A stand-in `docker` for `run`, `stop`, `rm` and `ps`: `run` records the container's name and becomes
# the entrypoint (the image is ignored); `stop -t T <name>` records the stop and ends that process;
# `rm -f` and `ps` are recorded. With $FAKE_DOCKER_STUCK set, `stop` fails and `ps` still lists the
# container, as when the daemon keeps it running.
FAKE_DOCKER = textwrap.dedent("""\
    #!{python}
    import json, os, signal, sys
    log = os.environ["FAKE_DOCKER_LOG"]
    a = sys.argv[1:]
    def note(**kw):
        with open(log, "a") as f:
            f.write(json.dumps(kw) + "\\n")
    stuck = os.environ.get("FAKE_DOCKER_STUCK")
    if a[0] == "rm":
        note(cmd="rm", name=a[-1])
        sys.exit(0)
    if a[0] == "ps":
        name = a[-1].split("=", 1)[1].strip("^/$")
        note(cmd="ps", name=name)
        if stuck == "1" or (stuck == "registry" and name.startswith("sparkforge-registry-")):
            print("c0ffee")
        sys.exit(0)
    if a[0] == "stop":
        name = a[-1]
        note(cmd="stop", name=name)
        if stuck == "1":
            sys.exit(1)
        for line in open(log):
            x = json.loads(line)
            if x.get("cmd") == "run" and x.get("name") == name:
                try:
                    os.kill(x["pid"], signal.SIGINT)
                except ProcessLookupError:
                    pass
        sys.exit(0)
    assert a[0] == "run", a
    takes = {{"--name", "--network", "--gpus", "-v", "-e", "--ipc", "--entrypoint"}}
    opts, i = {{}}, 1
    while a[i].startswith("-"):
        if a[i] in takes:
            opts.setdefault(a[i], []).append(a[i + 1])
            i += 2
        else:
            i += 1
    image, rest = a[i], a[i + 1:]
    note(cmd="run", name=(opts.get("--name") or [None])[0], pid=os.getpid(), network=opts["--network"][0],
         env=opts.get("-e", []), mounts=opts.get("-v", []), image=image)
    entry = opts["--entrypoint"][0]
    for m in opts.get("-v", []):  # a program that lives in a mount (the profiler) runs from its host path
        src, dst = m.split(":")[:2]
        if entry.startswith(dst + "/"):
            entry = src + entry[len(dst):]
    os.execvp(entry, [entry] + rest)
    """)


def docker_env(env):
    """Points env at FAKE_DOCKER with a docker recipe; returns the docker call log's path."""
    bin_dir = env.tmp / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(FAKE_DOCKER.format(python=sys.executable))
    docker.chmod(0o755)
    standin = env.tmp / "standin.py"
    standin.write_text(f"#!{sys.executable}\n" + STAND_IN)
    standin.chmod(0o755)
    registry = env.tmp / "registry.py"
    registry.write_text(f"#!{sys.executable}\n" + FAKE_PYTHON)
    registry.chmod(0o755)
    log = env.tmp / "docker.jsonl"
    env.s.recipe = env.recipe(runner="docker", image="vllm-img", vllm=[str(standin)],
                              python=[str(registry), env.archs])
    env.s.env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_DOCKER_LOG": str(log)}
    return log


def test_a_recipe_path_reaches_the_container_and_not_the_host_docker_client(env):
    log = docker_env(env)
    env.s.recipe.env["PATH"] = "/opt/image-only/bin"  # where the image keeps its tools; no docker there
    bar = env.go()
    assert bar["kind"] == "vllm"
    reg, serve = docker_calls(log, "run")
    assert "PATH" in reg["env"] and "PATH" in serve["env"]
    assert [c["name"] for c in docker_calls(log, "stop")] == [serve["name"]]
    assert {c["name"] for c in docker_calls(log, "rm")} == {reg["name"], serve["name"]}


def test_a_docker_recipe_cant_redirect_the_host_docker_client():
    with pytest.raises(RecipeError, match="DOCKER_HOST"):
        recipe_mod.parse(recipe_doc(runner="docker", image="img", vllm=["vllm"], python=["python3"],
                                    env={"DOCKER_HOST": "tcp://elsewhere:2375"}))
    recipe_mod.parse(recipe_doc(vllm=["vllm"], python=["python3"], env={"DOCKER_HOST": "x"}))  # host runner: no client


def docker_calls(log, *cmds):
    return [c for c in (json.loads(x) for x in log.read_text().splitlines()) if c["cmd"] in cmds]


def test_a_docker_recipe_runs_and_stops_its_own_container(env):
    log = docker_env(env)
    bar = env.go()
    assert bar["kind"] == "vllm" and bar["vllm"]["runner"] == "docker" and "leftover_containers" not in bar["vllm"]
    reg, serve, stop = docker_calls(log, "run", "stop")
    assert reg["cmd"] == "run" and reg["network"] == "none" and reg["name"].startswith("sparkforge-registry-")
    assert serve["cmd"] == "run" and serve["network"] == "host" and serve["name"].startswith("sparkforge-speedbar-")
    assert "STANDIN_CFG" in serve["env"] and serve["image"] == "vllm-img"
    root = recipe_mod.checkpoint_mount(env.ckpt)
    assert f"{root}:{root}:ro" in serve["mounts"]
    assert stop == {"cmd": "stop", "name": serve["name"]}
    # every container the run started is removed and confirmed gone
    assert [c["name"] for c in docker_calls(log, "rm")] == [reg["name"], serve["name"]]
    assert [c["name"] for c in docker_calls(log, "ps")] == [reg["name"], serve["name"]]


def test_a_container_that_survives_its_stop_is_reported(env, capsys):
    log = docker_env(env)
    env.s.env["FAKE_DOCKER_STUCK"] = "1"
    bar = env.go()
    reg, serve = docker_calls(log, "run")
    assert bar["vllm"]["leftover_containers"] == [reg["name"], serve["name"]]
    assert serve["name"] in [c["name"] for c in docker_calls(log, "rm")]
    err = capsys.readouterr().err
    assert f"docker rm -f {serve['name']}" in err and "sparkforge-registry-" in err
    assert not alive(serve["pid"])  # the client itself was still ended


def test_a_registry_container_that_survives_is_in_the_saved_bar(env):
    log = docker_env(env)
    env.s.env["FAKE_DOCKER_STUCK"] = "registry"
    bar = env.go()
    reg, serve = docker_calls(log, "run")
    assert bar["kind"] == "vllm" and bar["vllm"]["leftover_containers"] == [reg["name"]]


def test_stop_removes_the_container_even_without_a_process_handle(env):
    log = docker_env(env)
    argv = recipe_mod.host_argv(env.s.recipe, ["docker", "run", "--name", "sparkforge-speedbar-early"], env.s.env)
    vllm_server.Server(argv, 1, env.tmp / "x.log", env=env.s.env, container="sparkforge-speedbar-early").stop()
    assert docker_calls(log, "rm") == [{"cmd": "rm", "name": "sparkforge-speedbar-early"}]


@pytest.mark.parametrize("at", ["stop", "wait"])
def test_a_signal_during_shutdown_still_kills_and_removes_the_container(env, monkeypatch, at):
    log = docker_env(env)
    real_run, real_wait = vllm_server.subprocess.run, vllm_server.subprocess.Popen.wait
    hit, stopping = [], []

    def run(argv, *a, **k):  # the signal lands while the client waits on `docker stop`
        if argv[1] == "stop" and at == "stop" and not hit:
            hit.append(1)
            raise KeyboardInterrupt
        out = real_run(argv, *a, **k)
        if argv[1] == "stop":
            stopping.append(1)
        return out

    def wait(self, *a, **k):  # or while stop() waits for the client after `docker stop` returned
        if at == "wait" and stopping and not hit and k.get("timeout") is not None:
            hit.append(1)
            raise KeyboardInterrupt
        return real_wait(self, *a, **k)
    if at == "wait":  # the daemon doesn't stop it, so stop() has to signal the client and wait
        env.s.env["FAKE_DOCKER_STUCK"] = "1"
    monkeypatch.setattr(vllm_server.subprocess, "run", run)
    monkeypatch.setattr(vllm_server.subprocess.Popen, "wait", wait)
    with pytest.raises(KeyboardInterrupt):
        env.go()
    assert hit
    (serve,) = [c for c in docker_calls(log, "run") if c["name"].startswith("sparkforge-speedbar-")]
    assert serve["name"] in [c["name"] for c in docker_calls(log, "rm")]  # forced removal still ran
    assert serve["name"] in [c["name"] for c in docker_calls(log, "ps")]  # and the absence check
    assert not alive(serve["pid"])


def test_a_run_with_a_mount_over_the_checkpoint_starts_nothing(env):
    log = docker_env(env)
    root = recipe_mod.checkpoint_mount(env.ckpt)
    env.s.recipe.mounts = [f"/elsewhere:{root}:ro"]
    with pytest.raises(Stop, match="overlaps the checkpoint mount"):
        env.go()
    assert not log.exists() and env.launches() == []


def test_a_registry_read_that_times_out_removes_its_container(env):
    log = docker_env(env)
    hang = env.tmp / "hang.py"
    hang.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    hang.chmod(0o755)
    r = env.recipe(runner="docker", image="vllm-img", python=[str(hang)])
    with pytest.raises(vllm_server.RegistryError):
        vllm_server.registry(r, timeout_s=1, env=env.s.env)
    (run,) = docker_calls(log, "run")
    assert run["name"].startswith("sparkforge-registry-") and docker_calls(log, "rm") == [{"cmd": "rm", "name": run["name"]}]


# --- The profile of vLLM's decode (spec "vLLM profile kept") -------------------------------------------

def profile_events(env):
    """What the profiled launch's server was asked, in order: ("profile", "start"|"stop") or
    ("prompt", second token, max_tokens)."""
    pid = env.launches()[-1]["pid"]
    return [("profile", x["profile"]) if "profile" in x else ("prompt", x["prompt"][1], x["max_tokens"])
            for x in env.events() if x["pid"] == pid]


def test_a_recipe_with_nsys_keeps_a_profile_of_one_timed_sequence(env):
    root = env.with_nsys()
    bar = env.go()
    prof = bar["profile"]
    report = env.out / "vllm-decode.nsys-rep"
    assert bar["kind"] == "vllm" and prof["file"] == report.name and prof["attempts"] == []
    assert report.read_bytes() == b"nsys report of launch 1" and prof["bytes"] == 23
    assert prof["sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert (prof["ctx"], prof["rep"], prof["steps"]) == (CONTEXTS[0], 1, STEPS)
    assert stat.S_IMODE(report.stat().st_mode) == 0o644
    # only the summary and the report are left where agents read; the working directory is gone
    assert sorted(p.name for p in env.out.iterdir()) == ["speedbar.json", "vllm-decode.nsys-rep"]
    # the judge manifest names the report with its sha256, and the reader checks it
    _, doc, manifest = timed_mod.read(env.judge)
    assert manifest["profile"] == {"path": str(report.resolve()), "sha256": prof["sha256"]}
    assert sorted(manifest["files"]) == ["speedbar-diagnostics.json", "timed.json", "vllm-attempt1.log",
                                         "vllm-profile1.log"]
    # two launches: the timed one without a profiler, then the profiled one, built by the harness
    timed_launch, profiled = env.launches()
    assert "--profiler-config" not in timed_launch["argv"]
    assert profiled["argv"][-2:] == ["--profiler-config", '{"profiler":"cuda"}']
    (nsys,) = env.nsys_launches()
    assert nsys["options"] == list(recipe_mod.NSYS_OPTIONS) and "--capture-range=cudaProfilerApi" in nsys["options"]
    assert {"--trace=cuda,nvtx", "--capture-range-end=stop-shutdown"} <= set(nsys["options"])
    assert nsys["command"][:3] == [*env.s.recipe.vllm, "serve"] and str(root) not in nsys["base"]
    # under the profiler: a warm-up on the fixed prompts, then the first timed sequence inside the capture
    first = doc["sequences"][0]
    assert profile_events(env) == [("prompt", FIXED[0][1], STEPS + 1), ("profile", "start"),
                                   ("prompt", first["prefix"][1], STEPS + 1), ("profile", "stop")]
    # the bar's tokens and times come from the unprofiled launch alone
    assert [b["prompt"][1] for b in env.timed_bodies()].count(first["prefix"][1]) == 2
    assert all(len(c["runs_e2e_s"]) == 2 for c in bar["contexts"])
    assert env.diagnostics()["profile"][0]["capture_calls"] == [200, "RemoteDisconnected"]


def test_a_recipe_without_nsys_keeps_no_profile_and_says_so(env, capsys):
    bar = env.go()
    assert bar["kind"] == "vllm" and "nsys" in bar["profile"]["error"] and len(env.launches()) == 1
    assert sorted(p.name for p in env.out.iterdir()) == ["speedbar.json"]
    assert "profile" not in timed_mod.read(env.judge)[2]
    assert "no profile of vLLM's decode was kept" in capsys.readouterr().err


def test_nothing_is_profiled_when_vllm_doesnt_measure(env):
    env.with_nsys()
    env.archs = '["MistralForCausalLM"]'
    env.s.recipe.python = env.recipe().python
    bar = env.go()
    assert bar["kind"] == "none" and bar["profile"] is None and env.nsys_launches() == []


def test_an_installation_without_nsys_starts_no_profiled_launch(env):
    root = env.with_nsys()
    (root / "bin" / "nsys").unlink()
    bar = env.go()
    assert bar["kind"] == "vllm" and "no bin/nsys" in bar["profile"]["error"] and len(env.launches()) == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="root can look into any directory")
def test_an_installation_the_caller_cant_look_into_costs_the_profile_not_the_bar(env):
    root = env.with_nsys()
    root.chmod(0)
    try:
        bar = env.go()
    finally:
        root.chmod(0o755)
    assert bar["kind"] == "vllm" and "can't be read on this host" in bar["profile"]["error"]
    assert "PermissionError" in bar["profile"]["error"] and len(env.launches()) == 1
    assert timed_mod.read(env.judge)[1]["source"] == "vllm"


def test_an_overlapped_profile_is_discarded_and_taken_again(env):
    env.with_nsys()
    lane = lane_process()
    seen = {"n": 0}

    def during_first_capture():  # listed from the first capture's start until the watch has seen it once
        if any(x.get("profile") == "start" for x in env.events()) and seen["n"] == 0:
            seen["n"] = 1
            return [GpuProcess(lane.pid, "VLLM::EngineCore", 93808)]
        return []
    env.listing_hook = during_first_capture
    try:
        bar = env.go()
        prof = bar["profile"]
        assert len(prof["attempts"]) == 1 and "overlapped" in prof["attempts"][0] and str(lane.pid) in prof["attempts"][0]
        # the first launch's report was written but never kept
        assert (env.out / prof["file"]).read_bytes() == b"nsys report of launch 2" and len(env.nsys_launches()) == 2
        assert sorted(p.name for p in env.out.iterdir()) == ["speedbar.json", "vllm-decode.nsys-rep"]
        assert lane.poll() is None and sum(c["discarded"] for c in bar["contexts"]) == 0
    finally:
        lane.kill()
        lane.wait()


def test_a_failed_profiled_start_is_retried(env):
    env.with_nsys()
    env.cfg["nsys"] = "fail_first"
    bar = env.go()
    prof = bar["profile"]
    assert prof["file"] and len(prof["attempts"]) == 1 and "exited with status 1" in prof["attempts"][0]
    assert (env.out / prof["file"]).read_bytes() == b"nsys report of launch 2"
    assert "cannot start the target" in json.dumps(env.diagnostics()["profile"])
    assert "cannot start" not in json.dumps(bar)  # a log line stays in the judge directory


@pytest.mark.parametrize("mode,why", [("no_report", "left no report"), ("empty", "report is empty"),
                                      ("symlink", "can't be copied"),
                                      ("export_fails", "exited with status 1 after the capture")])
def test_a_profiler_that_leaves_no_usable_report_costs_the_profile_not_the_bar(env, mode, why):
    env.with_nsys()
    secret = env.tmp / "secret.txt"
    secret.write_text("judge-only")
    env.cfg.update(nsys=mode, secret=str(secret))
    bar = env.go()
    prof = bar["profile"]
    assert bar["kind"] == "vllm" and env.read_timed()["source"] == "vllm"
    assert "all 3 profiled launches failed" in prof["error"] and why in prof["error"] and len(prof["attempts"]) == 3
    assert len(env.nsys_launches()) == 3
    assert sorted(p.name for p in env.out.iterdir()) == ["speedbar.json"]
    assert "profile" not in timed_mod.read(env.judge)[2]


def test_a_vllm_without_the_profiler_endpoints_keeps_no_profile(env):
    env.with_nsys()
    env.cfg["profile_404"] = True
    env.s.retries = 0
    bar = env.go()
    assert bar["kind"] == "vllm" and "/start_profile answered 404" in bar["profile"]["error"]
    assert not (env.out / "vllm-decode.nsys-rep").exists()
    # nothing was decoded for a capture that never started
    assert [e for e in profile_events(env) if e[0] == "prompt"] == [("prompt", FIXED[0][1], STEPS + 1)]


def test_a_profiler_that_never_finishes_its_report_is_stopped(env):
    env.with_nsys()
    env.cfg["nsys"] = "hang"
    env.s.retries = 0
    env.s.profile_finish_timeout_s = 0.3
    bar = env.go()
    assert bar["kind"] == "vllm" and "hadn't finished its report" in bar["profile"]["error"]
    assert not alive(env.nsys_launches()[0]["pid"])


def test_a_gpu_taken_before_the_profile_costs_the_profile_not_the_bar(env):
    env.with_nsys()
    lane = lane_process()
    # the lane arrives once the timed launch has ended, and stays
    env.listing_hook = lambda: ([GpuProcess(lane.pid, "VLLM::EngineCore", 93808)]
                                if env.launches() and not alive(env.launches()[0]["pid"]) else [])
    try:
        bar = env.go()
        assert bar["kind"] == "vllm" and "the GPU isn't idle" in bar["profile"]["error"]
        assert env.nsys_launches() == [] and lane.poll() is None
        assert timed_mod.read(env.judge)[1]["source"] == "vllm"
    finally:
        lane.kill()
        lane.wait()


def test_a_docker_profile_mounts_the_installation_read_only_and_only_its_own_directory_to_write(env):
    log = docker_env(env)
    root = env.with_nsys()
    bar = env.go()
    assert bar["profile"]["file"] and (env.out / bar["profile"]["file"]).read_bytes() == b"nsys report of launch 1"
    reg, serve, profiled = docker_calls(log, "run")
    work = env.out.resolve() / ".vllm-profile-1"
    assert f"{root}:{recipe_mod.NSYS_MOUNT}:ro" in profiled["mounts"] and f"{work}:{work}" in profiled["mounts"]
    assert not [m for m in serve["mounts"] if "nsight" in m or ".vllm-profile" in m]
    assert not [m for m in profiled["mounts"] if m.split(":")[1] == str(env.out.resolve())]
    # an image running as another user can write its report: the working directory is open to all
    assert (env.state / "work_mode").read_text() == "0o777" and not work.exists()
    # every container, the profiled one included, is stopped, removed and confirmed gone
    assert [c["name"] for c in docker_calls(log, "rm")] == [reg["name"], serve["name"], profiled["name"]]
    assert "leftover_containers" not in bar["vllm"]


def test_the_profiled_command_is_the_timed_one_inside_nsys(tmp_path):
    _, snap = hf_snapshot(tmp_path)
    kw = dict(port=8123, name="n", max_model_len=64)
    host = recipe_mod.parse(recipe_doc(vllm=["/venv/bin/vllm"], args=["--enforce-eager"], nsys="/opt/nsys"))
    plain = recipe_mod.serve_argv(host, snap.resolve(), **kw)
    argv = recipe_mod.serve_argv(host, snap.resolve(), profile=tmp_path / "work" / "vllm-decode", **kw)
    assert argv == ["/opt/nsys/bin/nsys", "profile", "-o", str(tmp_path.resolve() / "work" / "vllm-decode"),
                    *recipe_mod.NSYS_OPTIONS, *plain, *recipe_mod.PROFILER_ARGS]
    doc = recipe_doc(runner="docker", image="img", mounts=["/c:/root/.cache/vllm"], nsys="/opt/nsys")
    argv = recipe_mod.serve_argv(recipe_mod.parse(doc), snap.resolve(), profile=tmp_path / "work" / "vllm-decode", **kw)
    i = argv.index("--entrypoint")
    assert argv[i + 1:i + 5] == [f"{recipe_mod.NSYS_MOUNT}/bin/nsys", "img", "profile", "-o"]
    vols = [argv[j + 1] for j in range(len(argv)) if argv[j] == "-v"]
    work = tmp_path.resolve() / "work"
    assert vols[1:] == [f"/opt/nsys:{recipe_mod.NSYS_MOUNT}:ro", f"{work}:{work}", "/c:/root/.cache/vllm"]
    with pytest.raises(RecipeError, match="no nsys installation"):
        recipe_mod.serve_argv(recipe_mod.parse(recipe_doc()), snap.resolve(), profile=tmp_path / "p", **kw)
    # a colon is fine in a host path; only a docker mount can't carry one
    argv = recipe_mod.serve_argv(host, snap.resolve(), profile=tmp_path / "bar:trial" / "vllm-decode", **kw)
    assert argv[3] == str(tmp_path.resolve() / "bar:trial" / "vllm-decode")
    with pytest.raises(RecipeError, match="colon"):
        recipe_mod.serve_argv(recipe_mod.parse(doc), snap.resolve(), profile=tmp_path / "bar:trial" / "p", **kw)


@pytest.mark.parametrize("nsys", ["opt/nsys", "/opt/nsys/", "/opt/../nsys", "//opt/nsys", "/opt/a:b", "", 3, ["/opt"]])
def test_a_malformed_nsys_path_is_refused(nsys):
    with pytest.raises(RecipeError, match="nsys must be the absolute path"):
        recipe_mod.parse(recipe_doc(nsys=nsys))


def test_a_mount_over_the_profilers_mounts_is_refused(tmp_path):
    _, snap = hf_snapshot(tmp_path)
    out = tmp_path / "bar"
    for dst in (recipe_mod.NSYS_MOUNT, recipe_mod.NSYS_MOUNT + "/bin", "/opt", out.resolve(), out.resolve().parent):
        r = recipe_mod.parse(recipe_doc(runner="docker", image="img", mounts=[f"/other:{dst}"], nsys="/opt/nsys"))
        with pytest.raises(RecipeError, match="overlaps"):
            recipe_mod.check_mounts(r, snap.resolve(), out)
    # without nsys the same mounts are the operator's business
    recipe_mod.check_mounts(recipe_mod.parse(recipe_doc(runner="docker", image="img", mounts=["/other:/opt"])),
                            snap.resolve(), out)


# --- Signals and the command line ---------------------------------------------------------------------

DRIVER = textwrap.dedent("""\
    import json, sys
    sys.path[:0] = [{tests!r}]
    from pathlib import Path
    from test_speedbar import Env, Tok, texts, FIXED
    import sparkforge_harness.speedbar as speedbar
    e = Env(Path({tmp!r}))
    e.cfg["mode"] = "hang"  # never answers a timed request, so the run is mid-measurement
    e.cfg_path.write_text(json.dumps(e.cfg))
    with speedbar.stop_on_signals():
        speedbar.run(e.ckpt, e.s, tokenizer=Tok(), timed_texts=texts(4), fixed=FIXED, logs=Path({tmp!r}), diag={{}},
                     run_id="r")
    """)


def test_sigterm_mid_measurement_stops_the_server(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format(tests=str(Path(__file__).parent), tmp=str(work)))
    p = subprocess.Popen([sys.executable, str(driver)], stderr=subprocess.PIPE, text=True)
    bodies = work / "state" / "bodies.jsonl"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not (bodies.exists() and any(
            json.loads(x)["prompt"][1] >= 1000 for x in bodies.read_text().splitlines())):
        time.sleep(0.05)
    pid = json.loads((work / "state" / "launches.jsonl").read_text().splitlines()[0])["pid"]
    p.send_signal(signal.SIGTERM)
    _, err = p.communicate(timeout=60)
    assert "Terminated" in err and not alive(pid)


def cli(e, *extra):
    from sparkforge_harness.__main__ import main
    prompts = e.tmp / "judge-inputs" / "timed.json"
    prompts.parent.mkdir(exist_ok=True)
    prompts.write_text(json.dumps(texts(4)))
    recipe = e.tmp / "recipe.json"
    recipe.write_text(json.dumps({"format": recipe_mod.FORMAT, "vllm": e.s.recipe.vllm, "python": e.s.recipe.python,
                                  "env": e.s.recipe.env, **({"nsys": e.s.recipe.nsys} if e.s.recipe.nsys else {})}))
    e.cfg_path.write_text(json.dumps(e.cfg))
    return main(["speedbar", str(e.ckpt), "--out", str(e.out), "--judge-out", str(e.judge), "--timed-prompts",
                 str(prompts), "--contexts", "8,12", "--reps", "2", "--steps", str(STEPS), "--vllm-recipe", str(recipe),
                 "--startup-timeout", "10", "--idle-timeout", "0.3", *extra])


@pytest.fixture
def cli_env(env, monkeypatch):
    import sparkforge_harness.gpu as gpu
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(gpu, "compute_processes", env.listing)
    return env


def test_the_cli_writes_two_new_directories_and_seals_the_judge_one(cli_env, capsys):
    e = cli_env
    assert cli(e) == 0
    assert sorted(p.name for p in e.out.iterdir()) == ["speedbar.json"]
    _, doc, manifest = timed_mod.read(e.judge)
    assert doc["source"] == "vllm" and manifest["summary"]["path"] == str((e.out / "speedbar.json").resolve())
    assert "vLLM's times are the bar" in capsys.readouterr().out


def test_the_cli_keeps_the_profile_beside_the_bar_and_says_where(cli_env, capsys):
    e = cli_env
    e.with_nsys()
    assert cli(e) == 0
    assert sorted(p.name for p in e.out.iterdir()) == ["speedbar.json", "vllm-decode.nsys-rep"]
    bar = json.loads((e.out / "speedbar.json").read_text())
    assert timed_mod.read(e.judge)[2]["profile"]["sha256"] == bar["profile"]["sha256"]
    out = capsys.readouterr().out
    assert f"kept a profile of vLLM's decode at context 8: {e.out / 'vllm-decode.nsys-rep'}" in out


def test_the_cli_refuses_an_existing_output_directory_and_leaves_it_alone(cli_env, capsys):
    e = cli_env
    e.out.mkdir()
    (e.out / "keep.txt").write_text("mine")
    assert cli(e) == 2
    assert "already exists" in capsys.readouterr().err and (e.out / "keep.txt").read_text() == "mine"
    assert e.launches() == [] and not e.judge.exists()


def test_the_cli_refuses_an_out_inside_the_judge_directory(cli_env, capsys):
    e = cli_env
    e.out = e.judge / "bar"
    assert cli(e) == 2 and "must be apart" in capsys.readouterr().err


def test_a_failed_vllm_exits_3_with_a_sealed_failure(cli_env, capsys):
    e = cli_env
    e.cfg["mode"] = "oom"
    assert cli(e, "--vllm-retries", "0") == 3
    assert json.loads((e.judge / timed_mod.MANIFEST).read_text())["kind"] == "failed"
    assert "must stop before any agent starts" in capsys.readouterr().err


def test_a_stopped_run_leaves_no_manifest(cli_env, capsys):
    e = cli_env
    e.extra_procs = [GpuProcess(4242, "VLLM::EngineCore", 93808)]
    assert cli(e) == 2
    assert "no manifest" in capsys.readouterr().err and not (e.judge / timed_mod.MANIFEST).exists()
    assert (e.judge / "speedbar-diagnostics.json").exists()
    with pytest.raises(timed_mod.TimedError, match="didn't finish"):
        timed_mod.read(e.judge)


def test_a_failed_seal_takes_the_public_bar_back(env, monkeypatch):
    def full_disk(*a, **k):
        raise OSError("No space left on device")
    monkeypatch.setattr(timed_mod, "seal", full_disk)
    with pytest.raises(OSError, match="No space"):
        env.go()
    assert not (env.out / "speedbar.json").exists() and not (env.judge / timed_mod.MANIFEST).exists()


def test_a_checkpoint_replaced_while_the_tokenizer_loads_is_caught(cli_env, monkeypatch, capsys):
    import transformers
    e = cli_env

    def load_then_replace(*a, **k):
        with open(e.ckpt / "model.safetensors", "ab") as f:
            f.write(b"x")  # the checkpoint changes after the tokenizer has read it
        return Tok()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_then_replace)
    assert cli(e) == 2
    assert "changed while the speed bar ran" in capsys.readouterr().err
    assert not (e.judge / timed_mod.MANIFEST).exists()


def test_the_cli_says_a_missing_decode_rate_was_not_measured(cli_env, capsys):
    e = cli_env
    e.cfg["one_event"] = "all"
    assert cli(e) == 0
    out = capsys.readouterr().out
    assert "decode rate not measured" in out and "request to last timed token" in out
    timed_mod.read(e.judge)  # sealed


def test_a_tokenizer_replaced_after_it_loads_is_caught(cli_env, monkeypatch, capsys):
    """Only tokenizer.json changes, after the tokenizer has read it and before vLLM starts: config,
    index and weights are untouched, and the run still publishes nothing (SHA-1179, fp:384a0483b9c7)."""
    import transformers
    e = cli_env
    (e.ckpt / "tokenizer.json").write_text('{"version": "old"}')

    def load_then_replace(*a, **k):
        (e.ckpt / "tokenizer.json").write_text('{"version": "new"}')
        return Tok()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_then_replace)
    assert cli(e) == 2
    assert "changed while the speed bar ran" in capsys.readouterr().err
    assert not (e.judge / timed_mod.MANIFEST).exists() and not (e.out / "speedbar.json").exists()


def test_the_cli_names_a_refused_api_key_without_its_value(cli_env, capsys):
    e = cli_env
    for args in (["--api-key=SENTINEL-KEY"], ["--api-key", "SENTINEL-KEY"]):
        recipe = e.tmp / "bad-recipe.json"
        recipe.write_text(json.dumps({"format": recipe_mod.FORMAT, "args": args}))
        from sparkforge_harness.__main__ import main
        rc = main(["speedbar", str(e.ckpt), "--out", str(e.out), "--judge-out", str(e.judge), "--timed-prompts",
                   str(e.tmp / "nowhere.json"), "--vllm-recipe", str(recipe)])
        out = capsys.readouterr()
        assert rc == 2 and "--api-key" in out.err and "SENTINEL" not in out.err + out.out
        assert not e.out.exists() and not e.judge.exists()


def test_vllm_api_key_is_never_passed_and_never_accepted():
    r = recipe_mod.parse(recipe_doc(env={"A": "1"}))
    assert recipe_mod.environment(r, {"VLLM_API_KEY": "SENTINEL", "PATH": "/bin"}) == {"PATH": "/bin", "A": "1"}
    with pytest.raises(RecipeError, match="VLLM_API_KEY"):
        recipe_mod.parse(recipe_doc(env={"VLLM_API_KEY": "x"}))


def test_the_diagnostics_keep_env_names_not_values(env):
    env.s.recipe.env["HF_TOKEN"] = "SENTINEL-TOKEN"
    env.go()
    assert env.diagnostics()["recipe"]["env"] == ["HF_TOKEN", "STANDIN_CFG"]
    assert "SENTINEL" not in (env.judge / "speedbar-diagnostics.json").read_text()


def test_a_summary_write_that_fails_part_way_leaves_no_public_bar(env, monkeypatch):
    real = speedbar._new_file

    def partial(path, text, mode):
        if path.name.endswith("speedbar.json.tmp"):
            real(path, text[:10], mode)
            raise OSError("Disk quota exceeded")
        real(path, text, mode)
    monkeypatch.setattr(speedbar, "_new_file", partial)
    with pytest.raises(OSError, match="quota"):
        env.go()
    assert list(env.out.iterdir()) == [] and not (env.judge / timed_mod.MANIFEST).exists()


def test_a_context_the_model_cant_hold_is_refused_before_anything_starts(cli_env, capsys):
    e = cli_env
    cfg = json.loads((e.ckpt / "config.json").read_text())
    (e.ckpt / "config.json").write_text(json.dumps({**cfg, "text_config": {"max_position_embeddings": 12 + STEPS}}))
    assert cli(e) == 2
    err = capsys.readouterr().err
    assert "don't fit" in err and "[12]" in err and "[8]" in err
    assert e.launches() == [] and not e.out.exists() and not e.judge.exists()
    assert cli(e, "--contexts", "8") == 0  # the context that fits gives a sealed bar
    timed_mod.read(e.judge)


@pytest.mark.parametrize("where", ["top", "text_config"])
def test_a_rope_scaled_model_is_left_to_vllm_to_judge(cli_env, where):
    e = cli_env
    cfg = json.loads((e.ckpt / "config.json").read_text())
    scaled = {"max_position_embeddings": 12 + STEPS, "rope_scaling": {"rope_type": "linear", "factor": 2.0}}
    (e.ckpt / "config.json").write_text(json.dumps({**cfg, **scaled} if where == "top" else {**cfg, "text_config": scaled}))
    assert cli(e) == 0  # vLLM's own length check decides; a refusal there would be a failed attempt
    timed_mod.read(e.judge)


def test_default_rope_parameters_keep_the_context_check(tmp_path):
    from sparkforge_harness.__main__ import check_fits
    (tmp_path / "config.json").write_text(json.dumps(
        {"max_position_embeddings": 100, "rope_parameters": {"rope_type": "default", "rope_theta": 1e6}}))
    with pytest.raises(ValueError, match=r"contexts \[128\] don't fit"):
        check_fits(tmp_path, [64, 128], 8)


def test_a_refused_judge_directory_leaves_the_public_one_free_for_the_retry(cli_env, capsys):
    e = cli_env
    e.judge.mkdir()
    (e.judge / "keep").write_text("mine")
    assert cli(e) == 2 and not e.out.exists() and (e.judge / "keep").read_text() == "mine"
    capsys.readouterr()
    e.judge = e.tmp / "judge2"
    assert cli(e) == 0 and (e.out / "speedbar.json").exists()
