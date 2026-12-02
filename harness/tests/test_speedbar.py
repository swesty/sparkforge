import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sparkforge_harness.__main__ import main
from sparkforge_harness.speedbar import complete, context_prompt, decode_rate, measure


def test_a_context_prompt_has_exactly_ctx_tokens():
    assert context_prompt([1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]
    assert context_prompt([5, 6], 1) == [5]


def test_decode_rate_leaves_out_the_first_chunk():
    # 1 token in the first chunk at 0.5 s, then 4 more by 0.9 s: 4 tokens in 0.4 s.
    assert decode_rate([0.5, 0.6, 0.7, 0.8, 0.9], [1, 1, 1, 1, 1], 5) == pytest.approx(10.0)
    assert decode_rate([0.5], [1], 1) is None


class FakeVllm(BaseHTTPRequestHandler):
    """A streaming /v1/completions server. `mode` picks how it misbehaves; `max_len` rejects a
    request whose prompt plus decode exceeds it, as a vLLM server started with --max-model-len does."""
    bodies: list = []
    status = 200
    mode = "ok"
    max_len = None

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeVllm.bodies.append(body)
        n = body["max_tokens"]
        if FakeVllm.max_len is not None and len(body["prompt"]) + n > FakeVllm.max_len:
            self.reply(400, f"This model's maximum context length is {FakeVllm.max_len} tokens.".encode())
            return
        if FakeVllm.status != 200:
            self.reply(FakeVllm.status, b"model not found")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if FakeVllm.mode == "one_chunk":
            chunks = [list(range(n))]
        elif FakeVllm.mode == "short":
            chunks = [[i] for i in range(n // 2)]
        else:
            chunks = [[i] for i in range(n)]
        if FakeVllm.mode == "garbage":
            self.wfile.write(b"data: {not json\n\n")
        for ids in chunks:
            self.wfile.write(f"data: {json.dumps({'choices': [{'text': 'x', 'token_ids': ids}]})}\n\n".encode())
            self.wfile.flush()
        usage = {"choices": [], "usage": {"completion_tokens": sum(len(c) for c in chunks)}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())

    def reply(self, status, text):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(text)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    FakeVllm.bodies, FakeVllm.status, FakeVllm.mode, FakeVllm.max_len = [], 200, "ok", None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def no_subprocess(monkeypatch):
    """The speed bar never runs another program (the planner fallback is gone)."""
    def refuse(*a, **k):
        raise AssertionError(f"speedbar ran a subprocess: {a}")
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)


def test_the_vllm_bar_sends_token_ids_greedy_and_takes_the_median(server):
    bar = measure([5, 10], [7, 8, 9], url=server, model="m", steps=4, reps=3)
    assert bar["kind"] == "vllm" and [c["ctx"] for c in bar["contexts"]] == [5, 10]
    assert all(len(c["runs_tok_s"]) == 3 and c["tok_s"] > 0 for c in bar["contexts"])
    b = FakeVllm.bodies[0]
    assert b["prompt"] == [7, 8, 9, 7, 8] and b["temperature"] == 0
    assert b["min_tokens"] == b["max_tokens"] == 4 and b["ignore_eos"] is True


def test_without_a_server_there_is_no_comparable_bar_and_no_planner_ceiling(no_subprocess):
    bar = measure([4096, 32768], [1], url=None, model=None)
    assert bar["kind"] == "none" and "no vLLM server" in bar["why"]
    assert [c["tok_s"] for c in bar["contexts"]] == [None, None]


def test_when_vllm_cant_serve_the_model_there_is_no_comparable_bar(server, no_subprocess):
    FakeVllm.status = 404
    bar = measure([4096], [1], url=server, model="m", steps=2, reps=1)
    assert bar["kind"] == "none" and "HTTP 404" in bar["why"]
    assert bar["contexts"][0]["tok_s"] is None


def test_a_32k_server_keeps_the_context_it_measured(server, no_subprocess):
    # The default long run needs 32,768 + steps tokens, more than a 32K server takes.
    FakeVllm.max_len = 32768
    bar = measure([4096, 32768], [3, 1, 4], url=server, model="m", steps=4, reps=2)
    short, long = bar["contexts"]
    assert bar["kind"] == "vllm"
    assert short["ctx"] == 4096 and short["tok_s"] > 0 and len(short["runs_tok_s"]) == 2
    assert long["ctx"] == 32768 and long["tok_s"] is None and "HTTP 400" in long["why"]


def test_a_connection_failure_gives_no_comparable_bar(no_subprocess):
    bar = measure([4096], [1], url="http://127.0.0.1:9", model="m", steps=2, reps=1)
    assert bar["kind"] == "none" and "no valid measurement" in bar["why"]


def test_a_stream_with_no_decode_window_is_not_a_measurement(server, no_subprocess):
    FakeVllm.mode = "one_chunk"  # every token arrives in one chunk: there is no second timestamp
    assert "no decode window" in complete(server, "m", [1, 2], 4)["error"]
    bar = measure([8], [1, 2], url=server, model="m", steps=4, reps=1)
    assert bar["kind"] == "none" and "no decode window" in bar["contexts"][0]["why"]


def test_one_step_is_refused_before_anything_is_sent(server):
    with pytest.raises(ValueError, match="at least 2"):
        measure([8], [1], url=server, model="m", steps=1, reps=1)
    assert FakeVllm.bodies == []


def test_a_short_completion_is_not_a_full_length_measurement(server, no_subprocess):
    FakeVllm.mode = "short"  # HTTP 200, normal stream, usage reports half the requested tokens
    assert "8 tokens, not the 16 requested" in complete(server, "m", [1, 2], 16)["error"]
    bar = measure([8], [1, 2], url=server, model="m", steps=16, reps=1)
    assert bar["kind"] == "none" and bar["contexts"][0]["tok_s"] is None


def test_a_stream_that_isnt_json_is_not_a_measurement(server, no_subprocess):
    FakeVllm.mode = "garbage"
    bar = measure([8], [1, 2], url=server, model="m", steps=4, reps=1)
    assert bar["kind"] == "none" and "isn't JSON" in bar["why"]


def test_the_cli_writes_no_bar_without_a_server_or_sparkforge_on_path(tmp_path, monkeypatch, no_subprocess):
    # Launched by path (./target/debug/sparkforge onboard ...) with no sparkforge on PATH.
    monkeypatch.setenv("PATH", "")
    (tmp_path / "prompts.json").write_text(json.dumps({"fixed": [[1, 2, 3]]}))
    out = tmp_path / "speedbar.json"
    assert main(["speedbar", "--prompts", str(tmp_path / "prompts.json"), "--out", str(out)]) == 0
    bar = json.loads(out.read_text())
    assert bar["kind"] == "none" and [c["ctx"] for c in bar["contexts"]] == [4096, 32768]


@pytest.mark.parametrize("args", [["--steps", "1"], ["--url", "http://x"], ["--reps", "0"]])
def test_the_cli_rejects_settings_that_cant_measure(tmp_path, args):
    with pytest.raises(SystemExit) as e:
        main(["speedbar", "--prompts", str(tmp_path / "p.json"), "--out", str(tmp_path / "o.json"), *args])
    assert e.value.code == 2
