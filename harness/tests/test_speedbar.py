import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sparkforge_harness.speedbar import context_prompt, decode_rate, measure, vllm_bar


def test_a_context_prompt_has_exactly_ctx_tokens():
    assert context_prompt([1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]
    assert context_prompt([5, 6], 1) == [5]


def test_decode_rate_leaves_out_the_first_chunk():
    # 1 token in the first chunk at 0.5 s, then 4 more by 0.9 s: 4 tokens in 0.4 s.
    assert decode_rate([0.5, 0.6, 0.7, 0.8, 0.9], [1, 1, 1, 1, 1], 5) == pytest.approx(10.0)
    assert decode_rate([0.5], [1], 1) is None


class FakeVllm(BaseHTTPRequestHandler):
    bodies: list = []
    status = 200

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeVllm.bodies.append(body)
        if FakeVllm.status != 200:
            self.send_response(FakeVllm.status)
            self.end_headers()
            self.wfile.write(b"model not found")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(body["max_tokens"]):
            chunk = {"choices": [{"text": "x", "token_ids": [i]}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
        usage = {"choices": [], "usage": {"completion_tokens": body["max_tokens"]}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    FakeVllm.bodies, FakeVllm.status = [], 200
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_the_vllm_bar_sends_token_ids_greedy_and_takes_the_median(server):
    bar = vllm_bar(server, "m", [7, 8, 9], [5, 10], steps=4, reps=3)
    assert bar["kind"] == "vllm" and [c["ctx"] for c in bar["contexts"]] == [5, 10]
    assert all(len(c["runs_tok_s"]) == 3 and c["tok_s"] > 0 for c in bar["contexts"])
    b = FakeVllm.bodies[0]
    assert b["prompt"] == [7, 8, 9, 7, 8] and b["temperature"] == 0
    assert b["min_tokens"] == b["max_tokens"] == 4 and b["ignore_eos"] is True


FAKE_SPARKFORGE = [sys.executable, "-c",
                   "import json,sys; c=int(sys.argv[sys.argv.index('--ctx')+1]); "
                   "print(json.dumps({'budget': {'decode_tok_s_ceiling': 100000/c}}))"]


def test_without_a_server_the_bar_is_the_planner_ceiling_and_says_so():
    bar = measure("cfg.json", [4096, 32768], [1], url=None, model=None, sparkforge=FAKE_SPARKFORGE)
    assert bar["kind"] == "planner" and "no vLLM server" in bar["why"]
    assert [c["tok_s"] for c in bar["contexts"]] == pytest.approx([100000 / 4096, 100000 / 32768])


def test_when_vllm_cant_serve_the_model_the_bar_falls_back_to_the_planner(server):
    FakeVllm.status = 404
    bar = measure("cfg.json", [4096], [1], url=server, model="m", sparkforge=FAKE_SPARKFORGE, steps=2, reps=1)
    assert bar["kind"] == "planner" and "HTTP 404" in bar["why"]
