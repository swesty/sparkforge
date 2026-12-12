"""The budget proxy against a stub endpoint (spec `model-onboarding`, the proxy requirements; `tasks.md` 6.2)."""
import json
import shutil
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from sparkforge_harness import proxy as px


class Stub:
    """An OpenAI-compatible endpoint that bills one prompt token per byte of the body it receives
    (plus `template`), and a completion of `completion` tokens or the cap, whichever is smaller."""

    def __init__(self, *, template=0, completion=10**9, reject_field=None, overbill=None, stall_after_usage=0,
                 linger_after_done=None, split_usage=False):
        self.linger_after_done = linger_after_done  # an Event a stream waits on, open, after [DONE]
        self.split_usage = split_usage              # send the usage event over two data: lines
        self.template, self.completion, self.reject_field = template, completion, reject_field
        self.overbill = overbill                    # report this many completion tokens whatever the cap
        self.stall_after_usage = stall_after_usage  # seconds a stream stalls after its usage event
        self.close_before_done = False              # end a stream (cleanly) before its [DONE] event
        self.unterminated_done = False              # send [DONE] without its blank line, then close
        self.progress_then_close = False            # a delta carrying interim usage, then close
        self.content_type = "text/event-stream"     # what a stream is labelled
        self.echo_key_401 = False                   # answer 401 quoting the Authorization header
        self.error_type = "application/json"        # the Content-Type of that 401
        self.bodies: list[dict] = []
        self.headers: list[dict] = []
        self.close_next = 0      # close the connection after reading this many requests, without replying
        self.hold: threading.Event | None = None
        self.arrived = threading.Event()
        stub = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):  # noqa: N802
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                body = json.loads(raw)
                stub.bodies.append(body)
                stub.headers.append(dict(self.headers))
                stub.arrived.set()
                if stub.close_next:
                    stub.close_next -= 1
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                if stub.hold is not None:
                    stub.hold.wait(10)
                if stub.echo_key_401:
                    return self._json(401, {"error": {"message": f"bad header: Authorization: {self.headers['Authorization']}"}},
                                      stub.error_type)
                if stub.reject_field and stub.reject_field in body:
                    return self._json(400, {"error": {"message": f"unsupported parameter {stub.reject_field}"}})
                cap = body.get("max_tokens", body.get("max_completion_tokens"))
                usage = {"prompt_tokens": len(raw) + stub.template,
                         "completion_tokens": stub.overbill if stub.overbill is not None else min(cap, stub.completion)}
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", stub.content_type)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if stub.progress_then_close:
                        progress = {"prompt_tokens": usage["prompt_tokens"], "completion_tokens": 1}
                        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "h"}, "finish_reason": None}],
                                                                  "usage": progress}).encode() + b"\n\n")
                        self.close_connection = True
                        return
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
                    if (body.get("stream_options") or {}).get("include_usage"):
                        if stub.split_usage:
                            self.wfile.write(b'data: {"choices": [], "usage":\ndata: ' + json.dumps(usage).encode() + b"}\n\n")
                        else:
                            self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
                        if stub.stall_after_usage:
                            self.wfile.flush()
                            time.sleep(stub.stall_after_usage)
                            self.close_connection = True
                            return
                    if stub.close_before_done:
                        self.close_connection = True
                        return
                    if stub.unterminated_done:
                        self.wfile.write(b"data: [DONE]\n")
                        self.close_connection = True
                        return
                    self.wfile.write(b"data: [DONE]\n\n")
                    if stub.linger_after_done is not None:
                        self.wfile.flush()
                        stub.linger_after_done.wait(10)
                    self.close_connection = True
                    return
                self._json(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": usage})

            def _json(self, status, obj, ctype="application/json"):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.server.shutdown()


def model(**kw):
    kw.setdefault("model", "coder-1")
    kw.setdefault("cap_field", "max_tokens")
    kw.setdefault("prompt_overhead", 0)
    return px.ModelConfig(**kw)


def start(tmp_path, stub, *, m=None, roles=None, default=256, **cfg):
    m = m or model()
    roles = roles or {"implementer": px.RoleConfig(m, default)}
    cfg.setdefault("token_limit", 1000)
    p = px.Proxy(px.ProxyConfig(endpoint=stub.url, api_key="sk-test-secret-key", roles=roles, **cfg), tmp_path / "proxy.jsonl")
    server = px.serve(p)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    return p, base, server


def post(url, body, headers=None):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def chat(text="x", **kw):
    return {"model": "whatever", "messages": [{"role": "user", "content": text}], **kw}


def sized(n, **kw):
    """A chat body of exactly `n` bytes as the proxy forwards it (model renamed, cap in one field)."""
    probe = {"model": "coder-1", "messages": [{"role": "user", "content": ""}], **kw}
    pad = n - len(json.dumps(probe).encode())
    assert pad >= 0
    return chat("y" * pad, **kw)


def test_a_request_after_the_limit_is_refused_and_the_run_stops(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=300)
    s, _ = post(f"{base}/implementer/v1/chat/completions", sized(100, max_tokens=50))
    assert s == 200 and p.budget.tokens == 150  # the stub billed 100 prompt and 50 completion tokens
    # 150 left: 100 for the input, and the cap of 500 is lowered to the other 50.
    s, _ = post(f"{base}/implementer/v1/chat/completions", sized(100, max_tokens=500))
    assert s == 200 and stub.bodies[-1]["max_tokens"] == 50
    # The body sent carried "50", a digit shorter than the "500" estimated, so 299 are charged: one
    # left can't hold an input token and an output token, so the limit is reached.
    assert p.budget.tokens == 299 and "token limit (300)" in p.stop_reason
    s, body = post(f"{base}/implementer/v1/chat/completions", sized(100, max_tokens=1))
    assert s == 429 and b"the run is stopped" in body
    assert len(stub.bodies) == 2
    assert p.usage()["by_role_model"]["implementer/coder-1"]["charged_tokens"] == 299


def test_several_choices_never_reach_the_endpoint(tmp_path, stub):
    p, base, _ = start(tmp_path, stub)
    for extra in ({"n": 4}, {"best_of": 2}, {"n": "1"}, {"n": True}):
        s, body = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=800, **extra))
        assert s == 400, extra
    assert stub.bodies == []
    s, _ = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=10, n=1))
    assert s == 200 and len(stub.bodies) == 1


def test_only_max_completion_tokens_reaches_a_max_tokens_endpoint_as_max_tokens_at_the_reserved_cap(tmp_path):
    stub = Stub(reject_field="max_completion_tokens")
    p, base, _ = start(tmp_path, stub, token_limit=1000)
    s, body = post(f"{base}/implementer/v1/chat/completions", {**sized(100), "max_completion_tokens": 5000})
    sent = stub.bodies[-1]
    assert "max_completion_tokens" not in sent
    assert sent["max_tokens"] <= 900
    rec = p.records[-1]
    assert sent["max_tokens"] == rec["reserved_output"]
    stub.server.shutdown()


def test_only_max_tokens_reaches_a_max_completion_tokens_endpoint_as_that_field(tmp_path):
    stub = Stub(reject_field="max_tokens")
    p, base, _ = start(tmp_path, stub, m=model(cap_field="max_completion_tokens"), token_limit=100_000)
    s, _ = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=500))
    assert s == 200
    assert stub.bodies[-1]["max_completion_tokens"] == 500 and "max_tokens" not in stub.bodies[-1]
    stub.server.shutdown()


def test_the_role_default_cap_applies_when_a_request_gives_none(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, default=64, token_limit=100_000)
    post(f"{base}/implementer/v1/chat/completions", chat())
    assert stub.bodies[-1]["max_tokens"] == 64


def test_conflicting_caps_never_reach_the_endpoint(tmp_path, stub):
    p, base, _ = start(tmp_path, stub)
    s, body = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=100, max_completion_tokens=5000))
    assert s == 400 and b"differ" in body
    for bad in (0, -1, "5", 1.5, True):
        s, _ = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=bad))
        assert s == 400, bad
    assert stub.bodies == []
    s, _ = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=10, max_completion_tokens=10))
    assert s == 200


def test_a_server_side_template_beyond_the_allowance_stops_the_run_naming_the_model(tmp_path):
    stub = Stub(template=50)
    p, base, _ = start(tmp_path, stub, m=model(prompt_overhead=20), token_limit=100_000)
    s, _ = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=10))
    assert s == 200  # the response is relayed; the run stops on it
    assert p.stop_reason and "coder-1" in p.stop_reason and "estimate" in p.stop_reason
    s, _ = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=10))
    assert s == 429 and len(stub.bodies) == 1
    stub.server.shutdown()


def test_an_allowance_that_covers_the_template_keeps_running(tmp_path):
    stub = Stub(template=50)
    p, base, _ = start(tmp_path, stub, m=model(prompt_overhead=50), token_limit=100_000)
    for _ in range(3):
        assert post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=10))[0] == 200
    assert p.stop_reason is None
    stub.server.shutdown()


def test_a_long_prompt_near_the_limit_never_reaches_the_endpoint(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=1000)
    s, body = post(f"{base}/implementer/v1/chat/completions", chat("z" * 16_000, max_tokens=100))
    assert s == 429 and b"don't fit" in body
    assert stub.bodies == []
    assert p.budget.tokens == 0 and p.stop_reason is None


def test_two_concurrent_requests_cant_both_spend_the_remainder(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=1000)
    stub.hold = threading.Event()
    first: list = []
    t = threading.Thread(target=lambda: first.append(post(f"{base}/implementer/v1/chat/completions", sized(100, max_tokens=800))))
    t.start()
    assert stub.arrived.wait(10)
    # The first is at the endpoint with 100 + 800 reserved; 100 are left, which the second's input
    # alone overruns at any cap.
    assert stub.bodies[0]["max_tokens"] == 800
    s, body = post(f"{base}/implementer/v1/chat/completions", sized(150, max_tokens=800))
    assert s == 429 and b"don't fit" in body
    stub.hold.set()
    t.join(10)
    assert first[0][0] == 200 and len(stub.bodies) == 1


def test_a_connection_lost_after_billing_stays_charged_and_the_retry_is_reserved_separately(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    stub.close_next = 1
    s, _ = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=100))
    assert s == 502
    lost = p.records[-1]
    assert lost["outcome"] == "unreconciled"
    assert lost["charged_tokens"] == lost["input_estimate"] + lost["reserved_output"]
    s, _ = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=100))
    assert s == 200
    retry = p.records[-1]
    assert retry["outcome"] == "settled" and retry["id"] != lost["id"]
    assert p.budget.tokens == lost["charged_tokens"] + retry["prompt_tokens"] + retry["completion_tokens"]
    u = p.usage()["by_role_model"]["implementer/coder-1"]
    assert u["unreconciled"] == 1 and u["settled"] == 1
    lines = [json.loads(line) for line in (tmp_path / "proxy.jsonl").read_text().splitlines()]
    assert [r["outcome"] for r in lines] == ["unreconciled", "settled"]


def test_an_error_reply_without_usage_is_unreconciled(tmp_path):
    stub = Stub(reject_field="max_tokens")
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    s, body = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=10))
    assert s == 400 and b"unsupported parameter" in body  # the endpoint's own error, relayed
    assert p.records[-1]["outcome"] == "unreconciled"
    stub.server.shutdown()


def test_a_dollar_limit_stops_at_the_configured_prices(tmp_path):
    stub = Stub(completion=100)
    # $3 in and $15 out per million tokens, a $0.01 limit: about $0.0018 per 100-byte, 100-token request.
    p, base, _ = start(tmp_path, stub, m=model(input_price="3", output_price="15"), token_limit=None,
                       dollar_limit="0.01")
    statuses = [post(f"{base}/implementer/v1/chat/completions", sized(100, max_tokens=100))[0] for _ in range(8)]
    # Five at $0.0018, then a sixth whose cap is lowered to the $0.0007 left after its input.
    assert statuses[:6] == [200] * 6 and set(statuses[6:]) == {429}
    assert stub.bodies[5]["max_tokens"] == 46
    assert p.stop_reason and "dollar limit" in p.stop_reason
    settled = [r for r in p.records if r["outcome"] == "settled"]
    spent = sum(Fraction(r["prompt_tokens"] * 3 + r["completion_tokens"] * 15, 1_000_000) for r in settled)
    assert p.budget.dollars == spent
    # Under the limit by less than one input token and one output token cost.
    assert 0 <= Fraction("0.01") - spent < Fraction(3 + 15, 1_000_000)
    assert p.usage()["by_role_model"]["implementer/coder-1"]["charged_dollars"] == spent
    assert p.usage()["overshoot_dollars"] == 0
    stub.server.shutdown()


def test_usage_is_kept_per_role_and_model(tmp_path, stub):
    roles = {"implementer": px.RoleConfig(model(model="big"), 64), "reviewer": px.RoleConfig(model(model="small"), 32)}
    p, base, _ = start(tmp_path, stub, roles=roles, token_limit=100_000)
    post(f"{base}/implementer/v1/chat/completions", chat())
    post(f"{base}/implementer/v1/chat/completions", chat())
    post(f"{base}/reviewer/v1/chat/completions", chat())
    assert [b["model"] for b in stub.bodies] == ["big", "big", "small"]
    u = p.usage()["by_role_model"]
    assert u["implementer/big"]["settled"] == 2 and u["reviewer/small"]["settled"] == 1
    assert u["implementer/big"]["completion_tokens"] == 128 and u["reviewer/small"]["completion_tokens"] == 32
    lines = [json.loads(line) for line in (tmp_path / "proxy.jsonl").read_text().splitlines()]
    assert {(r["role"], r["model"]) for r in lines} == {("implementer", "big"), ("reviewer", "small")}


def test_other_routes_and_roles_are_refused_unsent(tmp_path, stub):
    p, base, _ = start(tmp_path, stub)
    for path in ("/v1/chat/completions", "/implementer/v1/completions", "/implementer/v1/embeddings",
                 "/planner/v1/chat/completions", "/implementer/v1/chat/completions/../x"):
        s, _ = post(base + path, chat(max_tokens=5))
        assert s == 404, path
    req = urllib.request.Request(f"{base}/implementer/v1/models")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=10)
    assert e.value.code == 404
    assert stub.bodies == []


def test_the_key_is_the_proxys_and_never_the_agents(tmp_path, stub):
    p, base, _ = start(tmp_path, stub)
    post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=5), headers={"Authorization": "Bearer agent-made-up"})
    assert stub.headers[-1]["Authorization"] == "Bearer sk-test-secret-key"
    assert "sk-test-secret-key" not in (tmp_path / "proxy.jsonl").read_text()
    assert "sk-test-secret-key" not in repr(p.config)


def test_a_stream_is_asked_for_usage_and_settled_from_it(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=100_000)
    s, body = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=20, stream=True))
    assert s == 200 and b"data: [DONE]" in body and b'"usage"' in body
    assert stub.bodies[-1]["stream_options"] == {"include_usage": True}
    assert p.records[-1]["outcome"] == "settled" and p.records[-1]["completion_tokens"] == 20


def test_an_exact_tokenizer_count_replaces_the_estimate(tmp_path, stub):
    m = model(prompt_overhead=None, tokenizer="unused-path")
    p = px.Proxy(px.ProxyConfig(endpoint=stub.url, api_key=KEY, roles={"implementer": px.RoleConfig(m, 16)},
                                token_limit=100_000),
                 tmp_path / "proxy.jsonl", counters={"coder-1": lambda body: 10**6 if any(m.get("content") for m in body.get("messages") or []) else 1})
    base = f"http://127.0.0.1:{px.serve(p).server_address[1]}"
    s, _ = post(f"{base}/implementer/v1/chat/completions", chat())
    assert s == 429  # a million counted tokens don't fit in 100,000
    p.counters["coder-1"] = lambda body: 7_000
    s, _ = post(f"{base}/implementer/v1/chat/completions", chat())
    assert s == 200 and p.records[-1]["input_estimate"] == 7_000

    def broken(body):
        raise ValueError("no template")
    p.counters["coder-1"] = broken
    s, body = post(f"{base}/implementer/v1/chat/completions", chat())
    assert s == 400 and b"no template" in body and p.records[-1]["outcome"] == "refused"
    assert len(stub.bodies) == 1


def test_a_real_chat_template_counts_input(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    words = ["<s>", "user", "assistant", ":", "hello", "there", "[UNK]"]
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]")
    fast.chat_template = ("{% for m in messages %}<s> {{ m['role'] }} : {{ m['content'] }} {% endfor %}"
                          "{% if add_generation_prompt %}<s> assistant :{% endif %}")
    fast.save_pretrained(tmp_path / "tok")
    count = px.tokenizer_counter(str(tmp_path / "tok"))
    # <s> user : hello there  +  <s> assistant :
    assert count(chat("hello there")) == 8


def test_a_unix_socket_serves_the_same_proxy(tmp_path, stub):
    p = px.Proxy(px.ProxyConfig(endpoint=stub.url, api_key=KEY, roles={"implementer": px.RoleConfig(model(), 8)},
                                token_limit=10_000), tmp_path / "proxy.jsonl")
    short = tempfile.mkdtemp(prefix="px", dir="/tmp")  # macOS caps a socket path at 104 bytes
    sock = Path(short) / "proxy.sock"
    server = px.serve(p, unix_socket=sock)
    c = socket.socket(socket.AF_UNIX)
    c.connect(str(sock))
    data = json.dumps(chat()).encode()
    c.sendall(b"POST /implementer/v1/chat/completions HTTP/1.1\r\nHost: proxy\r\nContent-Type: application/json\r\n"
              b"Content-Length: " + str(len(data)).encode() + b"\r\nConnection: close\r\n\r\n" + data)
    reply = b""
    while chunk := c.recv(65536):
        reply += chunk
    assert reply.startswith(b"HTTP/1.1 200") and b'"usage"' in reply
    server.shutdown()
    with pytest.raises(FileExistsError):  # not closed yet: a live listener is never replaced
        px.serve(p, unix_socket=sock)
    server.server_close()
    assert not sock.exists()
    p2 = px.Proxy(px.ProxyConfig(endpoint=stub.url, api_key=KEY, roles={"implementer": px.RoleConfig(model(), 8)},
                                 token_limit=10_000), tmp_path / "proxy2.jsonl")
    server = px.serve(p2, unix_socket=sock)  # the next run listens at the same path
    c = socket.socket(socket.AF_UNIX)
    c.connect(str(sock))
    c.sendall(b"POST /implementer/v1/chat/completions HTTP/1.1\r\nHost: proxy\r\nContent-Type: application/json\r\n"
              b"Content-Length: " + str(len(data)).encode() + b"\r\nConnection: close\r\n\r\n" + data)
    reply = b""
    while chunk := c.recv(65536):
        reply += chunk
    assert reply.startswith(b"HTTP/1.1 200")
    server.shutdown()
    server.server_close()
    shutil.rmtree(short)


@pytest.mark.parametrize("kw, msg", [
    ({"token_limit": None}, "neither a token nor a dollar limit"),
    ({"token_limit": None, "dollar_limit": "5"}, "no input_price or output_price"),
    ({"min_output": 0}, "minimum output"),
    ({"endpoint": "ftp://x"}, "not an http"),
])
def test_a_config_that_cant_bound_spending_is_refused(kw, msg):
    base = dict(endpoint="https://api.example.com/v1", api_key=KEY, roles={"implementer": px.RoleConfig(model(), 8)},
                token_limit=1000)
    with pytest.raises(px.ConfigError, match=msg):
        px.ProxyConfig(**{**base, **kw})


def test_a_model_needs_a_tokenizer_or_an_allowance_and_a_known_cap_field():
    with pytest.raises(px.ConfigError, match="neither a tokenizer nor a prompt overhead"):
        px.ModelConfig(model="m", cap_field="max_tokens")
    with pytest.raises(px.ConfigError, match="output cap field"):
        px.ModelConfig(model="m", cap_field="max_output_tokens", prompt_overhead=0)


# -- review cycle 1 ----------------------------------------------------------------------------------

URL = "/implementer/v1/chat/completions"
KEY = "sk-test-key-000000"


def test_an_open_reservation_doesnt_stop_a_run_that_still_has_budget(tmp_path):
    stub = Stub(completion=1)
    p, base, _ = start(tmp_path, stub, token_limit=400)
    gate = threading.Event()
    stub.hold = gate
    first: list = []
    t = threading.Thread(target=lambda: first.append(post(base + URL, sized(100, max_tokens=199))))
    t.start()
    assert stub.arrived.wait(10)
    stub.hold = None  # only the first request waits
    # A holds 100 + 199; B fits in the last 101 and spends 100 + 1.
    s, _ = post(base + URL, sized(100, max_tokens=1))
    assert s == 200 and p.budget.tokens == 400
    assert p.stop_reason is None  # A's open reservation is not spending
    gate.set()
    t.join(10)
    assert first[0][0] == 200 and p.usage()["charged_tokens"] == 202
    s, _ = post(base + URL, sized(100, max_tokens=50))
    assert s == 200 and len(stub.bodies) == 3
    stub.server.shutdown()


def test_a_remainder_smaller_than_the_smallest_chat_request_stops_the_run(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=160)
    smallest = len(json.dumps({"model": "coder-1", "messages": [{"role": "user", "content": ""}], "max_tokens": 1}).encode())
    assert dict((m.model, n) for m, n in p.smallest) == {"coder-1": smallest} and smallest == 84
    s, _ = post(base + URL, sized(100, max_tokens=10))
    assert s == 200 and p.usage()["charged_tokens"] == 110
    # 50 left: a request needs a `messages` array, and the smallest one counts 84 bytes.
    assert p.stop_reason and "token limit (160)" in p.stop_reason, p.stop_reason


def test_a_remainder_that_fits_the_smallest_chat_request_keeps_the_run_going(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=110 + 84 + 1)
    s, _ = post(base + URL, sized(100, max_tokens=10))
    assert s == 200 and p.stop_reason is None
    s, _ = post(base + URL, chat("", max_tokens=1))  # exactly the smallest request
    assert s == 200 and len(stub.bodies) == 2


def test_an_oversized_prompt_leaves_the_run_going_when_a_smaller_request_fits(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=1000)
    s, _ = post(base + URL, sized(2000, max_tokens=1))
    assert s == 429 and p.stop_reason is None
    s, _ = post(base + URL, sized(100, max_tokens=1))
    assert s == 200


class Recorder:
    """An endpoint that redirects every request to `to`, or, with no `to`, records every request."""

    def __init__(self, to=None):
        self.seen: list[tuple[str, str | None]] = []
        rec = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _any(self):
                n = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(n)
                rec.seen.append((self.command, self.headers.get("Authorization")))
                self.send_response(302 if to else 200)
                if to:
                    self.send_header("Location", to)
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = do_POST = do_PUT = _any  # noqa: N815

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"


def test_a_redirect_is_not_followed_and_the_key_stays_with_the_endpoint(tmp_path):
    other = Recorder()
    redirecting = Recorder(to=other.url + "/chat/completions")
    p, base, _ = start(tmp_path, redirecting, token_limit=10_000)
    s, body = post(base + URL, chat(max_tokens=10))
    assert s == 502 and b"redirected (302)" in body
    assert b"127.0.0.1:" + str(other.server.server_address[1]).encode() not in body  # the agent isn't told where
    assert redirecting.seen == [("POST", "Bearer sk-test-secret-key")]
    assert other.seen == []
    assert p.records[-1]["outcome"] == "unreconciled"
    for r in (other, redirecting):
        r.server.shutdown()


def test_a_ledger_that_cant_be_written_stops_the_run_and_still_relays_the_reply(tmp_path, stub, monkeypatch):
    p, base, _ = start(tmp_path, stub, token_limit=10_000)

    def full(fd):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(px.os, "fsync", full)
    s, body = post(base + URL, chat(max_tokens=10))
    assert s == 200 and json.loads(body)["choices"][0]["message"]["content"] == "ok"
    assert p.stop_reason and "ledger" in p.stop_reason and "No space left" in p.stop_reason
    assert p.records[-1]["outcome"] == "settled" and p.usage()["charged_tokens"] > 0
    s, body = post(base + URL, chat(max_tokens=10))
    assert s == 429 and b"the run is stopped" in body
    assert len(stub.bodies) == 1


def stream_until_closed(url, body):
    """Status, and either the whole body or the IncompleteRead a broken-off response raises."""
    import http.client
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        try:
            return r.status, r.read()
        except http.client.IncompleteRead as e:
            return r.status, e


def test_usage_a_stream_carried_before_failing_is_settled(tmp_path):
    import http.client
    stub = Stub(template=1, stall_after_usage=3)
    p, base, _ = start(tmp_path, stub, token_limit=10_000, timeout_s=1)
    s, got = stream_until_closed(base + URL, chat(max_tokens=10, stream=True))
    # The agent sees the stream break off, with what came before it.
    assert s == 200 and isinstance(got, http.client.IncompleteRead) and b'"usage"' in got.partial
    r = p.records[-1]
    assert "error" in r and r["outcome"] == "settled", r
    assert r["prompt_tokens"] == r["input_estimate"] + 1 and r["completion_tokens"] == 10
    assert p.stop_reason and "against an input estimate" in p.stop_reason
    stub.server.shutdown()


def test_a_request_being_counted_when_the_run_stops_is_never_sent(tmp_path, stub):
    counting, release = threading.Event(), threading.Event()

    def count(body):
        text = json.dumps(body.get("messages") or [])
        if "slow" in text:
            counting.set()
            release.wait(10)
        return 1  # every body is billed above this, so the first settled request stops the run

    m = model(prompt_overhead=None, tokenizer="unused")
    p = px.Proxy(px.ProxyConfig(endpoint=stub.url, api_key=KEY, roles={"implementer": px.RoleConfig(m, 16)},
                                token_limit=100_000), tmp_path / "proxy.jsonl", counters={"coder-1": count})
    base = f"http://127.0.0.1:{px.serve(p).server_address[1]}"
    slow: list = []
    t = threading.Thread(target=lambda: slow.append(post(base + URL, chat("slow"))))
    t.start()
    assert counting.wait(10)  # A has passed the first stop check and is counting
    s, _ = post(base + URL, chat("fast"))
    assert s == 200 and p.stop_reason and "against an input estimate of 1" in p.stop_reason
    release.set()
    t.join(10)
    assert slow[0][0] == 429 and b"the run is stopped" in slow[0][1]
    assert len(stub.bodies) == 1


def test_output_beyond_the_cap_sent_stops_the_run(tmp_path):
    stub = Stub(overbill=300)
    p, base, _ = start(tmp_path, stub, token_limit=600)
    s, _ = post(base + URL, sized(100, max_tokens=10))
    assert s == 200
    r = p.records[-1]
    assert r["completion_tokens"] == 300 and r["charged_tokens"] == 400  # the whole usage is recorded
    assert p.stop_reason and "300 completion tokens against the cap of 10" in p.stop_reason
    s, _ = post(base + URL, sized(100, max_tokens=10))
    assert s == 429 and len(stub.bodies) == 1
    stub.server.shutdown()


# -- review cycle 2 ----------------------------------------------------------------------------------

def test_exhaustion_needs_one_role_to_fit_both_limits():
    a = model(model="a", input_price=10, output_price=10)   # smallest request: 41 tokens, $0.000410
    b = model(model="b", input_price=1, output_price=1)     # smallest request: 101 tokens, $0.000101
    # 50 tokens and $0.000200 left: a fits the tokens but not the dollars, b the dollars but not the tokens.
    bud = px.Budget(50, Fraction("0.0002"), [(a, 40), (b, 100)], 1)
    assert bud._exhausted() and "no role's smallest request fits" in bud._exhausted()
    assert px.Budget(50, Fraction("0.0005"), [(a, 40), (b, 100)], 1)._exhausted() is None   # a fits both
    assert px.Budget(150, Fraction("0.0002"), [(a, 40), (b, 100)], 1)._exhausted() is None  # b fits both


def test_a_request_admitted_before_the_stop_is_released_unsent(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    at_gate, go = threading.Event(), threading.Event()
    permit = p.budget.permit

    def slow_permit(r):
        at_gate.set()
        go.wait(10)
        return permit(r)
    p.budget.permit = slow_permit
    out: list = []
    t = threading.Thread(target=lambda: out.append(post(base + URL, chat(max_tokens=10))))
    t.start()
    assert at_gate.wait(10)
    assert p.budget.held_tokens > 0  # admitted, holding its reservation
    p.stop("stopped by the test")
    go.set()
    t.join(10)
    assert out[0][0] == 429 and b"the run is stopped" in out[0][1]
    assert stub.bodies == [] and p.budget.tokens == 0
    assert p.records[-1]["outcome"] == "refused"


def test_a_streams_done_arrives_after_its_charge_is_settled(tmp_path):
    import http.client
    linger = threading.Event()
    stub = Stub(completion=1, linger_after_done=linger)
    p, base, server = start(tmp_path, stub, token_limit=1000)
    settle = p.budget.settle

    def slow_settle(r, used):  # a slow settle shows whether [DONE] waits for it
        time.sleep(0.5)
        return settle(r, used)
    p.budget.settle = slow_settle
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    body = json.dumps(sized(200, max_tokens=800, stream=True, stream_options={"include_usage": True})).encode()
    conn.request("POST", URL, body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    while (line := resp.readline()) and line.strip() != b"data: [DONE]":
        pass
    assert line.strip() == b"data: [DONE]"
    # The endpoint still holds the stream open, and the charge is already settled: nothing held.
    assert not linger.is_set() and p.budget.held_tokens == 0
    spent = p.budget.spent_tokens
    assert spent == stub_billed(p) == 201
    # 200 + 800 were reserved, the whole limit; with them still held the follow-up would not fit.
    s, _ = post(base + URL, sized(100, max_tokens=700))
    assert s == 200
    linger.set()
    conn.close()
    stub.server.shutdown()


def stub_billed(p):
    r = [r for r in p.records if r.get("outcome") == "settled"][-1]
    return r["prompt_tokens"] + r["completion_tokens"]


def test_usage_split_across_data_lines_is_settled(tmp_path):
    stub = Stub(overbill=300, split_usage=True)
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    s, body = post(base + URL, chat(max_tokens=10, stream=True))
    assert s == 200 and b'"usage":\ndata: ' in body  # relayed as it came
    r = p.records[-1]
    assert r["outcome"] == "settled" and r["completion_tokens"] == 300
    assert p.stop_reason and "300 completion tokens against the cap of 10" in p.stop_reason
    s, _ = post(base + URL, chat(max_tokens=10, stream=True))
    assert s == 429 and len(stub.bodies) == 1
    stub.server.shutdown()


def test_sse_events_joins_data_lines_and_tolerates_crlf_and_comments():
    lines = [b": keep-alive\r\n", b"\r\n", b"event: x\n", b"data:{\"a\":\n", b"data: 1}\n", b"\n", b"data: [DONE]"]
    events = list(px.sse_events(iter(lines)))
    assert [(d, ended) for _, d, ended in events] == [(None, True), ('{"a":\n1}', True), ("[DONE]", False)]
    assert b"".join(raw for raw, _, _ in events) == b"".join(lines)


def test_an_environment_proxy_never_sees_the_request(tmp_path, monkeypatch):
    recorder = Recorder()
    host, port = recorder.server.server_address
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(k, f"http://{host}:{port}")
    for k in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(k, raising=False)
    m = model()
    p = px.Proxy(px.ProxyConfig(endpoint="https://coding.invalid/v1", api_key="sk-test-secret-key",
                                roles={"implementer": px.RoleConfig(m, 16)}, token_limit=10_000, timeout_s=5),
                 tmp_path / "proxy.jsonl")
    base = f"http://127.0.0.1:{px.serve(p).server_address[1]}"
    monkeypatch.setenv("no_proxy", "127.0.0.1")  # the test's own request to the proxy goes direct
    s, _ = post(base + URL, chat(max_tokens=10))
    assert s == 502  # coding.invalid doesn't resolve; the point is where the request didn't go
    assert recorder.seen == []
    recorder.server.shutdown()


# -- review cycle 3 ----------------------------------------------------------------------------------

def test_a_stream_the_endpoint_breaks_off_reaches_the_agent_as_incomplete(tmp_path):
    import http.client
    stub = Stub(completion=1)
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    s, body = stream_until_closed(base + URL, chat(max_tokens=10, stream=True))
    assert s == 200 and isinstance(body, bytes) and body.rstrip().endswith(b"data: [DONE]")  # a whole stream
    stub.close_before_done = True
    s, got = stream_until_closed(base + URL, chat(max_tokens=10, stream=True))
    assert s == 200 and isinstance(got, http.client.IncompleteRead), got
    assert b'"delta"' in got.partial and b"[DONE]" not in got.partial
    r = p.records[-1]
    assert r["error"] == "the endpoint's stream ended before [DONE]"
    assert r["outcome"] == "settled" and r["completion_tokens"] == 1  # the usage it did send still counts
    stub.server.shutdown()


@pytest.mark.parametrize("endpoint, key, ok", [
    ("http://coding.example.com/v1", "sk-test-key-000000", False),
    ("http://10.0.0.5:8000/v1", "sk-test-key-000000", False),
    ("http://coding.example.com/v1", "", True),
    ("http://127.0.0.1:8000/v1", "sk-test-key-000000", True),
    ("http://localhost:8000/v1", "sk-test-key-000000", True),
    ("http://[::1]:8000/v1", "sk-test-key-000000", True),
    ("https://coding.example.com/v1", "sk-test-key-000000", True),
])
def test_a_key_goes_over_plain_http_only_on_loopback(endpoint, key, ok):
    make = lambda: px.ProxyConfig(endpoint=endpoint, api_key=key, roles={"implementer": px.RoleConfig(model(), 8)},
                                  token_limit=1000)
    if ok:
        make()
    else:
        with pytest.raises(px.ConfigError, match="cleartext"):
            make()


def test_a_request_that_fits_at_a_shorter_cap_is_sent_at_it(tmp_path, stub):
    smallest = len(json.dumps({"model": "coder-1", "messages": [{"role": "user", "content": ""}], "max_tokens": 1}).encode())
    p, base, _ = start(tmp_path, stub, token_limit=smallest + 1)
    # At 256 the body is two bytes longer than at 1, so only a one-digit cap fits.
    s, _ = post(base + URL, chat("", max_tokens=256))
    assert s == 200 and stub.bodies[-1]["max_tokens"] == 1
    assert p.usage()["charged_tokens"] == smallest + 1


def test_a_limit_no_request_fits_stops_the_run_before_any_request(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=1)
    assert p.stop_reason and "the budget is spent" in p.stop_reason
    s, _ = post(base + URL, chat("", max_tokens=1))
    assert s == 429 and stub.bodies == []


def test_a_free_model_keeps_dollar_accounting_exact(tmp_path, stub):
    free = model(model="free-1", input_price=0, output_price=0)
    paid = model(model="paid-1", input_price=0, output_price=100)  # $0.0001 per output token
    p, base, _ = start(tmp_path, stub, roles={"free": px.RoleConfig(free, 8), "paid": px.RoleConfig(paid, 8)},
                       token_limit=None, dollar_limit=Fraction("0.0003"))
    assert post(base + "/free/v1/chat/completions", chat(max_tokens=5))[0] == 200
    assert post(base + "/paid/v1/chat/completions", chat(max_tokens=2))[0] == 200
    s, _ = post(base + "/paid/v1/chat/completions", chat(max_tokens=1))  # exactly the last $0.0001
    assert s == 200 and stub.bodies[-1]["max_tokens"] == 1
    u = p.usage()
    assert type(u["charged_dollars"]) is Fraction and u["charged_dollars"] == Fraction("0.0003")


def test_a_refused_unread_body_ends_the_connection(tmp_path, stub):
    p, base, server = start(tmp_path, stub)
    c = socket.create_connection(server.server_address, timeout=10)
    smuggled = b"GET /implementer/v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n"
    c.sendall(f"POST {URL} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              f"Content-Length: {px.MAX_BODY + 1}\r\n\r\n".encode() + smuggled)
    data = b""
    while chunk := c.recv(65536):  # the proxy closes after its one answer
        data += chunk
    c.close()
    assert data.startswith(b"HTTP/1.1 413") and b"Connection: close" in data
    assert data.count(b"HTTP/1.1 ") == 1  # the rest of the body was never read as a request
    assert [r["outcome"] for r in p.records] == ["refused"]


# -- review cycle 4 (after the reset) ----------------------------------------------------------------

def test_a_key_with_a_newline_is_refused_without_echoing_it():
    with pytest.raises(px.ConfigError, match="trailing newline") as e:
        px.ProxyConfig(endpoint="https://api.example.com/v1", api_key="sk-secret-value\n",
                       roles={"implementer": px.RoleConfig(model(), 8)}, token_limit=1000)
    assert "sk-secret-value" not in str(e.value)


def test_an_error_quoting_the_key_reaches_neither_the_agent_nor_the_ledger(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    object.__setattr__(p.config, "api_key", "sk-secret-value\n")  # past the check, as a later bug might be
    s, body = post(base + URL, chat(max_tokens=10))
    assert s == 502 and b"Invalid header value" in body
    assert b"sk-secret-value" not in body and b"<key>" in body
    assert "sk-secret-value" not in (tmp_path / "proxy.jsonl").read_text()
    assert stub.bodies == []


@pytest.mark.parametrize("part", [
    {"type": "image_url", "image_url": {"url": "https://example.com/big.png"}},
    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
    {"type": "file", "file": {"file_id": "file-1"}},
    "loose text",
])
def test_a_content_part_other_than_text_is_refused_unsent(tmp_path, stub, part):
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    body = {"model": "x", "messages": [{"role": "user", "content": [{"type": "text", "text": "look"}, part]}], "max_tokens": 10}
    s, reply = post(base + URL, body)
    assert s == 400 and b"forwards text only" in reply
    assert stub.bodies == [] and p.stop_reason is None
    body["messages"][0]["content"] = [{"type": "text", "text": "look"}]
    assert post(base + URL, body)[0] == 200


def test_an_existing_ledger_is_never_reused(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=1000)
    assert post(base + URL, chat(max_tokens=10))[0] == 200
    with pytest.raises(px.ConfigError, match="already exists"):
        px.Proxy(p.config, tmp_path / "proxy.jsonl")
    (tmp_path / "empty.jsonl").write_text("")
    with pytest.raises(px.ConfigError, match="already exists"):
        px.Proxy(p.config, tmp_path / "empty.jsonl")


def test_a_ledger_failure_stops_the_run_even_when_stderr_fails_too(tmp_path, stub, monkeypatch):
    p, base, _ = start(tmp_path, stub, token_limit=10_000)

    class Closed:
        def write(self, *_):
            raise ValueError("I/O operation on closed file")

        def flush(self):
            raise ValueError("I/O operation on closed file")

    def full(fd):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(px.os, "fsync", full)
    monkeypatch.setattr(px.sys, "stderr", Closed())
    s, body = post(base + URL, chat(max_tokens=10))
    assert s == 200 and json.loads(body)["choices"][0]["message"]["content"] == "ok"
    assert p.stop_reason and "No space left" in p.stop_reason
    assert post(base + URL, chat(max_tokens=10))[0] == 429 and len(stub.bodies) == 1


def test_a_done_marker_without_its_blank_line_is_incomplete(tmp_path):
    import http.client
    stub = Stub(completion=1)
    stub.unterminated_done = True
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    s, got = stream_until_closed(base + URL, chat(max_tokens=10, stream=True))
    assert s == 200 and isinstance(got, http.client.IncompleteRead), got
    assert p.records[-1]["error"] == "the endpoint's stream ended before [DONE]"
    stub.server.shutdown()


# -- review cycle 5 (the second after the reset) -----------------------------------------------------

def test_interim_usage_is_not_taken_for_the_final_count(tmp_path):
    stub = Stub(completion=1)
    stub.progress_then_close = True
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    stream_until_closed(base + URL, chat(max_tokens=50, stream=True,
                                         stream_options={"include_usage": True, "continuous_usage_stats": True}))
    assert stub.bodies[-1]["stream_options"] == {"include_usage": True}
    r = p.records[-1]
    # Only a progress count arrived: the request stays charged at its whole reservation.
    assert r["outcome"] == "unreconciled" and r["charged_tokens"] == r["input_estimate"] + 50
    stub.server.shutdown()


def test_final_usage_on_a_finished_choice_counts():
    final = {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
    interim = {"choices": [{"delta": {"content": "x"}, "finish_reason": None}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
    assert px.final_usage_of(final) == (3, 2) and px.final_usage_of(interim) is None
    assert px.final_usage_of({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}) == (3, 2)


def test_an_endpoint_reply_echoing_the_key_reaches_the_agent_without_it(tmp_path):
    stub = Stub()
    stub.echo_key_401 = True
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    s, body = post(base + URL, chat(max_tokens=10))
    assert s == 401 and b"Authorization: Bearer <key>" in body and b"sk-test-secret-key" not in body
    stub.server.shutdown()


@pytest.mark.parametrize("how", ["deleted", "moved", "replaced"])
def test_a_ledger_moved_away_mid_run_stops_it(tmp_path, stub, how):
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    assert post(base + URL, chat(max_tokens=10))[0] == 200
    ledger = tmp_path / "proxy.jsonl"
    if how == "deleted":
        ledger.unlink()
    elif how == "moved":
        ledger.rename(tmp_path / "elsewhere.jsonl")
    else:
        ledger.unlink()
        ledger.write_text("")
    s, body = post(base + URL, chat(max_tokens=10))
    assert s == 429 and b"ledger" in body and len(stub.bodies) == 1  # refused before it was sent
    assert "while the run was writing it" in p.stop_reason


def test_one_model_name_with_two_configurations_is_refused():
    a, b = model(prompt_overhead=0), model(prompt_overhead=128)
    with pytest.raises(px.ConfigError, match="configure model coder-1 two different ways"):
        px.ProxyConfig(endpoint="https://api.example.com/v1", api_key=KEY, token_limit=1000,
                       roles={"planner": px.RoleConfig(a, 8), "implementer": px.RoleConfig(b, 8)})
    px.ProxyConfig(endpoint="https://api.example.com/v1", api_key=KEY, token_limit=1000,
                   roles={"planner": px.RoleConfig(a, 8), "implementer": px.RoleConfig(model(prompt_overhead=0), 16)})


def test_a_mixed_case_event_stream_is_streamed_and_settled(tmp_path):
    stub = Stub(completion=1)
    stub.content_type = "Text/Event-Stream; charset=utf-8"
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    s, body = stream_until_closed(base + URL, chat(max_tokens=10, stream=True))
    assert s == 200 and isinstance(body, bytes) and body.rstrip().endswith(b"data: [DONE]")
    assert p.records[-1]["outcome"] == "settled" and p.records[-1]["completion_tokens"] == 1
    stub.server.shutdown()


def test_a_refused_request_with_a_body_ends_its_connection(tmp_path, stub):
    p, base, server = start(tmp_path, stub)
    c = socket.create_connection(server.server_address, timeout=10)
    c.sendall(b"PUT /x HTTP/1.1\r\nHost: x\r\nContent-Length: 9\r\n\r\npayload\r\n")
    data = b""
    while chunk := c.recv(65536):
        data += chunk
    c.close()
    assert data.startswith(b"HTTP/1.1 404") and b"Connection: close" in data and data.count(b"HTTP/1.1 ") == 1


# -- review cycle 6 (the last after the reset) -------------------------------------------------------

@pytest.mark.parametrize("key", ['sk-example"key', "sk-back\\slash", "sk-a/b", "sk-a+b", "sk-<a>&b", "sk-a b"])
def test_a_key_a_serializer_could_escape_is_refused_without_echoing_it(key):
    with pytest.raises(px.ConfigError) as e:
        px.ProxyConfig(endpoint="https://api.example.com/v1", api_key=key,
                       roles={"implementer": px.RoleConfig(model(), 8)}, token_limit=1000)
    assert key not in str(e.value)
    px.ProxyConfig(endpoint="https://api.example.com/v1", api_key="sk-test_key.with~every-char",
                   roles={"implementer": px.RoleConfig(model(), 8)}, token_limit=1000)


def test_a_role_added_to_the_callers_dict_after_startup_is_never_served(tmp_path, stub):
    roles = {"implementer": px.RoleConfig(model(input_price="3", output_price="15"), 256)}
    p, base, _ = start(tmp_path, stub, roles=roles, token_limit=None, dollar_limit="0.01")
    roles["free"] = px.RoleConfig(model(model="unpriced-1"), 256)
    with pytest.raises(TypeError):
        p.config.roles["free"] = roles["free"]
    s, _ = post(base + "/free/v1/chat/completions", chat(max_tokens=10))
    assert s == 404 and stub.bodies == []
    assert post(base + URL, chat(max_tokens=10))[0] == 200


def test_a_tokenizer_that_fails_to_load_leaves_no_ledger_to_block_the_retry(tmp_path, monkeypatch):
    cfg = px.ProxyConfig(endpoint="https://api.example.com/v1", api_key=KEY, token_limit=1000,
                         roles={"implementer": px.RoleConfig(model(tokenizer=str(tmp_path / "tok")), 8)})
    ledger = tmp_path / "proxy.jsonl"

    def missing(path):
        raise OSError(f"no tokenizer at {path}")
    monkeypatch.setattr(px, "tokenizer_counter", missing)
    with pytest.raises(OSError):
        px.Proxy(cfg, ledger)
    assert not ledger.exists()
    monkeypatch.setattr(px, "tokenizer_counter", lambda path: lambda body: 5)
    px.Proxy(cfg, ledger)
    assert ledger.exists()
    with pytest.raises(px.ConfigError, match="already exists"):
        px.Proxy(cfg, ledger)


def test_a_short_key_is_refused_so_redaction_cant_break_a_stream():
    for key in ("data", "DONE", "sk-short-15char"):
        with pytest.raises(px.ConfigError, match="shorter than 16") as e:
            px.ProxyConfig(endpoint="https://api.example.com/v1", api_key=key,
                           roles={"implementer": px.RoleConfig(model(), 8)}, token_limit=1000)
        assert key not in str(e.value)


def test_an_error_header_quoting_the_key_reaches_the_agent_without_it(tmp_path):
    stub = Stub()
    stub.echo_key_401 = True
    stub.error_type = "application/json; diagnostic=sk-test-secret-key"
    p, base, _ = start(tmp_path, stub, token_limit=10_000)
    req = urllib.request.Request(base + URL, data=json.dumps(chat(max_tokens=10)).encode(),
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=30)
    assert e.value.code == 401
    assert "sk-test-secret-key" not in e.value.headers.get("Content-Type") and "<key>" in e.value.headers.get("Content-Type")
    assert b"sk-test-secret-key" not in e.value.read()
    stub.server.shutdown()


def test_closing_leaves_a_file_that_took_the_sockets_path(tmp_path, stub):
    p = px.Proxy(px.ProxyConfig(endpoint=stub.url, api_key=KEY, roles={"implementer": px.RoleConfig(model(), 8)},
                                token_limit=10_000), tmp_path / "proxy.jsonl")
    short = tempfile.mkdtemp(prefix="px", dir="/tmp")
    sock = Path(short) / "proxy.sock"
    server = px.serve(p, unix_socket=sock)
    server.shutdown()
    sock.unlink()
    sock.write_text("someone else's")
    server.server_close()
    assert sock.read_text() == "someone else's"
    shutil.rmtree(short)
