"""The budget proxy against a stub endpoint (spec `model-onboarding`, the proxy requirements; `tasks.md` 6.2)."""
import json
import shutil
import socket
import tempfile
import threading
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

    def __init__(self, *, template=0, completion=10**9, reject_field=None):
        self.template, self.completion, self.reject_field = template, completion, reject_field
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
                if stub.reject_field and stub.reject_field in body:
                    return self._json(400, {"error": {"message": f"unsupported parameter {stub.reject_field}"}})
                cap = body.get("max_tokens", body.get("max_completion_tokens"))
                usage = {"prompt_tokens": len(raw) + stub.template, "completion_tokens": min(cap, stub.completion)}
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
                    if (body.get("stream_options") or {}).get("include_usage"):
                        self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.close_connection = True
                    return
                self._json(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": usage})

            def _json(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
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
    p = px.Proxy(px.ProxyConfig(endpoint=stub.url, api_key="sk-test-secret", roles=roles, **cfg), tmp_path / "proxy.jsonl")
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
    # The first is at the endpoint with 100 + 800 reserved; 100 are left for the second.
    assert stub.bodies[0]["max_tokens"] == 800
    s, body = post(f"{base}/implementer/v1/chat/completions", sized(100, max_tokens=800))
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
    assert stub.headers[-1]["Authorization"] == "Bearer sk-test-secret"
    assert "sk-test-secret" not in (tmp_path / "proxy.jsonl").read_text()
    assert "sk-test-secret" not in repr(p.config)


def test_a_stream_is_asked_for_usage_and_settled_from_it(tmp_path, stub):
    p, base, _ = start(tmp_path, stub, token_limit=100_000)
    s, body = post(f"{base}/implementer/v1/chat/completions", chat(max_tokens=20, stream=True))
    assert s == 200 and b"data: [DONE]" in body and b'"usage"' in body
    assert stub.bodies[-1]["stream_options"] == {"include_usage": True}
    assert p.records[-1]["outcome"] == "settled" and p.records[-1]["completion_tokens"] == 20


def test_an_exact_tokenizer_count_replaces_the_estimate(tmp_path, stub):
    m = model(prompt_overhead=None, tokenizer="unused-path")
    p = px.Proxy(px.ProxyConfig(endpoint=stub.url, api_key="k", roles={"implementer": px.RoleConfig(m, 16)},
                                token_limit=100_000),
                 tmp_path / "proxy.jsonl", counters={"coder-1": lambda body: 10**6})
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
    p = px.Proxy(px.ProxyConfig(endpoint=stub.url, api_key="k", roles={"implementer": px.RoleConfig(model(), 8)},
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
    with pytest.raises(FileExistsError):
        px.serve(p, unix_socket=sock)
    shutil.rmtree(short)


@pytest.mark.parametrize("kw, msg", [
    ({"token_limit": None}, "neither a token nor a dollar limit"),
    ({"token_limit": None, "dollar_limit": "5"}, "no input_price or output_price"),
    ({"min_output": 0}, "minimum output"),
    ({"endpoint": "ftp://x"}, "not an http"),
])
def test_a_config_that_cant_bound_spending_is_refused(kw, msg):
    base = dict(endpoint="https://api.example.com/v1", api_key="k", roles={"implementer": px.RoleConfig(model(), 8)},
                token_limit=1000)
    with pytest.raises(px.ConfigError, match=msg):
        px.ProxyConfig(**{**base, **kw})


def test_a_model_needs_a_tokenizer_or_an_allowance_and_a_known_cap_field():
    with pytest.raises(px.ConfigError, match="neither a tokenizer nor a prompt overhead"):
        px.ModelConfig(model="m", cap_field="max_tokens")
    with pytest.raises(px.ConfigError, match="output cap field"):
        px.ModelConfig(model="m", cap_field="max_output_tokens", prompt_overhead=0)
