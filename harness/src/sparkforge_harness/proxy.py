"""The budget proxy: the only route from an agent to a coding model (spec `model-onboarding`, "The
budget proxy holds the key and enforces the spending limit" and the four proxy requirements after it;
`tasks.md` 6.2). Standard library only.

An agent's base URL is `<proxy>/<role>/v1`. The proxy forwards `POST <proxy>/<role>/v1/chat/completions`
to the endpoint as the model configured for that role, with the key only the proxy holds, and refuses
unsent every other route and any request asking for more than one choice (`n` or `best_of` above 1).

Before forwarding, it reserves the request's input and output together against what is left of the
token limit, and of the dollar limit at the configured prices:

* **Input** is counted with the model's tokenizer and chat template when one is configured, else
  estimated as the forwarded body's UTF-8 byte length plus the model's prompt overhead allowance (a
  byte-level BPE token covers at least one byte, and the allowance covers what a server-side chat
  template adds). A response billing more prompt tokens than that stops the run, naming the model.
* **Output** is the request's `max_tokens` or `max_completion_tokens`, or the role's default; a
  request giving both with different values is refused. If the input and `min_output` tokens don't
  fit in what is left, the request is refused unsent; otherwise the cap is lowered to fit, and sent
  only in the field the model takes.

The reservation is settled against the usage the response reports (a stream is asked to report it).
A request that was sent but reported no usage (the connection closed, it timed out, the reply was
malformed or an error) may still have been billed, so its whole reservation stays charged and it is
listed as unreconciled; a retry is a new request with its own reservation.

The run stops (every further request is refused, and `stop_reason` says why; the orchestrator stops
the agents on it) when:

* what has been spent (settled and unreconciled requests, not reservations still open) leaves too
  little for the smallest request any role could send: its input counted the way its model counts,
  and `min_output` tokens of output;
* a response bills more prompt tokens than the input estimate, or more completion tokens than the
  cap sent, since the estimate or the cap no longer bounds what a request costs;
* the ledger can't be written. The reply that was being recorded is still relayed, since the work
  is done; its charge stays in memory.

The stop is checked under the same lock as each reservation, so no request is sent after it. The
proxy appends one JSON line per request to its ledger file as each finishes. It never follows a
redirect, so the key goes only to the configured endpoint.
"""
from __future__ import annotations

import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

CAP_FIELDS = ("max_tokens", "max_completion_tokens")
MAX_BODY = 32 << 20  # bytes; a request body larger than this is refused unread
ROUTE = re.compile(r"^/([A-Za-z0-9_-]+)/v1/chat/completions$")


class ConfigError(ValueError):
    """A proxy configuration that can't bound spending."""


@dataclass(frozen=True)
class ModelConfig:
    """One model at the endpoint. Prices are dollars per million tokens."""
    model: str
    cap_field: str
    prompt_overhead: int | None = None
    tokenizer: str | None = None
    input_price: Fraction | None = None
    output_price: Fraction | None = None

    def __post_init__(self):
        if self.cap_field not in CAP_FIELDS:
            raise ConfigError(f"model {self.model}: output cap field must be one of {CAP_FIELDS}, not {self.cap_field!r}")
        if self.tokenizer is None and self.prompt_overhead is None:
            raise ConfigError(f"model {self.model} has neither a tokenizer nor a prompt overhead allowance")
        if self.prompt_overhead is not None and self.prompt_overhead < 0:
            raise ConfigError(f"model {self.model}: prompt overhead allowance {self.prompt_overhead} is negative")
        for name in ("input_price", "output_price"):
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, Fraction(str(v)))
                if getattr(self, name) < 0:
                    raise ConfigError(f"model {self.model}: {name} {v} is negative")


@dataclass(frozen=True)
class RoleConfig:
    model: ModelConfig
    default_max_tokens: int

    def __post_init__(self):
        if self.default_max_tokens < 1:
            raise ConfigError(f"default output cap {self.default_max_tokens} must be at least 1")


@dataclass(frozen=True)
class ProxyConfig:
    endpoint: str  # the OpenAI-compatible base URL, e.g. https://api.example.com/v1
    api_key: str = field(repr=False)
    roles: dict[str, RoleConfig]
    token_limit: int | None = None
    dollar_limit: Fraction | None = None
    min_output: int = 1
    timeout_s: float = 600

    def __post_init__(self):
        if not re.match(r"^https?://", self.endpoint):
            raise ConfigError(f"endpoint {self.endpoint!r} is not an http(s) URL")
        if self.token_limit is None and self.dollar_limit is None:
            raise ConfigError("neither a token nor a dollar limit is set, so nothing would bound the agents' spending")
        if self.token_limit is not None and self.token_limit < 1:
            raise ConfigError(f"token limit {self.token_limit} must be at least 1")
        if self.dollar_limit is not None:
            object.__setattr__(self, "dollar_limit", Fraction(str(self.dollar_limit)))
            for role in self.roles.values():
                m = role.model
                missing = [n for n in ("input_price", "output_price") if getattr(m, n) is None]
                if missing:
                    raise ConfigError(f"a dollar limit is set and model {m.model} has no {' or '.join(missing)}")
        if self.min_output < 1:
            raise ConfigError(f"minimum output {self.min_output} must be at least 1")
        for name in self.roles:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ConfigError(f"role name {name!r} must be letters, digits, '_' or '-'")


def cost(m: ModelConfig, prompt: int, completion: int) -> Fraction:
    return (prompt * (m.input_price or 0) + completion * (m.output_price or 0)) / 1_000_000


class Budget:
    """What has been charged so far, thread-safe: `tokens` and `dollars` count open reservations
    with what has been spent (they bound admission); `spent_tokens` and `spent_dollars` count only
    settled and unreconciled requests (they decide whether the run is over). `stopped` is the
    reason the run stopped, set under the same lock reservations take."""

    def __init__(self, token_limit: int | None, dollar_limit: Fraction | None):
        self.token_limit, self.dollar_limit = token_limit, dollar_limit
        self.tokens = 0
        self.dollars = Fraction(0)
        self.spent_tokens = 0
        self.spent_dollars = Fraction(0)
        self.stopped: str | None = None
        self.lock = threading.Lock()

    def stop(self, reason: str) -> None:
        with self.lock:
            if self.stopped is None:
                self.stopped = reason

    def reserve(self, m: ModelConfig, input_tokens: int, cap: int, min_output: int) -> int | None:
        """Charges `input_tokens` plus the largest output up to `cap` that fits, and returns that
        output; None, charging nothing, when the run has stopped or not even `min_output` fits."""
        with self.lock:
            if self.stopped is not None:
                return None
            out = cap
            if self.token_limit is not None:
                out = min(out, self.token_limit - self.tokens - input_tokens)
            if self.dollar_limit is not None:
                room = self.dollar_limit - self.dollars - cost(m, input_tokens, 0)
                if m.output_price:
                    out = min(out, int(room * 1_000_000 / m.output_price))  # floor: room >= 0 here or out < 0
                elif room < 0:
                    out = -1
            if out < min_output:
                return None
            self.tokens += input_tokens + out
            self.dollars += cost(m, input_tokens, out)
            return out

    def settle(self, m: ModelConfig, reserved: tuple[int, int], used: tuple[int, int] | None) -> None:
        """Replaces a reservation (input, output) with the usage the response reported, or, with no
        usage, keeps the whole reservation as spent."""
        with self.lock:
            charged = reserved if used is None else used
            self.tokens += sum(charged) - sum(reserved)
            self.dollars += cost(m, *charged) - cost(m, *reserved)
            self.spent_tokens += sum(charged)
            self.spent_dollars += cost(m, *charged)

    def reached(self, smallest: list[tuple[ModelConfig, int]], min_output: int) -> str | None:
        """Why no further request can be served, if none can: what has been spent leaves too little
        for the smallest request of any model in `smallest` (model, smallest input), with
        `min_output` tokens of output. Open reservations don't count: one may settle for less."""
        with self.lock:
            if self.token_limit is not None:
                need = min(i for _, i in smallest) + min_output
                if self.token_limit - self.spent_tokens < need:
                    return (f"the token limit ({self.token_limit}) is reached: {self.spent_tokens} spent, and the "
                            f"smallest request needs {need}")
            if self.dollar_limit is not None:
                need_d = min(cost(m, i, min_output) for m, i in smallest)
                if self.dollar_limit - self.spent_dollars < need_d:
                    return (f"the dollar limit (${float(self.dollar_limit):.4f}) is reached: "
                            f"${float(self.spent_dollars):.6f} spent")
            return None


def tokenizer_counter(path: str) -> Callable[[dict], int]:
    """Counts a chat-completions body's input with a local tokenizer's chat template (no code from
    the tokenizer directory is run)."""
    from transformers import AutoTokenizer  # the oracle's dependency; imported only when configured

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False, local_files_only=True)

    def count(body: dict) -> int:
        ids = tok.apply_chat_template(body.get("messages") or [], tools=body.get("tools"), add_generation_prompt=True,
                                      tokenize=True, return_dict=False)
        if hasattr(ids, "keys"):  # a BatchEncoding, should a version ignore return_dict
            ids = ids["input_ids"]
        return len(ids)

    return count


class Refused(Exception):
    def __init__(self, status: int, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


def output_cap(body: dict, default: int) -> int:
    caps = {f: body[f] for f in CAP_FIELDS if body.get(f) is not None}
    for f, v in caps.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise Refused(400, f"{f} must be a positive integer, not {v!r}")
    if len(set(caps.values())) > 1:
        raise Refused(400, f"max_tokens {caps['max_tokens']} and max_completion_tokens {caps['max_completion_tokens']} differ")
    return next(iter(caps.values()), default)


def check_choices(body: dict) -> None:
    for f in ("n", "best_of"):
        v = body.get(f)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v != 1:
            raise Refused(400, f"{f} {v!r}: the proxy forwards one choice per request")


def usage_of(obj) -> tuple[int, int] | None:
    u = obj.get("usage") if isinstance(obj, dict) else None
    if not isinstance(u, dict):
        return None
    p, c = u.get("prompt_tokens"), u.get("completion_tokens")
    if not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in (p, c)):
        return None
    return p, c


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follows a redirect: the request carries the key, which goes only to the endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # urllib then raises the 3xx as an HTTPError


_OPENER = urllib.request.build_opener(_NoRedirect)


class Proxy:
    """The proxy's state: config, budget, ledger and stop reason. `handle` does one request; the
    HTTP server in `serve` calls it."""

    def __init__(self, config: ProxyConfig, ledger: Path, counters: dict[str, Callable[[dict], int]] | None = None):
        self.config = config
        self.budget = Budget(config.token_limit, config.dollar_limit)
        self.ledger = Path(ledger)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self._ledger_lock = threading.Lock()
        self._ids = iter(range(1, 1 << 62))
        self.records: list[dict] = []
        counters = dict(counters or {})
        for role in config.roles.values():
            m = role.model
            if m.tokenizer is not None and m.model not in counters:
                counters[m.model] = tokenizer_counter(m.tokenizer)
        self.counters = counters
        # The smallest request each model could be sent: no messages, the minimum output cap.
        self.smallest: list[tuple[ModelConfig, int]] = []
        for role in config.roles.values():
            mc = role.model
            try:
                n = self._estimate(mc, {"model": mc.model, mc.cap_field: config.min_output})
            except Exception:  # noqa: BLE001 - a template that needs a message; one token is the floor
                n = 1
            self.smallest.append((mc, max(1, n)))

    @property
    def stop_reason(self) -> str | None:
        return self.budget.stopped

    def stop(self, reason: str) -> None:
        self.budget.stop(reason)

    def record(self, rec: dict) -> None:
        """Keeps `rec` and appends it to the ledger. A ledger that can't be written stops the run
        (the record stays in memory, in `usage()`), and the caller carries on."""
        rec = {"time": time.time(), **rec}
        line = json.dumps(rec, sort_keys=True, default=str) + "\n"
        with self._ledger_lock:
            self.records.append(rec)
            try:
                with open(self.ledger, "a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())
            except OSError as e:
                reason = f"the ledger {self.ledger} can't be written ({e}), so further usage would go unrecorded"
                print(f"budget proxy: {reason}", file=sys.stderr)
                self.stop(reason)

    def _estimate(self, mc: ModelConfig, out: dict) -> int:
        if mc.model in self.counters:
            return self.counters[mc.model](out)
        return len(json.dumps(out).encode()) + mc.prompt_overhead

    def usage(self) -> dict:
        """Per role and model: requests by outcome, reported tokens, and what was charged (the
        reservation for an unreconciled request), plus the totals spent, what open requests still
        hold reserved, and any overshoot."""
        per: dict[str, dict] = {}
        with self._ledger_lock:
            records = list(self.records)
        for r in records:
            if r.get("role") is None:
                continue
            k = f"{r['role']}/{r['model']}"
            e = per.setdefault(k, {"role": r["role"], "model": r["model"], "settled": 0, "unreconciled": 0, "refused": 0,
                                   "prompt_tokens": 0, "completion_tokens": 0, "charged_tokens": 0,
                                   "charged_dollars": Fraction(0)})
            e[r["outcome"]] += 1
            e["prompt_tokens"] += r.get("prompt_tokens") or 0
            e["completion_tokens"] += r.get("completion_tokens") or 0
            e["charged_tokens"] += r.get("charged_tokens") or 0
            e["charged_dollars"] += Fraction(r.get("charged_dollars") or "0")
        b = self.budget
        with b.lock:
            tokens, dollars, stop_reason = b.spent_tokens, b.spent_dollars, b.stopped
            open_t, open_d = b.tokens - b.spent_tokens, b.dollars - b.spent_dollars
        over_t = max(0, tokens - b.token_limit) if b.token_limit is not None else 0
        over_d = max(Fraction(0), dollars - b.dollar_limit) if b.dollar_limit is not None else Fraction(0)
        return {"by_role_model": per, "charged_tokens": tokens, "charged_dollars": dollars,
                "reserved_tokens": open_t, "reserved_dollars": open_d,
                "overshoot_tokens": over_t, "overshoot_dollars": over_d, "stop_reason": stop_reason}

    # -- one request ---------------------------------------------------------------------------------

    def handle(self, method: str, path: str, body: bytes | None, send: Callable, stream_write: Callable,
               opener=None) -> None:
        """`send(status, content_type, data)` answers in one piece; `stream_write(status)` starts a
        streamed answer and returns a function taking each chunk (b"" ends it)."""
        rid = next(self._ids)
        m = ROUTE.match(path)
        role_name = m.group(1) if m else None
        role = self.config.roles.get(role_name) if role_name else None
        base = {"id": rid, "role": role_name if role else None, "model": role.model.model if role else None}
        try:
            if method != "POST" or role is None:
                raise Refused(404, f"{method} {path} is not a configured role's chat completions route")
            if self.stop_reason:
                raise Refused(429, f"the run is stopped: {self.stop_reason}")
            if body is None:
                raise Refused(413, f"the request body is missing or larger than {MAX_BODY} bytes")
            try:
                req = json.loads(body)
            except ValueError as e:
                raise Refused(400, f"the request body isn't JSON: {e}") from e
            if not isinstance(req, dict):
                raise Refused(400, "the request body isn't a JSON object")
            check_choices(req)
            cap = output_cap(req, role.default_max_tokens)
            self._forward(role, req, cap, base, send, stream_write, opener or _OPENER.open)
        except Refused as e:
            self.record({**base, "outcome": "refused", "reason": e.reason})
            send(e.status, "application/json", json.dumps({"error": {"message": e.reason, "type": "budget_proxy"}}).encode())

    def _forward(self, role: RoleConfig, req: dict, cap: int, base: dict, send, stream_write, opener) -> None:
        mc = role.model
        out = {k: v for k, v in req.items() if k not in CAP_FIELDS}
        out["model"] = mc.model
        streaming = bool(out.get("stream"))
        if streaming:
            opts = out.get("stream_options") if isinstance(out.get("stream_options"), dict) else {}
            out["stream_options"] = {**opts, "include_usage": True}
        out[mc.cap_field] = cap  # the estimate is taken with the largest cap; the one sent is no longer
        try:
            estimate = self._estimate(mc, out)
        except Exception as e:  # noqa: BLE001 - a template that can't render this request
            raise Refused(400, f"model {mc.model}'s chat template can't count this request: {e}") from e
        granted = self.budget.reserve(mc, estimate, cap, self.config.min_output)
        if granted is None:
            if self.stop_reason:  # stopped while this request was being counted
                raise Refused(429, f"the run is stopped: {self.stop_reason}")
            raise Refused(429, f"input estimate {estimate} and the minimum output {self.config.min_output} "
                               f"don't fit in what is left of the budget")
        out[mc.cap_field] = granted
        reserved = (estimate, granted)
        rec = {**base, "input_estimate": estimate, "reserved_output": granted, "requested_output": cap}
        data = json.dumps(out).encode()
        http = urllib.request.Request(self.config.endpoint.rstrip("/") + "/chat/completions", data=data, method="POST",
                                      headers={"Content-Type": "application/json",
                                               "Authorization": f"Bearer {self.config.api_key}",
                                               "Accept": "text/event-stream" if streaming else "application/json"})
        # The reply goes to the agent only after its usage is settled and recorded, so an agent's
        # next request always sees this one's charge. A stream is relayed as it arrives and settled
        # before its connection closes.
        used = None
        reply = None
        streamed = False
        seen: list[tuple[int, int]] = []  # usage events a stream has carried so far
        try:
            try:
                resp = opener(http, timeout=self.config.timeout_s)
            except urllib.error.HTTPError as e:
                payload = e.read()
                if 300 <= e.code < 400:
                    # Not followed and not relayed: the agent gets no other address to try.
                    rec["error"] = f"the endpoint redirected ({e.code}); the proxy doesn't follow redirects"
                    reply = (502, "application/json", json.dumps({"error": {"message": rec["error"],
                                                                             "type": "budget_proxy"}}).encode())
                else:
                    # An error reply: relayed, and settled only if it reports usage.
                    used = self._usage_from_json(payload)
                    reply = (e.code, e.headers.get("Content-Type", "application/json"), payload)
            else:
                with resp:
                    if streaming:
                        write = stream_write(resp.status)
                        streamed = True
                        self._relay_stream(resp, write, seen)
                    else:
                        payload = resp.read()
                        used = self._usage_from_json(payload)
                        reply = (resp.status, resp.headers.get("Content-Type", "application/json"), payload)
        except (OSError, http_client_errors()) as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            if not streamed:
                reply = (502, "application/json", json.dumps({"error": {"message": "the endpoint failed: " + rec["error"],
                                                                         "type": "budget_proxy"}}).encode())
        finally:
            if streamed and seen:
                used = seen[-1]  # the last usage the stream carried, even if it failed afterwards
            self._settle(mc, reserved, used, rec)
        if reply is not None:
            try:
                send(*reply)
            except OSError:
                pass  # the agent is gone; its request is settled all the same

    @staticmethod
    def _usage_from_json(payload: bytes) -> tuple[int, int] | None:
        try:
            return usage_of(json.loads(payload))
        except ValueError:
            return None

    @staticmethod
    def _relay_stream(resp, write, seen: list) -> None:
        """Passes each server-sent-events line through as it arrives, appending to `seen` the usage
        of each `data:` event that carries one (so it survives a failure later in the stream)."""
        for line in resp:
            write(line)
            s = line.strip()
            if s.startswith(b"data:") and s != b"data: [DONE]":
                try:
                    u = usage_of(json.loads(s[5:]))
                except ValueError:
                    u = None
                if u is not None:
                    seen.append(u)

    def _settle(self, mc: ModelConfig, reserved: tuple[int, int], used: tuple[int, int] | None, rec: dict) -> None:
        self.budget.settle(mc, reserved, used)
        if used is None:
            charged = reserved
            rec.update(outcome="unreconciled")
        else:
            charged = used
            rec.update(outcome="settled", prompt_tokens=used[0], completion_tokens=used[1])
            if used[0] > reserved[0]:
                self.stop(f"model {mc.model} billed {used[0]} prompt tokens against an input estimate of {reserved[0]}: "
                          f"its tokenizer or prompt overhead allowance is wrong")
            if used[1] > reserved[1]:
                self.stop(f"model {mc.model} billed {used[1]} completion tokens against the cap of {reserved[1]} sent "
                          f"in {mc.cap_field}: the endpoint doesn't honour that field")
        rec.update(charged_tokens=sum(charged), charged_dollars=str(cost(mc, *charged)))
        self.record(rec)
        reached = self.budget.reached(self.smallest, self.config.min_output)
        if reached:
            self.stop(reached)


def http_client_errors():
    import http.client

    return http.client.HTTPException


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    proxy: Proxy  # set on the subclass `serve` makes

    def log_message(self, format, *args):  # noqa: A002 - the base class's name
        pass  # the ledger is the record

    def _body(self) -> bytes | None:
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return None
        if n < 0 or n > MAX_BODY:
            return None
        return self.rfile.read(n)

    def _send(self, status: int, ctype: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, status: int):
        self.send_response(status)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def write(chunk: bytes) -> None:
            if chunk:
                self.wfile.write(chunk)
                self.wfile.flush()

        return write

    def _do(self, method: str) -> None:
        body = self._body() if method == "POST" else b""
        self.proxy.handle(method, self.path, body, self._send, self._stream)

    def do_POST(self):  # noqa: N802
        self._do("POST")

    def do_GET(self):  # noqa: N802
        self._do("GET")

    def do_PUT(self):  # noqa: N802
        self._do("PUT")

    def do_DELETE(self):  # noqa: N802
        self._do("DELETE")


class _UnixServer(ThreadingHTTPServer):
    address_family = socket.AF_UNIX

    def server_bind(self):
        self.socket.bind(self.server_address)
        self.server_name, self.server_port = "proxy", 0

    def get_request(self):
        conn, _ = self.socket.accept()
        return conn, ("unix", 0)


def serve(proxy: Proxy, *, host: str = "127.0.0.1", port: int = 0, unix_socket: Path | None = None) -> ThreadingHTTPServer:
    """Starts the proxy on a TCP port (default: a free one on loopback) or a Unix socket, in a daemon
    thread, and returns the server (`server_address`, `shutdown()`)."""
    handler = type("Handler", (_Handler,), {"proxy": proxy})
    if unix_socket is not None:
        path = Path(unix_socket)
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path} already exists")
        server: ThreadingHTTPServer = _UnixServer(str(path), handler)
    else:
        server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="budget-proxy", daemon=True).start()
    return server
