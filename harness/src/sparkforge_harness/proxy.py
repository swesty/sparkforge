"""The budget proxy: the only route from an agent to a coding model (spec `model-onboarding`, "The
budget proxy holds the key and enforces the spending limit" and the four proxy requirements after it;
`tasks.md` 6.2). Standard library only.

An agent's base URL is `<proxy>/<role>/v1`. The proxy forwards `POST <proxy>/<role>/v1/chat/completions`
to the endpoint as the model configured for that role, with the key only the proxy holds, and refuses
unsent every other route, any request asking for more than one choice (`n` or `best_of` above 1),
and any message content part other than text (an image, audio or file part is billed by what it
refers to, which the input estimate can't bound).

Before forwarding, it reserves the request's input and output together against what is left of the
token limit, and of the dollar limit at the configured prices:

* **Input** is counted with the model's tokenizer and chat template when one is configured, else
  estimated as the forwarded body's UTF-8 byte length plus the model's prompt overhead allowance (a
  byte-level BPE token covers at least one byte, and the allowance covers what a server-side chat
  template adds). A response billing more prompt tokens than that stops the run, naming the model.
* **Output** is the request's `max_tokens` or `max_completion_tokens`, or the role's default; a
  request giving both with different values is refused. If the input and `min_output` tokens don't
  fit in what is left, the request is refused unsent; otherwise the cap is lowered to fit, and sent
  only in the field the model takes. A byte-counted body shrinks with its cap's digits, so a request
  that doesn't fit at its own cap is tried again at the largest cap with fewer digits.

The reservation is settled against the final usage the response reports (a stream is asked to
report it once, at its end; interim progress counts, as `continuous_usage_stats` would send, are
not taken for it).
A request that was sent but reported no usage (the connection closed, it timed out, the reply was
malformed or an error) may still have been billed, so its whole reservation stays charged and it is
listed as unreconciled; a retry is a new request with its own reservation.

The run stops (every further request is refused, and `stop_reason` says why; the orchestrator stops
the agents on it) when:

* what has been spent (settled and unreconciled requests, not reservations still open) leaves no
  role's smallest request room within both limits at once (checked from the start, so a limit too
  small for any request stops the run before the first one). A role's smallest request is one empty
  user message with a cap of `min_output`, its input counted the way its model counts;
* a response bills more prompt tokens than the input estimate, or more completion tokens than the
  cap sent, since the estimate or the cap no longer bounds what a request costs;
* the ledger can't be written. The reply that was being recorded is still relayed, since the work
  is done; its charge stays in memory.

Admission, the dispatch gate, settling and the stop all happen under the budget's one lock. A
request admitted before the stop but not yet past the gate is released and never sent; one already
past the gate is in flight and completes. A request is settled and recorded before the reply that
ends it is relayed (for a stream, before its `[DONE]` event), so an agent's next request sees its
charge. Streams are read as whole server-sent events, so usage split over several `data:` lines is
counted. A stream is relayed with chunked transfer encoding and ended with its last chunk only
after the endpoint's `[DONE]`: a stream the endpoint broke off reaches the agent as an incomplete
response, never as a finished one. A refused request whose body was left unread is answered with
`Connection: close`, so the rest of that body is never read as another request. The proxy appends one JSON line per request to its ledger file, which must not exist when the proxy
starts: each run has its own, so no earlier run's spending is silently forgotten. The proxy holds
the ledger open for the run and stops the run if its path stops naming that file (moved, deleted
or replaced), since later records would no longer be where the run's are. It uses no proxy from the
environment and never follows a redirect, so the key goes only to the configured endpoint, which
must be HTTPS unless it is on loopback or the key is empty. The key must be printable ASCII
without whitespace, and nothing the proxy relays or records (its own errors, the endpoint's replies) ever contains it.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping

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


MIN_KEY_LEN = 16  # long enough that redacting the key can't touch a protocol's own words


@dataclass(frozen=True)
class ProxyConfig:
    endpoint: str  # the OpenAI-compatible base URL, e.g. https://api.example.com/v1
    api_key: str = field(repr=False)
    roles: Mapping[str, RoleConfig]  # a read-only copy is kept: the roles checked here are the roles served
    token_limit: int | None = None
    dollar_limit: Fraction | None = None
    min_output: int = 1
    timeout_s: float = 600

    def __post_init__(self):
        object.__setattr__(self, "roles", MappingProxyType(dict(self.roles)))
        if not re.match(r"^https?://", self.endpoint):
            raise ConfigError(f"endpoint {self.endpoint!r} is not an http(s) URL")
        if not re.fullmatch(r"[A-Za-z0-9._~-]*", self.api_key):
            # Never echoed: a header-encoding error would otherwise quote the key back. No serializer
            # escapes these characters, so redacting the key's bytes from a reply removes every copy.
            raise ConfigError("the API key holds a character other than letters, digits, '.', '_', '~' or '-' "
                              "(a trailing newline from a key file?)")
        if 0 < len(self.api_key) < MIN_KEY_LEN:
            # Redaction replaces the key wherever it appears; a short one could match a stream's own
            # framing ("data") and break every reply.
            raise ConfigError(f"the API key is shorter than {MIN_KEY_LEN} characters; give the endpoint's real key "
                              f"(or none, for an endpoint that takes none)")
        if self.endpoint.startswith("http://") and self.api_key and not _loopback(self.endpoint):
            raise ConfigError(f"endpoint {self.endpoint!r} would get the key in cleartext; use https "
                              f"(plain http is allowed only on loopback)")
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
        by_name: dict[str, ModelConfig] = {}
        for role in self.roles.values():
            m = role.model
            if by_name.setdefault(m.model, m) != m:
                # Counting, caps and prices are looked up by model name, so one name means one model.
                raise ConfigError(f"roles configure model {m.model} two different ways (tokenizer, prompt overhead, "
                                  f"cap field or prices); give it one configuration")


def _loopback(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def cost(m: ModelConfig, prompt: int, completion: int) -> Fraction:
    """Exact: a Fraction even when both prices are zero or unset."""
    return Fraction(prompt * (m.input_price or 0) + completion * (m.output_price or 0), 1_000_000)


RESERVED, SENT, DONE = "reserved", "sent", "done"


@dataclass
class Reservation:
    """One request's hold on the budget: RESERVED when admitted, SENT once past the dispatch gate,
    DONE when settled or released. Changed only by `Budget`, under its lock."""
    model: ModelConfig
    input: int
    output: int
    state: str = RESERVED


class Budget:
    """The run's spending, thread-safe. Every transition happens under the one lock: admitting a
    request (`admit`), letting it through the dispatch gate (`permit`), settling it (`settle`) and
    stopping the run. What has been spent (settled and unreconciled requests) is kept apart from
    what open reservations hold: admission counts both, but only spending decides that the run is
    over, since a reservation may settle for less.

    `floors` is (model, smallest input) for each role: the input of the smallest request that role
    could send. The run is over when no role's smallest request, with `min_output` tokens of
    output, fits both limits at once."""

    def __init__(self, token_limit: int | None, dollar_limit: Fraction | None,
                 floors: list[tuple[ModelConfig, int]] = (), min_output: int = 1):
        self.token_limit, self.dollar_limit = token_limit, dollar_limit
        self.floors, self.min_output = list(floors), min_output
        self.spent_tokens = 0
        self.spent_dollars = Fraction(0)
        self.held_tokens = 0
        self.held_dollars = Fraction(0)
        self.stopped: str | None = None
        self.lock = threading.Lock()

    @property
    def tokens(self) -> int:
        """Spent plus held."""
        return self.spent_tokens + self.held_tokens

    @property
    def dollars(self) -> Fraction:
        return self.spent_dollars + self.held_dollars

    def _fit(self, m: ModelConfig, input_tokens: int, cap: int, used_tokens: int, used_dollars: Fraction) -> int:
        """The largest output up to `cap` that fits both limits after `used` and `input_tokens`
        (negative when not even the input fits). The only limit arithmetic."""
        out = cap
        if self.token_limit is not None:
            out = min(out, self.token_limit - used_tokens - input_tokens)
        if self.dollar_limit is not None:
            room = self.dollar_limit - used_dollars - cost(m, input_tokens, 0)
            if m.output_price:
                out = min(out, int(room * 1_000_000 / m.output_price))  # floor: room >= 0 here or out < 0
            elif room < 0:
                out = -1
        return out

    def _stop(self, reason: str) -> None:
        if self.stopped is None:
            self.stopped = reason

    def stop(self, reason: str) -> None:
        with self.lock:
            self._stop(reason)

    def admit(self, m: ModelConfig, input_tokens: int, cap: int, min_output: int) -> Reservation | None:
        """Holds `input_tokens` and the largest output up to `cap` that fits; None, holding nothing,
        when the run has stopped or not even `min_output` fits."""
        with self.lock:
            if self.stopped is not None:
                return None
            out = self._fit(m, input_tokens, cap, self.tokens, self.dollars)
            if out < min_output:
                return None
            self.held_tokens += input_tokens + out
            self.held_dollars += cost(m, input_tokens, out)
            return Reservation(m, input_tokens, out)

    def _unhold(self, r: Reservation) -> None:
        self.held_tokens -= r.input + r.output
        self.held_dollars -= cost(r.model, r.input, r.output)
        r.state = DONE

    def permit(self, r: Reservation) -> bool:
        """The dispatch gate: lets an admitted request be sent unless the run has stopped since, in
        which case its hold is released and it is never sent."""
        with self.lock:
            if r.state != RESERVED:
                return False
            if self.stopped is not None:
                self._unhold(r)
                return False
            r.state = SENT
            return True

    def settle(self, r: Reservation, used: tuple[int, int] | None) -> bool:
        """Moves a sent request's hold to spending, at the reported usage or, with none, at the whole
        reservation; then stops the run if the usage overran the estimate or the cap, or if no
        role's smallest request still fits. Returns False, changing nothing, if `r` was already
        settled or was never sent."""
        with self.lock:
            if r.state != SENT:
                return False
            self._unhold(r)
            charged = (r.input, r.output) if used is None else used
            self.spent_tokens += sum(charged)
            self.spent_dollars += cost(r.model, *charged)
            if used is not None:
                if used[0] > r.input:
                    self._stop(f"model {r.model.model} billed {used[0]} prompt tokens against an input estimate of "
                               f"{r.input}: its tokenizer or prompt overhead allowance is wrong")
                if used[1] > r.output:
                    self._stop(f"model {r.model.model} billed {used[1]} completion tokens against the cap of {r.output} "
                               f"sent in {r.model.cap_field}: the endpoint doesn't honour that field")
            spent = self._exhausted()
            if spent:
                self._stop(spent)
            return True

    def _exhausted(self) -> str | None:
        if not self.floors:
            return None
        for m, floor in self.floors:
            if self._fit(m, floor, self.min_output, self.spent_tokens, self.spent_dollars) >= self.min_output:
                return None
        parts = []
        if self.token_limit is not None:
            parts.append(f"the token limit ({self.token_limit}) has {self.token_limit - self.spent_tokens} left")
        if self.dollar_limit is not None:
            parts.append(f"the dollar limit (${float(self.dollar_limit):.4f}) has "
                         f"${float(self.dollar_limit - self.spent_dollars):.6f} left")
        return "the budget is spent: " + " and ".join(parts) + ", which no role's smallest request fits"

    def check(self) -> None:
        """Stops the run if no role's smallest request fits what is left."""
        with self.lock:
            spent = self._exhausted()
            if spent:
                self._stop(spent)

    def release(self, r: Reservation) -> None:
        """Gives back an admitted request's hold when it is refused before the gate."""
        with self.lock:
            if r.state == RESERVED:
                self._unhold(r)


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


TEXT_PARTS = ("text", "refusal")


def check_content(body: dict) -> None:
    """Refuses a message content part other than text: what an image, audio or file part costs
    depends on what it refers to, not on the bytes of the request."""
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        raise Refused(400, "the request has no `messages` list")
    for i, m in enumerate(msgs):
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list):
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind not in TEXT_PARTS:
                    raise Refused(400, f"message {i} has a {kind!r} content part; the proxy forwards text only, "
                                       f"since its input estimate can't bound what other parts are billed")
        elif content is not None and not isinstance(content, str):
            raise Refused(400, f"message {i}'s content is neither text nor a list of text parts")


def final_usage_of(obj) -> tuple[int, int] | None:
    """A stream event's usage if it is the final count: on an event with no choices (where
    `include_usage` puts it) or one whose every choice has finished. Interim progress counts ride
    on unfinished choices and are not final."""
    if not isinstance(obj, dict):
        return None
    choices = obj.get("choices")
    if choices:
        if not isinstance(choices, list) or not all(isinstance(c, dict) and c.get("finish_reason") for c in choices):
            return None
    return usage_of(obj)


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


class Proxy:
    """The proxy's state: config, budget, ledger and stop reason. `handle` does one request; the
    HTTP server in `serve` calls it."""

    def __init__(self, config: ProxyConfig, ledger: Path, counters: dict[str, Callable[[dict], int]] | None = None):
        self.config = config
        # Tokenizers load before the ledger is claimed, so a tokenizer that fails leaves no ledger
        # behind to block the corrected retry.
        counters = dict(counters or {})
        for role in config.roles.values():
            m = role.model
            if m.tokenizer is not None and m.model not in counters:
                counters[m.model] = tokenizer_counter(m.tokenizer)
        self.counters = counters
        self.ledger = Path(ledger)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._ledger_file = self.ledger.open("x", encoding="utf-8")  # claimed for this run alone, held open
        except FileExistsError:
            raise ConfigError(f"the ledger {self.ledger} already exists; each run starts with a ledger of its own, "
                              f"so an earlier run's spending is never forgotten") from None
        st = os.fstat(self._ledger_file.fileno())
        self._ledger_id = (st.st_dev, st.st_ino)
        self._ledger_lock = threading.Lock()
        self._ids = iter(range(1, 1 << 62))
        self.records: list[dict] = []
        # Each role's smallest request: one empty user message and the minimum output cap, counted the
        # way its model counts input.
        self.smallest: list[tuple[ModelConfig, int]] = []
        for role in config.roles.values():
            mc = role.model
            body = {"model": mc.model, "messages": [{"role": "user", "content": ""}], mc.cap_field: config.min_output}
            try:
                n = self._estimate(mc, body)
            except Exception:  # noqa: BLE001 - a template that can't render it; one token is the floor
                n = 1
            self.smallest.append((mc, max(1, n)))
        self.budget = Budget(config.token_limit, config.dollar_limit, self.smallest, config.min_output)
        self.budget.check()  # limits no request fits stop the run before any traffic
        # No proxy from the environment and no redirects: the key goes only to the endpoint.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)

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
                f = self._ledger_file
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
                moved = self._ledger_moved()
                if moved:
                    raise OSError(moved)
            except (OSError, ValueError) as e:
                reason = f"the ledger {self.ledger} can't be written ({e}), so further usage would go unrecorded"
                self.stop(reason)  # first: a diagnostic that fails too must not keep the run going
                try:
                    print(f"budget proxy: {reason}", file=sys.stderr)
                except Exception:  # noqa: BLE001 - stderr closed or full; the stop reason has it
                    pass

    def _ledger_moved(self) -> str | None:
        """Why the ledger's path no longer names the file this run writes, or None."""
        try:
            st = os.stat(self.ledger)
        except FileNotFoundError:
            return "it was moved or deleted while the run was writing it"
        if (st.st_dev, st.st_ino) != self._ledger_id:
            return "it was replaced by another file while the run was writing it"
        return None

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
        streamed answer and returns a function taking each chunk; b"" ends it as complete, and a
        stream never given b"" ends incomplete when its connection closes."""
        rid = next(self._ids)
        m = ROUTE.match(path)
        role_name = m.group(1) if m else None
        role = self.config.roles.get(role_name) if role_name else None
        base = {"id": rid, "role": role_name if role else None, "model": role.model.model if role else None}
        try:
            if method != "POST" or role is None:
                raise Refused(404, f"{method} {path} is not a configured role's chat completions route")
            moved = self._ledger_moved()
            if moved:
                self.stop(f"the ledger {self.ledger} can't be written ({moved}), so further usage would go unrecorded")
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
            check_content(req)
            cap = output_cap(req, role.default_max_tokens)
            self._forward(role, req, cap, base, send, stream_write, opener or self._opener.open)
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
            opts = {k: v for k, v in opts.items() if k != "continuous_usage_stats"}  # final usage only
            out["stream_options"] = {**opts, "include_usage": True}

        def admitted(c: int) -> tuple[int, Reservation | None]:
            # The estimate is taken with the cap `c`; the cap sent is no larger, so no longer.
            out[mc.cap_field] = c
            try:
                est = self._estimate(mc, out)
            except Exception as e:  # noqa: BLE001 - a template that can't render this request
                raise Refused(400, f"model {mc.model}'s chat template can't count this request: {e}") from e
            return est, self.budget.admit(mc, est, c, self.config.min_output)

        estimate, res = admitted(cap)
        c = cap
        while res is None and self.stop_reason is None and len(str(c)) > len(str(self.config.min_output)):
            c = 10 ** (len(str(c)) - 1) - 1  # the largest cap with one digit fewer: a shorter body
            estimate, res = admitted(c)
        if res is None:
            if self.stop_reason:  # stopped while this request was being counted
                raise Refused(429, f"the run is stopped: {self.stop_reason}")
            raise Refused(429, f"input estimate {estimate} and the minimum output {self.config.min_output} "
                               f"don't fit in what is left of the budget")
        out[mc.cap_field] = res.output
        rec = {**base, "input_estimate": estimate, "reserved_output": res.output, "requested_output": cap}
        http = urllib.request.Request(self.config.endpoint.rstrip("/") + "/chat/completions", data=json.dumps(out).encode(),
                                      method="POST",
                                      headers={"Content-Type": "application/json",
                                               "Authorization": f"Bearer {self.config.api_key}",
                                               "Accept": "text/event-stream" if streaming else "application/json"})
        if not self.budget.permit(res):  # the run stopped after admission: never sent, nothing charged
            raise Refused(429, f"the run is stopped: {self.stop_reason}")

        last: list[tuple[int, int]] = []  # the last usage seen so far

        def finish() -> None:
            """Settles and records the request, once: before the reply that ends the exchange is
            relayed, so the agent's next request always sees this one's charge."""
            used = last[-1] if last else None
            if not self.budget.settle(res, used):
                return
            if used is None:
                charged = (res.input, res.output)
                rec.update(outcome="unreconciled")
            else:
                charged = used
                rec.update(outcome="settled", prompt_tokens=used[0], completion_tokens=used[1])
            rec.update(charged_tokens=sum(charged), charged_dollars=str(cost(mc, *charged)))
            self.record(rec)

        reply = None
        streamed = False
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
                    u = self._usage_from_json(payload)
                    if u is not None:
                        last.append(u)
                    reply = (e.code, self._redact(e.headers.get("Content-Type", "application/json")), self._redact_bytes(payload))
            else:
                with resp:
                    ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                    is_sse = ctype == "text/event-stream"  # media types are case-insensitive
                    if streaming and is_sse:
                        write = stream_write(resp.status)
                        streamed = True
                        complete = False
                        for raw, data, ended in sse_events(resp):
                            if data is not None and data.strip() == "[DONE]" and ended:
                                finish()
                                write(self._redact_bytes(raw))
                                complete = True
                                break
                            if data:
                                try:
                                    u = final_usage_of(json.loads(data))
                                except ValueError:
                                    u = None
                                if u is not None:
                                    last.append(u)
                            write(self._redact_bytes(raw))
                        if complete:
                            write(b"")  # the last chunk: only now is the agent's response whole
                        else:
                            # Left without its last chunk, so the agent sees an incomplete response.
                            rec["error"] = "the endpoint's stream ended before [DONE]"
                    else:
                        payload = resp.read()
                        u = self._usage_from_json(payload)
                        if u is not None:
                            last.append(u)
                        reply = (resp.status, self._redact(resp.headers.get("Content-Type", "application/json")),
                                 self._redact_bytes(payload))
        except (OSError, ValueError, http_client_errors()) as e:
            rec["error"] = self._redact(f"{type(e).__name__}: {e}")
            if not streamed:
                reply = (502, "application/json", json.dumps({"error": {"message": "the endpoint failed: " + rec["error"],
                                                                         "type": "budget_proxy"}}).encode())
        finally:
            finish()
        if reply is not None:
            try:
                send(*reply)
            except OSError:
                pass  # the agent is gone; its request is settled all the same

    def _redact(self, text: str) -> str:
        """`text` with the key, and its quoted form, taken out."""
        key = self.config.api_key
        for form in {key, repr(key)[1:-1], repr(key.encode())[2:-1]} if key else ():
            if form:
                text = text.replace(form, "<key>")
        return text

    def _redact_bytes(self, data: bytes) -> bytes:
        """`data` from the endpoint with the key taken out, so an error that echoes the request's
        `Authorization` header can't hand the key to the agent."""
        key = self.config.api_key.encode()
        return data.replace(key, b"<key>") if key else data

    @staticmethod
    def _usage_from_json(payload: bytes) -> tuple[int, int] | None:
        try:
            return usage_of(json.loads(payload))
        except ValueError:
            return None


def sse_events(resp):
    """Yields each server-sent event of `resp` as (its raw bytes, its data, whether it ended): the
    data is the event's `data:` lines joined with newlines, or None if it has none (a comment, or
    `event:`/`id:` fields only). An event ends at a blank line; CRLF and LF both end lines, and
    `data:` may be followed by one optional space. An unterminated last event is yielded at the end
    of the stream with `ended` False: the stream broke off inside it. An event larger than
    `MAX_BODY` raises ValueError."""
    raw: list[bytes] = []
    data: list[str] = []
    size = 0
    for line in resp:
        raw.append(line)
        size += len(line)
        if size > MAX_BODY:
            raise ValueError(f"a server-sent event is larger than {MAX_BODY} bytes")
        text = line.rstrip(b"\r\n")
        if not text:
            yield b"".join(raw), ("\n".join(data) if data else None), True
            raw, data, size = [], [], 0
            continue
        if text.startswith(b"data:"):
            v = text[5:]
            if v.startswith(b" "):
                v = v[1:]
            data.append(v.decode("utf-8", errors="replace"))
    if raw:
        yield b"".join(raw), ("\n".join(data) if data else None), False


def http_client_errors():
    import http.client

    return http.client.HTTPException


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    proxy: Proxy  # set on the subclass `serve` makes

    def log_message(self, format, *args):  # noqa: A002 - the base class's name
        pass  # the ledger is the record

    def _body(self) -> bytes | None:
        """The request body, or None, leaving it unread, if its length is missing or too large; the
        connection is then closed after the answer, so what is left of it is never parsed."""
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            n = -1
        if n < 0 or n > MAX_BODY:
            self.close_connection = True
            return None
        return self.rfile.read(n)

    def _send(self, status: int, ctype: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, status: int):
        self.send_response(status)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def write(chunk: bytes) -> None:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk) if chunk else b"0\r\n\r\n")
            self.wfile.flush()

        return write

    def _do(self, method: str) -> None:
        if method != "POST":
            self.close_connection = True  # refused, with any body it has left unread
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
        st = os.stat(self.server_address, follow_symlinks=False)
        self._bound = (st.st_dev, st.st_ino)
        self.server_name, self.server_port = "proxy", 0

    def server_close(self):
        """Closes the listener and removes its socket file (only if the path still names it), so the
        next run can listen at the same path."""
        super().server_close()
        try:
            st = os.stat(self.server_address, follow_symlinks=False)
            if (st.st_dev, st.st_ino) == getattr(self, "_bound", None):
                os.unlink(self.server_address)
        except OSError:
            pass

    def get_request(self):
        conn, _ = self.socket.accept()
        return conn, ("unix", 0)


def serve(proxy: Proxy, *, host: str = "127.0.0.1", port: int = 0, unix_socket: Path | None = None) -> ThreadingHTTPServer:
    """Starts the proxy on a TCP port (default: a free one on loopback) or a Unix socket, in a daemon
    thread, and returns the server (`server_address`, `shutdown()`, then `server_close()`, which
    also removes the Unix socket file)."""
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
