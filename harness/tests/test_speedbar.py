import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import sparkforge_harness.speedbar as speedbar
from sparkforge_harness.__main__ import main
from sparkforge_harness.provenance import checkpoint_identity
from sparkforge_harness.speedbar import complete, context_prompt, decode_rate, measure


def fake_checkpoint(d, seed: int):
    """A directory shaped like a checkpoint: config.json and one safetensors shard whose tensor data
    depends on `seed` (same names and sizes for every seed, like two fine-tunes of one model)."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
    header = json.dumps({"w": {"dtype": "U8", "shape": [4096], "data_offsets": [0, 4096]}}).encode()
    data = bytes((seed * 31 + i) % 256 for i in range(4096))
    (d / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + data)
    return d


@pytest.fixture
def ckpt(tmp_path):
    """The oracle's checkpoint, and its identity as the oracle records it."""
    d = fake_checkpoint(tmp_path / "ckpt-a", seed=1)
    return d, checkpoint_identity(d)


def test_a_context_prompt_has_exactly_ctx_tokens():
    assert context_prompt([1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]
    assert context_prompt([5, 6], 1) == [5]


def test_decode_rate_leaves_out_the_first_chunk():
    # 1 token in the first chunk at 0.5 s, then 4 more by 0.9 s: 4 tokens in 0.4 s.
    assert decode_rate([0.5, 0.6, 0.7, 0.8, 0.9], [1, 1, 1, 1, 1], 5) == pytest.approx(10.0)
    assert decode_rate([0.5], [1], 1) is None


class FakeVllm(BaseHTTPRequestHandler):
    """A streaming /v1/completions server. `mode` picks how it misbehaves; `max_len` rejects a
    request whose prompt plus decode exceeds it, as a vLLM server started with --max-model-len does;
    `truncate_over` cuts a chunked response short for a prompt longer than it; /v1/models lists
    `served` with `root` as its checkpoint path."""
    bodies: list = []
    status = 200
    mode = "ok"
    max_len = None
    truncate_over = None
    served = "m"
    root = None
    null_over = None

    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": FakeVllm.served, "object": "model",
                                                       "root": FakeVllm.root}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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
        if FakeVllm.truncate_over is not None and len(body["prompt"]) > FakeVllm.truncate_over:
            # A chunked stream that stops mid-chunk, as when the server or a proxy restarts.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            first = f"data: {json.dumps({'choices': [{'text': 'x', 'token_ids': [0]}]})}\n\n".encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(first), first))
            self.wfile.write(b"400\r\ndata: {\"cho")
            self.wfile.flush()
            self.close_connection = True
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if FakeVllm.mode == "one_chunk":
            chunks = [list(range(n))]
        elif FakeVllm.mode == "short":
            chunks = [[i] for i in range(n // 2)]
        elif FakeVllm.mode == "sparse":
            chunks = [[0], [1]]  # two timed tokens, but the usage record below claims all n
        else:
            chunks = [[i] for i in range(n)]
        if FakeVllm.mode == "no_ids":
            for _ in range(n):
                self.wfile.write(f"data: {json.dumps({'choices': [{'text': 'x'}]})}\n\n".encode())
            usage = {"choices": [], "usage": {"completion_tokens": n}}
            self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
            return
        if FakeVllm.mode == "garbage":
            self.wfile.write(b"data: {not json\n\n")
        if FakeVllm.null_over is not None and len(body["prompt"]) > FakeVllm.null_over:
            self.wfile.write(b"data: null\n\n")  # JSON, but not an event object
        for ids in chunks:
            self.wfile.write(f"data: {json.dumps({'choices': [{'text': 'x', 'token_ids': ids}]})}\n\n".encode())
            self.wfile.flush()
        total = n if FakeVllm.mode == "sparse" else sum(len(c) for c in chunks)
        usage = {"choices": [], "usage": {"completion_tokens": total}}
        end = b"" if FakeVllm.mode == "no_done" else b"data: [DONE]\n\n"
        self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode() + end)
        if FakeVllm.mode == "no_done":
            self.close_connection = True  # close-delimited: the stream just stops

    def reply(self, status, text):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(text)

    def log_message(self, *a):
        pass


@pytest.fixture
def server(ckpt):
    FakeVllm.bodies, FakeVllm.status, FakeVllm.mode, FakeVllm.max_len = [], 200, "ok", None
    FakeVllm.truncate_over, FakeVllm.served, FakeVllm.root = None, "m", str(ckpt[0])
    FakeVllm.null_over = None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def no_subprocess(monkeypatch):
    """The speed bar never runs another program (the planner fallback is gone)."""
    def refuse(*a, **k):
        raise AssertionError(f"speedbar ran a subprocess: {a}")
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)


def test_the_vllm_bar_sends_token_ids_greedy_and_takes_the_median(server, ckpt):
    bar = measure([5, 10], [7, 8, 9], url=server, model="m", identity=ckpt[1], steps=4, reps=3)
    assert bar["kind"] == "vllm" and [c["ctx"] for c in bar["contexts"]] == [5, 10]
    assert all(len(c["runs_tok_s"]) == 3 and c["tok_s"] > 0 for c in bar["contexts"])
    b = FakeVllm.bodies[0]
    assert b["prompt"] == [7, 8, 9, 7, 8] and b["temperature"] == 0
    assert b["min_tokens"] == b["max_tokens"] == 4 and b["ignore_eos"] is True


def test_without_a_server_there_is_no_comparable_bar_and_no_planner_ceiling(no_subprocess, ckpt):
    bar = measure([4096, 32768], [1], url=None, model=None, identity=ckpt[1])
    assert bar["kind"] == "none" and "no vLLM server" in bar["why"]
    assert [c["tok_s"] for c in bar["contexts"]] == [None, None]


def test_when_vllm_cant_serve_the_model_there_is_no_comparable_bar(server, no_subprocess, ckpt):
    FakeVllm.status = 404
    bar = measure([4096], [1], url=server, model="m", identity=ckpt[1], steps=2, reps=1)
    assert bar["kind"] == "none" and "HTTP 404" in bar["why"]
    assert bar["contexts"][0]["tok_s"] is None


def test_a_32k_server_keeps_the_context_it_measured(server, no_subprocess, ckpt):
    # The default long run needs 32,768 + steps tokens, more than a 32K server takes.
    FakeVllm.max_len = 32768
    bar = measure([4096, 32768], [3, 1, 4], url=server, model="m", identity=ckpt[1], steps=4, reps=2)
    short, long = bar["contexts"]
    assert bar["kind"] == "vllm"
    assert short["ctx"] == 4096 and short["tok_s"] > 0 and len(short["runs_tok_s"]) == 2
    assert long["ctx"] == 32768 and long["tok_s"] is None and "HTTP 400" in long["why"]


def test_a_connection_failure_gives_no_comparable_bar(no_subprocess, ckpt):
    bar = measure([4096], [1], url="http://127.0.0.1:9", model="m", identity=ckpt[1], steps=2, reps=1)
    assert bar["kind"] == "none" and "/v1/models" in bar["why"]


def test_a_stream_with_no_decode_window_is_not_a_measurement(server, no_subprocess, ckpt):
    FakeVllm.mode = "one_chunk"  # every token arrives in one chunk: there is no second timestamp
    assert "no decode window" in complete(server, "m", [1, 2], 4)["error"]
    bar = measure([8], [1, 2], url=server, model="m", identity=ckpt[1], steps=4, reps=1)
    assert bar["kind"] == "none" and "no decode window" in bar["contexts"][0]["why"]


def test_one_step_is_refused_before_anything_is_sent(server, ckpt):
    with pytest.raises(ValueError, match="at least 2"):
        measure([8], [1], url=server, model="m", identity=ckpt[1], steps=1, reps=1)
    assert FakeVllm.bodies == []


def test_a_short_completion_is_not_a_full_length_measurement(server, no_subprocess, ckpt):
    FakeVllm.mode = "short"  # HTTP 200, normal stream, usage reports half the requested tokens
    assert "8 tokens, not the 16 requested" in complete(server, "m", [1, 2], 16)["error"]
    bar = measure([8], [1, 2], url=server, model="m", identity=ckpt[1], steps=16, reps=1)
    assert bar["kind"] == "none" and bar["contexts"][0]["tok_s"] is None


def test_a_stream_that_isnt_json_is_not_a_measurement(server, no_subprocess, ckpt):
    FakeVllm.mode = "garbage"
    bar = measure([8], [1, 2], url=server, model="m", identity=ckpt[1], steps=4, reps=1)
    assert bar["kind"] == "none" and "isn't JSON" in bar["why"]


def oracle_dir(tmp_path, identity):
    """The fixed bundle `speedbar --oracle` reads: prompts.json and a manifest with the identity."""
    import hashlib
    d = tmp_path / "oracle"
    d.mkdir()
    prompts = json.dumps({"fixed": [[1, 2, 3]]}).encode()
    (d / "prompts.json").write_bytes(prompts)
    files = {"prompts.json": {"sha256": hashlib.sha256(prompts).hexdigest(), "bytes": len(prompts)}}
    (d / "manifest.json").write_text(json.dumps({"format": "sparkforge-oracle/1", "set": "fixed",
                                                 "checkpoint_identity": identity, "files": files}))
    return d


def test_the_cli_writes_no_bar_without_a_server_or_sparkforge_on_path(tmp_path, monkeypatch, no_subprocess, ckpt):
    # Launched by path (./target/debug/sparkforge onboard ...) with no sparkforge on PATH.
    monkeypatch.setenv("PATH", "")
    out = tmp_path / "speedbar.json"
    assert main(["speedbar", "--oracle", str(oracle_dir(tmp_path, ckpt[1])), "--out", str(out)]) == 0
    bar = json.loads(out.read_text())
    assert bar["kind"] == "none" and [c["ctx"] for c in bar["contexts"]] == [4096, 32768]
    assert bar["gpu"] is None  # no nvidia-smi on an empty PATH


def test_an_interrupted_stream_keeps_the_context_already_measured(server, tmp_path, monkeypatch, ckpt):
    FakeVllm.truncate_over = 4096  # the 4K run completes; the 32K stream stops mid-chunk
    monkeypatch.setattr(speedbar, "local_gpu", lambda: "NVIDIA GB10")
    out = tmp_path / "speedbar.json"
    assert main(["speedbar", "--oracle", str(oracle_dir(tmp_path, ckpt[1])), "--out", str(out), "--url", server,
                 "--model", "m", "--steps", "4", "--reps", "1"]) == 0
    bar = json.loads(out.read_text())
    short, long = bar["contexts"]
    assert bar["kind"] == "vllm" and bar["gpu"] == "NVIDIA GB10" and bar["checkpoint_identity"] == ckpt[1]["sha256"]
    assert short["ctx"] == 4096 and short["tok_s"] > 0
    assert long["ctx"] == 32768 and long["tok_s"] is None and "IncompleteRead" in long["why"]


def test_an_unchanged_alias_serving_a_different_checkpoint_gives_no_bar(server, tmp_path, no_subprocess, ckpt):
    FakeVllm.root = str(fake_checkpoint(tmp_path / "ckpt-b", seed=2))  # same names and sizes, other weights
    bar = measure([8], [1, 2], url=server, model="m", identity=ckpt[1], steps=4, reps=1)
    assert bar["kind"] == "none" and "not the oracle's" in bar["why"] and FakeVllm.bodies == []


def test_a_served_root_that_isnt_a_local_checkpoint_gives_no_bar(server, no_subprocess, ckpt):
    FakeVllm.root = "meta-llama/Llama-3.1-8B-Instruct"
    bar = measure([8], [1, 2], url=server, model="m", identity=ckpt[1], steps=4, reps=1)
    assert bar["kind"] == "none" and "isn't a local checkpoint" in bar["why"] and FakeVllm.bodies == []


def test_an_alias_the_server_doesnt_list_gives_no_bar(server, no_subprocess, ckpt):
    FakeVllm.served = "other"
    bar = measure([8], [1, 2], url=server, model="m", identity=ckpt[1], steps=4, reps=1)
    assert bar["kind"] == "none" and "doesn't list 'm'" in bar["why"]


@pytest.mark.parametrize("url", ["http://192.0.2.10:8000", "http://spark-2.example:8000", "http://[2001:db8::1]:80"])
def test_a_server_off_loopback_gives_no_bar_and_is_never_contacted(url, no_subprocess, ckpt):
    bar = measure([8], [1, 2], url=url, model="m", identity=ckpt[1], steps=4, reps=1)
    assert bar["kind"] == "none" and "isn't on loopback" in bar["why"]


@pytest.mark.parametrize("host,ok", [("127.0.0.1", True), ("::1", True), ("localhost", True), ("127.3.0.1", True),
                                     ("10.0.0.1", False), ("0.0.0.0", False), (None, False)])
def test_loopback_hosts(host, ok):
    assert speedbar.is_loopback(host) is ok


def test_the_identity_tells_apart_checkpoints_with_the_same_names_and_sizes(tmp_path):
    a, b = fake_checkpoint(tmp_path / "a", 1), fake_checkpoint(tmp_path / "b", 2)
    assert checkpoint_identity(a)["sha256"] != checkpoint_identity(b)["sha256"]
    assert checkpoint_identity(a)["sha256"] == checkpoint_identity(fake_checkpoint(tmp_path / "a2", 1))["sha256"]


def test_the_cli_refuses_an_oracle_dir_without_a_checkpoint_identity(tmp_path, capsys):
    d = tmp_path / "old"
    d.mkdir()
    (d / "prompts.json").write_text(json.dumps({"fixed": [[1]]}))
    (d / "manifest.json").write_text(json.dumps({"files": {}}))
    assert main(["speedbar", "--oracle", str(d), "--out", str(tmp_path / "o.json")]) == 2
    assert "checkpoint identity" in capsys.readouterr().err


@pytest.mark.parametrize("args", [["--steps", "1"], ["--url", "http://x"], ["--reps", "0"]])
def test_the_cli_rejects_settings_that_cant_measure(tmp_path, args):
    with pytest.raises(SystemExit) as e:
        main(["speedbar", "--oracle", str(tmp_path), "--out", str(tmp_path / "o.json"), *args])
    assert e.value.code == 2


def test_a_malformed_event_fails_only_its_context(server, tmp_path, monkeypatch, ckpt):
    FakeVllm.null_over = 4096  # the 4K run completes; the 32K stream carries `data: null`
    monkeypatch.setattr(speedbar, "local_gpu", lambda: "NVIDIA GB10")
    out = tmp_path / "speedbar.json"
    assert main(["speedbar", "--oracle", str(oracle_dir(tmp_path, ckpt[1])), "--out", str(out), "--url", server,
                 "--model", "m", "--steps", "4", "--reps", "1"]) == 0
    short, long = json.loads(out.read_text())["contexts"]
    assert short["ctx"] == 4096 and short["tok_s"] > 0
    assert long["ctx"] == 32768 and long["tok_s"] is None and "malformed event" in long["why"]


@pytest.mark.parametrize("event", [b"null", b"[1, 2]", b'"text"', b'{"choices": "x"}', b'{"choices": [null]}',
                                   b'{"choices": [{"token_ids": 3}]}', b'{"usage": 5}'])
def test_each_malformed_event_shape_is_named(event):
    import json as j
    assert speedbar.event_problem(j.loads(event)) is not None
    assert speedbar.event_problem({"choices": [{"text": "x", "token_ids": [1]}], "usage": None}) is None


def test_a_failed_write_keeps_the_previous_speedbar(tmp_path, monkeypatch, no_subprocess, ckpt, capsys):
    import os
    out = tmp_path / "speedbar.json"
    out.write_text('{"kind": "vllm", "previous": true}\n')
    out.chmod(0o640)

    def full_disk(fd):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(os, "fsync", full_disk)
    assert main(["speedbar", "--oracle", str(oracle_dir(tmp_path, ckpt[1])), "--out", str(out)]) == 2
    assert out.read_text() == '{"kind": "vllm", "previous": true}\n'
    assert "No space left" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-a", "oracle", "speedbar.json"]
    monkeypatch.undo()
    assert main(["speedbar", "--oracle", str(oracle_dir_again(tmp_path, ckpt[1])), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["kind"] == "none" and (out.stat().st_mode & 0o777) == 0o640


def oracle_dir_again(tmp_path, identity):
    import shutil
    shutil.rmtree(tmp_path / "oracle")
    return oracle_dir(tmp_path, identity)


def test_the_identity_covers_every_weight_byte(tmp_path):
    """Two shards with the same config, header, size and first and last MiB, differing in one byte
    in the middle, as a localized tensor edit would."""
    def shard_ckpt(d, middle: int):
        d.mkdir()
        (d / "config.json").write_text('{"model_type": "llama"}')
        n = 3 << 20
        header = json.dumps({"w": {"dtype": "U8", "shape": [n], "data_offsets": [0, n]}}).encode()
        data = bytearray(n)
        data[n // 2] = middle
        (d / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(data))
        return d
    a, b = shard_ckpt(tmp_path / "a", 0), shard_ckpt(tmp_path / "b", 1)
    assert checkpoint_identity(a)["sha256"] != checkpoint_identity(b)["sha256"]
    assert checkpoint_identity(a)["scheme"] == "sha256-full/1"


def test_an_edited_prompt_gives_no_bar_and_sends_nothing(server, tmp_path, ckpt, capsys):
    d = oracle_dir(tmp_path, ckpt[1])
    (d / "prompts.json").write_text(json.dumps({"fixed": [[9, 9, 9]]}))  # valid ids, not the oracle's
    out = tmp_path / "speedbar.json"
    assert main(["speedbar", "--oracle", str(d), "--out", str(out), "--url", server, "--model", "m",
                 "--steps", "4", "--reps", "1"]) == 2
    assert "checksum" in capsys.readouterr().err and not out.exists() and FakeVllm.bodies == []


def test_a_fifo_for_the_manifest_is_refused_without_blocking(tmp_path, ckpt, capsys):
    import os
    d = oracle_dir(tmp_path, ckpt[1])
    (d / "manifest.json").unlink()
    os.mkfifo(d / "manifest.json")
    assert main(["speedbar", "--oracle", str(d), "--out", str(tmp_path / "o.json")]) == 2
    assert "regular file" in capsys.readouterr().err


@pytest.mark.parametrize("mode,why", [("sparse", "usage record says"), ("no_ids", "no token_ids")])
def test_a_stream_whose_token_ids_dont_add_up_is_not_a_measurement(server, no_subprocess, ckpt, mode, why):
    FakeVllm.mode = mode
    bar = measure([8], [1, 2], url=server, model="m", identity=ckpt[1], steps=256, reps=1)
    assert bar["kind"] == "none" and why in bar["why"]


def test_a_url_with_credentials_is_refused_and_never_written(tmp_path, ckpt, capsys):
    url = "http://operator:hunter2-secret@127.0.0.1:8000"
    out = tmp_path / "speedbar.json"
    with pytest.raises(SystemExit):
        main(["speedbar", "--oracle", str(oracle_dir(tmp_path, ckpt[1])), "--out", str(out), "--url", url,
              "--model", "m"])
    err = capsys.readouterr().err
    assert "user name or password" in err and "hunter2" not in err and not out.exists()
    with pytest.raises(ValueError, match="user name or password"):
        measure([8], [1, 2], url=url, model="m", identity=ckpt[1], steps=4, reps=1)


def test_a_stream_that_stops_before_done_is_not_a_measurement(server, no_subprocess, ckpt):
    FakeVllm.mode = "no_done"  # every token and a matching usage record, then the connection closes
    bar = measure([8], [1, 2], url=server, model="m", identity=ckpt[1], steps=4, reps=1)
    assert bar["kind"] == "none" and "[DONE]" in bar["why"]


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/?api_key=SECRET-VALUE", "http://127.0.0.1:8000/#SECRET-VALUE",
                                 "http://127.0.0.1:8000/v1?SECRET-VALUE", "https://127.0.0.1:8000"])
def test_a_url_with_anything_but_host_and_port_is_refused_and_never_written(tmp_path, ckpt, capsys, url):
    out = tmp_path / "speedbar.json"
    with pytest.raises(SystemExit):
        main(["speedbar", "--oracle", str(oracle_dir(tmp_path, ckpt[1])), "--out", str(out), "--url", url,
              "--model", "m"])
    err = capsys.readouterr().err
    assert "--url" in err and "SECRET-VALUE" not in err and not out.exists()
    with pytest.raises(ValueError):
        measure([8], [1, 2], url=url, model="m", identity=ckpt[1], steps=4, reps=1)


def test_the_identity_covers_shards_the_index_puts_in_a_subdirectory(tmp_path):
    def nested(d, byte: int):
        fake_checkpoint(d, seed=1)
        (d / "weights").mkdir()
        (d / "weights" / "model-00002-of-00002.safetensors").write_bytes(bytes([byte]) * 64)
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
            "a": "model.safetensors", "b": "weights/model-00002-of-00002.safetensors"}}))
        return d
    a, b = nested(tmp_path / "a", 1), nested(tmp_path / "b", 2)  # differ only in the nested shard
    ida = checkpoint_identity(a)
    assert ida["sha256"] != checkpoint_identity(b)["sha256"]
    assert [s[0] for s in ida["shards"]] == ["model.safetensors", "weights/model-00002-of-00002.safetensors"]


def test_an_index_naming_a_shard_outside_the_checkpoint_is_refused(tmp_path):
    from sparkforge_harness.provenance import IdentityError
    d = fake_checkpoint(tmp_path / "c", seed=1)
    (tmp_path / "elsewhere.safetensors").write_bytes(b"x")
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "../elsewhere.safetensors"}}))
    with pytest.raises(IdentityError, match="outside the checkpoint"):
        checkpoint_identity(d)


def test_the_bar_records_the_oracle_run_and_prompt_it_measured(server, tmp_path, ckpt):
    import hashlib
    d = oracle_dir(tmp_path, ckpt[1])
    manifest = json.loads((d / "manifest.json").read_text())
    manifest["run"] = "run-123"
    (d / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "speedbar.json"
    assert main(["speedbar", "--oracle", str(d), "--out", str(out), "--url", server, "--model", "m",
                 "--steps", "4", "--reps", "1", "--contexts", "8"]) == 0
    bar = json.loads(out.read_text())
    assert bar["oracle_run"] == "run-123"
    assert bar["prompts_sha256"] == hashlib.sha256((d / "prompts.json").read_bytes()).hexdigest()
