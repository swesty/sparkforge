"""`sparkforge onboard <command>`: the harness's command line."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="sparkforge onboard",
        description="Model-onboarding harness. Built so far: the oracle and the speed bar; "
                    "the agent loop (`sparkforge onboard <checkpoint> --config harness.toml`) comes later.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("oracle", help="record reference activations, logits and the noise floor")
    o.add_argument("checkpoint", type=Path, help="Hugging Face checkpoint directory (safetensors)")
    o.add_argument("--out", type=Path, required=True,
                   help="agent-readable output: fixed-set prompts, references, floor and manifest")
    o.add_argument("--judge-out", type=Path, required=True,
                   help="judge-only output for the held-out set (prompts, references, manifest); "
                        "must be outside --out and never mounted where agents or candidates run")
    o.add_argument("--held-out-prompts", type=Path, required=True,
                   help="the judge's held-out prompts, a JSON array of strings; must be outside the repository, "
                        "the installed package, --out and --judge-out")
    o.add_argument("--max-tokens", type=int, default=256, help="tokens per prompt (default 256)")
    o.add_argument("--device", default="auto", help="device_map for transformers (default auto)")
    o.add_argument("--allow-remote-code", action="store_true",
                   help="accept a checkpoint with auto_map (runs only in a container; not built yet)")
    o.add_argument("--timed", type=Path,
                   help="a speed bar run's judge directory (sealed with manifest.json); its timed sequences get "
                        "references at every timed position in --judge-out")

    s = sub.add_parser("speedbar", help="measure the speed bar: vLLM if it serves the model, else no comparable bar")
    s.add_argument("--oracle", type=Path, required=True,
                   help="the oracle's --out directory (prompts.json, and manifest.json with the checkpoint identity)")
    s.add_argument("--out", type=Path, required=True, help="where to write speedbar.json")
    s.add_argument("--contexts", type=ints, default=[4096, 32768])
    s.add_argument("--url", help="vLLM server, for example http://127.0.0.1:8000")
    s.add_argument("--model", help="the model name the vLLM server serves")
    s.add_argument("--steps", type=int, default=256, help="decode steps per run (at least 2; default 256)")
    s.add_argument("--reps", type=int, default=3)

    a = ap.parse_args(argv)
    if a.cmd == "speedbar":
        if bool(a.url) != bool(a.model):
            s.error("--url and --model go together")
        if a.url:
            from .speedbar import url_problem
            problem = url_problem(a.url)
            if problem:
                s.error(f"--url: {problem}")  # the URL itself isn't echoed: it may hold a credential
        if a.steps < 2:
            s.error("--steps must be at least 2: one token gives no decode window")
        if a.reps < 1:
            s.error("--reps must be at least 1")
    if a.cmd == "oracle":
        from .floor import FloorError
        from .oracle import OracleError, run
        try:
            manifest = run(a.checkpoint, a.out, a.judge_out, a.held_out_prompts,
                           allow_remote_code=a.allow_remote_code, max_tokens=a.max_tokens, device=a.device,
                           timed=a.timed)
        except (OracleError, FloorError) as e:
            print(f"oracle: {e}", file=sys.stderr)
            return 2
        floor = json.loads((a.out / "floor.json").read_text())
        print(f"oracle: {len(manifest['files'])} files in {a.out}, held-out set in {a.judge_out}; "
              f"floor top-1 agreement {floor['top1_agreement']:.4f}, "
              f"worst layer error {max(floor['per_layer_error']):.3e}")
        return 0
    if a.cmd == "speedbar":
        import hashlib

        from .files import read_regular
        from .speedbar import local_gpu, measure
        try:
            manifest = json.loads(read_regular(a.oracle / "manifest.json"))
            identity = manifest["checkpoint_identity"]
            if not isinstance(identity, dict) or not isinstance(identity.get("sha256"), str):
                raise ValueError("checkpoint_identity has no sha256")
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            print(f"speedbar: {a.oracle} isn't a fixed oracle bundle with a checkpoint identity "
                  f"({type(e).__name__}: {e}); rerun the oracle", file=sys.stderr)
            return 2
        # The prompt is the exact bytes the oracle recorded: checked against the manifest before
        # anything is sent, so an edited or mixed-in prompts.json can't give a bar for other input.
        try:
            raw = read_regular(a.oracle / "prompts.json")
            want = manifest["files"]["prompts.json"]["sha256"]
            if hashlib.sha256(raw).hexdigest() != want:
                raise ValueError("prompts.json doesn't match the checksum in manifest.json")
            base = json.loads(raw)["fixed"][0]
            if not isinstance(base, list) or not base or not all(isinstance(t, int) for t in base):
                raise ValueError("the first fixed prompt isn't a list of token ids")
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            print(f"speedbar: {a.oracle}'s fixed prompt can't be used ({type(e).__name__}: {e}); "
                  "rerun the oracle", file=sys.stderr)
            return 2
        bar = measure(a.contexts, base, url=a.url, model=a.model, identity=identity, steps=a.steps, reps=a.reps,
                      gpu=local_gpu(), oracle_run=manifest.get("run"), prompts_sha256=want)
        from .files import publish_text
        try:
            publish_text(a.out, json.dumps(bar, indent=2, allow_nan=False) + "\n")
        except OSError as e:
            print(f"speedbar: couldn't write {a.out} ({e}); any previous result there is unchanged", file=sys.stderr)
            return 2
        print(f"speedbar ({bar['kind']}): " + ", ".join(
            f"ctx {c['ctx']} {c['tok_s']:.2f} tok/s" if c["tok_s"] is not None else f"ctx {c['ctx']} no comparable bar"
            for c in bar["contexts"]))
        if bar["kind"] == "none":
            print(f"speedbar: no comparable bar: {bar['why']}", file=sys.stderr)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
