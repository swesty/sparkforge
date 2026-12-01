"""`sparkforge onboard <command>`: the harness's command line."""
from __future__ import annotations

import argparse
import json
import shlex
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
    o.add_argument("--out", type=Path, required=True, help="output directory")
    o.add_argument("--max-tokens", type=int, default=256, help="tokens per prompt (default 256)")
    o.add_argument("--device", default="auto", help="device_map for transformers (default auto)")
    o.add_argument("--allow-remote-code", action="store_true",
                   help="accept a checkpoint with auto_map (runs only in a container; not built yet)")

    s = sub.add_parser("speedbar", help="measure the speed bar: vLLM if it serves the model, else the planner ceiling")
    s.add_argument("config", help="the model's config.json, for the planner fallback")
    s.add_argument("--prompts", type=Path, required=True, help="prompts.json from the oracle")
    s.add_argument("--out", type=Path, required=True, help="where to write speedbar.json")
    s.add_argument("--contexts", type=ints, default=[4096, 32768])
    s.add_argument("--url", help="vLLM server, for example http://127.0.0.1:8000")
    s.add_argument("--model", help="the model name the vLLM server serves")
    s.add_argument("--steps", type=int, default=256)
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--sparkforge", default="sparkforge", help="command that runs sparkforge (default: sparkforge)")

    a = ap.parse_args(argv)
    if a.cmd == "oracle":
        from .oracle import OracleError, run
        try:
            manifest = run(a.checkpoint, a.out, allow_remote_code=a.allow_remote_code,
                           max_tokens=a.max_tokens, device=a.device)
        except OracleError as e:
            print(f"oracle: {e}", file=sys.stderr)
            return 2
        floor = json.loads((a.out / "floor.json").read_text())
        print(f"oracle: {len(manifest['files'])} files in {a.out}; floor top-1 agreement {floor['top1_agreement']:.4f}, "
              f"worst layer error {max(floor['per_layer_error']):.3e}")
        return 0
    if a.cmd == "speedbar":
        from .speedbar import measure
        base = json.loads(a.prompts.read_text())["fixed"][0]
        bar = measure(a.config, a.contexts, base, url=a.url, model=a.model,
                      sparkforge=shlex.split(a.sparkforge), steps=a.steps, reps=a.reps)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(bar, indent=2) + "\n")
        print(f"speedbar ({bar['kind']}): " + ", ".join(f"ctx {c['ctx']} {c['tok_s']:.2f} tok/s" for c in bar["contexts"]))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
