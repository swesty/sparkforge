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

    s = sub.add_parser("speedbar", help="decide the timed sequences and the speed bar (vLLM when its registry "
                                        "implements the model); runs before the oracle")
    s.add_argument("checkpoint", type=Path, help="Hugging Face checkpoint directory (safetensors)")
    s.add_argument("--out", type=Path, required=True,
                   help="a new directory for speedbar.json and the profile of vLLM's decode, which agents may read "
                        "(an existing path is refused)")
    s.add_argument("--judge-out", type=Path, required=True,
                   help="a new judge-only directory (owner-only) for timed.json, vLLM's logs and the manifest; "
                        "pass it to `oracle --timed`")
    s.add_argument("--timed-prompts", type=Path, required=True,
                   help="the judge's timed texts, a JSON array of strings, one per context and repeat, each at least "
                        "context + steps + 1 tokens; outside the repository like --held-out-prompts")
    s.add_argument("--contexts", type=ints, default=[4096, 32768])
    s.add_argument("--reps", type=int, default=3, help="timed sequences per context, each from its own text")
    s.add_argument("--steps", type=int, default=256, help="timed steps per sequence (at least 2; default 256)")
    s.add_argument("--speed-bar", help='"none", or a tok/s bar that holds whatever vLLM does; omit to use vLLM')
    s.add_argument("--vllm-recipe", type=Path,
                   help="JSON recipe saying where vLLM runs (host or docker), what it needs and where Nsight Systems "
                        "is installed (without that no profile is kept); see recipe.py (default: `vllm` and "
                        "`python3` on this host)")
    s.add_argument("--vllm-retries", type=int, default=2,
                   help="further attempts after vLLM fails to start or measure, and again for the profiled launch "
                        "(default 2)")
    s.add_argument("--startup-timeout", type=float, default=3600)
    s.add_argument("--idle-timeout", type=float, default=600,
                   help="how long to wait for other GPU processes to leave before giving up (never stops them)")
    s.add_argument("--overlap-retries", type=int, default=3)

    a = ap.parse_args(argv)
    if a.cmd == "speedbar":
        if a.steps < 2:
            s.error("--steps must be at least 2")
        if a.reps < 1:
            s.error("--reps must be at least 1")
        if a.vllm_retries < 0 or a.overlap_retries < 0:
            s.error("--vllm-retries and --overlap-retries can't be negative")
        try:
            from .speedbar import parse_bar
            a.speed_bar = parse_bar(a.speed_bar)
        except ValueError as e:
            s.error(str(e))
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
              f"worst layer relative RMS {max(floor['per_layer_rel_rms']):.3e} "
              f"(largest-element error {max(floor['per_layer_error']):.3e})")
        return 0
    if a.cmd == "speedbar":
        from .speedbar import Terminated, stop_on_signals
        try:
            with stop_on_signals():
                return speedbar_main(a)
        except Terminated as e:
            print(f"speedbar: stopped by signal {e.signum}; the vLLM server it started was stopped, and the judge "
                  "directory has no manifest", file=sys.stderr)
            return 128 + e.signum
    return 1


def _inside(p: Path, d: Path) -> bool:
    p, d = p.resolve(), d.resolve()
    return p == d or d in p.parents


def _rope_scaled(v) -> bool:
    """Whether a config's rope_scaling / rope_parameters value scales the positions (anything but the
    default type, an unknown shape included)."""
    if v is None:
        return False
    if not isinstance(v, dict):
        return True
    if "rope_type" in v or "type" in v:
        return (v.get("rope_type") or v.get("type")) != "default"
    return any(_rope_scaled(x) for x in v.values() if isinstance(x, dict))  # per layer type


def check_fits(ckpt: Path, contexts: list[int], steps: int) -> None:
    """Refuses bench contexts the model can't hold: vLLM is measured at each one (spec
    "model-onboarding"), and a context plus steps+1 tokens over the config's max_position_embeddings
    (or its text_config's) would stop vLLM from starting at all. No check when the config has neither,
    or when it scales RoPE: vLLM derives the longer limit itself, and its refusal is a failed attempt."""
    cfg = json.loads((ckpt / "config.json").read_text())
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    if any(_rope_scaled(c.get(k)) for c in (cfg, text) for k in ("rope_scaling", "rope_parameters")):
        return
    limit = cfg.get("max_position_embeddings") or text.get("max_position_embeddings")
    if not isinstance(limit, int) or isinstance(limit, bool):
        return
    over = [c for c in contexts if c + steps + 1 > limit]
    if over:
        fit = [c for c in contexts if c not in over]
        raise ValueError(f"the model holds {limit} tokens, so contexts {over} don't fit with {steps}+1 timed tokens "
                         f"after them; pass --contexts with ones that do" + (f" (of these, {fit})" if fit else ""))


def speedbar_main(a) -> int:
    """Exit 0 with a bar decided (vLLM, explicit or none); 3 when vLLM should have supplied the bar and
    couldn't, so the run stops before any agent starts; 2 when the inputs or the GPU stop it."""
    from . import speedbar
    from .gpu import GpuBusy, GpuQueryError
    from .oracle import OracleError, check_held_out_path, hub_closed
    from .prompts import FIXED
    from .provenance import checkpoint_identity
    from .recipe import RecipeError, check_mounts, load
    from .timed import TimedError, create_dir, load_texts

    def fail(msg) -> int:
        print(f"speedbar: {msg}", file=sys.stderr)
        return 2
    try:
        rec = load(a.vllm_recipe)
        if _inside(a.out, a.judge_out) or _inside(a.judge_out, a.out):
            raise ValueError("--out and --judge-out must be apart: agents read --out, and the judge directory is "
                             "theirs to never see")
        for flag, d in (("--out", a.out), ("--judge-out", a.judge_out)):
            if _inside(d, a.checkpoint):
                raise ValueError(f"{flag} {d} is inside the checkpoint directory")
        check_held_out_path(a.timed_prompts, a.out, a.judge_out, label="timed prompts file")
        texts = load_texts(a.timed_prompts)
        ckpt = a.checkpoint.resolve(strict=True)  # the tokenizer, the identity and vLLM all read this one path
        check_mounts(rec, ckpt)
        check_fits(ckpt, a.contexts, a.steps)
        # The identity comes first, so the run's last re-hash covers everything read after it, the
        # tokenizer included.
        identity = checkpoint_identity(ckpt)["sha256"]
        with hub_closed():
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=False, local_files_only=True)
        fixed = [list(tok(t, add_special_tokens=True)["input_ids"]) for t in FIXED]
        create_dir(a.out, 0o755)
        try:
            create_dir(a.judge_out, 0o700)
        except BaseException:
            a.out.rmdir()  # this invocation's empty --out, so the same path works on a retry
            raise
    except (RecipeError, TimedError, OracleError, OSError, ValueError) as e:
        return fail(e)
    s = speedbar.Settings(contexts=a.contexts, reps=a.reps, steps=a.steps, speed_bar=a.speed_bar,
                          retries=a.vllm_retries, recipe=rec, startup_timeout_s=a.startup_timeout,
                          idle_timeout_s=a.idle_timeout, overlap_retries=a.overlap_retries)
    diag: dict = {}
    try:
        try:
            bar, timed_text = speedbar.run(ckpt, s, tokenizer=tok, timed_texts=texts, fixed=fixed,
                                           logs=a.judge_out, diag=diag, run_id=speedbar.run_id(), identity=identity,
                                           profile_dir=a.out)
        except BaseException:
            try:
                speedbar.write_diagnostics(a.judge_out, diag)
            except OSError:
                pass
            raise
        speedbar.finish(a.out, a.judge_out, bar, timed_text, diag)
    except (speedbar.Stop, TimedError, GpuBusy, GpuQueryError, OSError, ValueError) as e:
        return fail(f"{e}; the judge directory has no manifest, or one whose speedbar.json was never published, "
                    "so nothing reads it")
    for c in bar["contexts"]:
        rate = (f"decode {c['decode_tok_s']:.2f} tok/s (information)" if c["decode_tok_s"] is not None
                else "decode rate not measured (no stream gave a decode window)")
        print(f"speedbar: vLLM ctx {c['ctx']}: {c['e2e_s']:.3f} s request to last timed token, {rate}")
    prof = bar.get("profile")
    if prof and "file" in prof:
        print(f"speedbar: kept a profile of vLLM's decode at context {prof['ctx']}: {a.out / prof['file']} "
              f"({prof['bytes']} bytes, sha256 {prof['sha256'][:16]})")
    if bar["kind"] == "failed":
        print(f"speedbar: no bar, and the run must stop before any agent starts: {bar['why']}", file=sys.stderr)
        return 3
    if bar["vllm"]["failure"]:
        print(f"speedbar: note: {bar['vllm']['failure']}", file=sys.stderr)
    print(f"speedbar ({bar['kind']}): " + {
        "vllm": "vLLM's times are the bar", "explicit": f"the bar is {bar.get('tok_s')} tok/s",
        "none": f"no comparable bar: {bar.get('why')}"}[bar["kind"]] + f"; timed tokens from {bar['tokens_source']}; "
          f"judge directory {a.judge_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
