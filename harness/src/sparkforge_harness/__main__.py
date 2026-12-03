"""`sparkforge onboard <command>`: the harness's command line."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x]


def json_argv(s: str):
    """A JSON argv given inline, or as @<file> holding it, which keeps a launch template off this
    process's own command line."""
    if s.startswith("@"):
        try:
            s = Path(s[1:]).read_text()
        except OSError as e:
            raise argparse.ArgumentTypeError(f"can't read {s[1:]}: {e}") from e
    try:
        return json.loads(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"not JSON: {e}") from e


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="sparkforge onboard",
        description="Model-onboarding harness. Built so far: the speed bar (run first) and the oracle; "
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
    o.add_argument("--timed", type=Path, required=True,
                   help="speedbar's timed.json (in its --judge-out): the timed sequences whose positions get a "
                        "reference; run `speedbar` first")

    s = sub.add_parser("speedbar", help="decide the timed sequences and the speed bar (vLLM when its registry "
                                        "implements the model); runs before the oracle")
    s.add_argument("checkpoint", type=Path, help="Hugging Face checkpoint directory (safetensors)")
    s.add_argument("--out", type=Path, required=True, help="where to write speedbar.json (holds no token)")
    s.add_argument("--judge-out", type=Path, required=True,
                   help="judge-only directory for timed.json and vLLM's logs (made owner-only); not the oracle's "
                        "--judge-out, which the oracle replaces as a whole")
    s.add_argument("--timed-prompts", type=Path, required=True,
                   help="the judge's timed texts, a JSON array of strings, one per context and repeat, each at least "
                        "context + steps + 1 tokens; outside the repository like --held-out-prompts")
    s.add_argument("--contexts", type=ints, default=[4096, 32768])
    s.add_argument("--reps", type=int, default=3, help="timed sequences per context, each from its own text")
    s.add_argument("--steps", type=int, default=256, help="timed steps per sequence (at least 2; default 256)")
    s.add_argument("--speed-bar", help='"none", or a tok/s bar that holds whatever vLLM does; omit to use vLLM')
    s.add_argument("--vllm-retries", type=int, default=2,
                   help="further attempts after vLLM fails to start or measure (default 2)")
    s.add_argument("--vllm-python", type=json_argv, default=["python3"],
                   help='JSON argv of a Python that imports the vLLM the server runs and sees its filesystem (default '
                        '["python3"]); this and the two commands also take @<file> holding the JSON')
    s.add_argument("--vllm-command", type=json_argv, help="JSON argv template that starts vLLM in the foreground; "
                   "placeholders {checkpoint} {port} {served_name} {max_model_len}, and it must pass {served_name} "
                   "to vLLM, a name made for each launch (default: vllm serve, one sequence, prefix caching off)")
    s.add_argument("--vllm-profile-command", type=json_argv,
                   help="the same, under a profiler writing to {profile} (default: nsys profile around the default "
                        "command; required with --vllm-command unless --no-profile, so the profile is of the "
                        "server that was measured)")
    s.add_argument("--no-profile", action="store_true", help="keep no profile of vLLM's decode")
    s.add_argument("--profile-out", type=Path, help="where the profile goes, without extension "
                   "(default: beside --out, named <out stem>-vllm-decode)")
    s.add_argument("--vllm-port", type=int, default=0,
                   help="the port for the server; by default each launch takes a new free one, so no forwarding route set up before it reaches the server")
    s.add_argument("--vllm-served-name", default="sparkforge-speedbar",
                   help="the start of the model name each launch serves; {served_name} is this plus a suffix made "
                        "for that launch, which /v1/models must list (default sparkforge-speedbar)")
    s.add_argument("--vllm-root", help="the checkpoint path the server reports when it sees the checkpoint at "
                   "another path (inside a container)")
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
        if not a.contexts or min(a.contexts) < 1:
            s.error("--contexts must be positive")
        for flag, v in (("--vllm-python", a.vllm_python), ("--vllm-command", a.vllm_command),
                        ("--vllm-profile-command", a.vllm_profile_command)):
            if v is not None and (not isinstance(v, list) or not v or not all(isinstance(x, str) for x in v)):
                s.error(f"{flag} must be a JSON array of strings")
            from .vllm_server import secret_args
            if v is not None and secret_args(v):  # named, never echoed
                s.error(f"{flag} carries a credential on its command line, which other processes on the host can "
                        "read; pass it through the environment instead (docker: -e NAME without a value)")
        if a.out.resolve() == a.judge_out.resolve() or a.judge_out.resolve() in a.out.resolve().parents:
            s.error("--out must be outside --judge-out: speedbar.json is for agents, and inside the judge directory "
                    "it could take the place of timed.json or its publication files")
        if a.vllm_command is not None and a.vllm_profile_command is None and not a.no_profile:
            s.error("--vllm-command needs --vllm-profile-command (the same server under a profiler) or --no-profile; "
                    "the default profile command would profile the default server, not the one measured")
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
              f"worst layer error {max(floor['per_layer_error']):.3e}")
        return 0
    if a.cmd == "speedbar":
        from .speedbar import Terminated, stop_on_signals
        try:
            # SIGTERM or SIGHUP (a timeout, a closed terminal) unwinds like Ctrl-C, so the server this
            # run started is stopped and reaped rather than left holding the GPU and the port.
            with stop_on_signals():
                return speedbar_main(a)
        except Terminated as e:
            print(f"speedbar: stopped by signal {e.signum}; the vLLM server it started was stopped", file=sys.stderr)
            return 128 + e.signum
    return 1


def ckpt_dir_holds(checkpoint, out) -> bool:
    """Whether `out` (through any link) lies inside the checkpoint directory."""
    root = Path(checkpoint).resolve()
    target = Path(out).resolve()
    return target == root or root in target.parents


def speedbar_main(a) -> int:
    """Exit 0 with a bar decided (vLLM, explicit or none); 3 when vLLM should have supplied the bar
    and couldn't, so the run stops before any agent starts; 2 when the inputs or the GPU stop it."""
    from . import speedbar
    from .gpu import GpuBusy, GpuQueryError
    from .oracle import OracleError, check_judge_input, hub_closed
    from .prompts import FIXED
    from .timed import TimedError, load_texts
    from .vllm_server import DEFAULT_COMMAND, DEFAULT_PROFILE_COMMAND

    s = speedbar.Settings(
        contexts=a.contexts, reps=a.reps, steps=a.steps, speed_bar=a.speed_bar, retries=a.vllm_retries,
        python=a.vllm_python, command=a.vllm_command or list(DEFAULT_COMMAND),
        profile_command=None if a.no_profile else (a.vllm_profile_command or list(DEFAULT_PROFILE_COMMAND)),
        port=a.vllm_port, served_name=a.vllm_served_name, served_root=a.vllm_root, startup_timeout_s=a.startup_timeout, idle_timeout_s=a.idle_timeout, overlap_retries=a.overlap_retries)
    profile = None if a.no_profile else (a.profile_out or a.out.with_name(a.out.stem + "-vllm-decode"))
    try:
        check_judge_input(a.timed_prompts, "timed prompts file", [("--judge-out", a.judge_out), ("--out", a.out)])
        speedbar.check_judge_owner(a.out, a.judge_out)  # before the run, which publish checks again
        if ckpt_dir_holds(a.checkpoint, a.out):
            raise OSError(f"--out {a.out} is inside the checkpoint directory; speedbar.json mustn't replace a file "
                          "the checkpoint is made of")
        speedbar.check_replaceable_summary(a.out)  # likewise
        texts = load_texts(a.timed_prompts)
        ckpt = a.checkpoint.resolve(strict=True)  # the tokenizer, the identity and vLLM all read this one path
        with hub_closed():
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=False, local_files_only=True)
        fixed = [list(tok(t, add_special_tokens=True)["input_ids"]) for t in FIXED]
        bar, timed_text = speedbar.run(ckpt, s, tokenizer=tok, timed_texts=texts, fixed=fixed, judge_out=a.judge_out,
                                       profile=profile)
    except (speedbar.Stop, TimedError, OracleError, GpuBusy, GpuQueryError, OSError, ValueError) as e:
        print(f"speedbar: {e}", file=sys.stderr)
        return 2
    try:
        speedbar.publish(a.out, a.judge_out, bar, timed_text)
    except OSError as e:
        print(f"speedbar: {e}", file=sys.stderr)
        return 2
    for c in bar["contexts"]:
        print(f"speedbar: vLLM ctx {c['ctx']}: {c['e2e_s']:.3f} s request to last timed token, "
              f"decode {c['decode_tok_s']:.2f} tok/s (information)")
    if bar["kind"] == "failed":
        print(f"speedbar: no bar, and the run must stop before any agent starts: {bar['why']}", file=sys.stderr)
        return 3
    if bar["vllm"]["failure"]:
        print(f"speedbar: note: {bar['vllm']['failure']}", file=sys.stderr)
    print(f"speedbar ({bar['kind']}): " + {
        "vllm": "vLLM's times are the bar", "explicit": f"the bar is {bar.get('tok_s')} tok/s",
        "none": f"no comparable bar: {bar.get('why')}"}[bar["kind"]] + f"; timed tokens from {bar['tokens_source']}")
    prof = bar.get("profile")
    if prof and "error" in prof:
        print(f"speedbar: no profile of vLLM's decode was kept: {prof['error']}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
