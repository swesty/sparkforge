"""The vLLM recipe: how the speed bar starts vLLM (spec `model-onboarding`, "The speed bar is vLLM on
the same GPU when vLLM runs the model"). Standard library only.

A recipe is a JSON file the operator writes once per vLLM build. It says where vLLM runs and what
it needs, never how the harness talks to it:

    {
      "format": "sparkforge-vllm-recipe/1",
      "runner": "host" | "docker",
      "image": "<docker image>",          (docker only, required there)
      "vllm": ["vllm"],                   vLLM's command line program (default ["vllm"])
      "python": ["python3"],              a Python that imports the same vLLM (default ["python3"]),
                                          used to read its model registry
      "args": ["--gpu-memory-utilization", "0.5"],   further `vllm serve` arguments
      "env": {"NAME": "value"},           environment for vLLM (and the registry read)
      "mounts": ["/host/dir:/container/dir[:ro]"],   (docker) further volumes, docker -v syntax
      "docker_args": ["--ipc", "host"]    (docker) further `docker run` options
    }

The harness owns everything that decides what it measures and how it reaches the server, and a
recipe that sets any of it is refused (`OWNED_ARGS`, `OWNED_DOCKER_ARGS`): the server listens on
127.0.0.1 at a port the harness picks for each launch, serves a model name made for that launch,
decodes one sequence at a time with prefix caching off, and fits the longest bench context. It also
loads no generation config (`--generation-config vllm`): vLLM's default `auto` takes sampling
defaults such as a repetition penalty from the checkpoint's generation_config.json, which would make
the "greedy" decode depend on a file outside the checkpoint identity. With
docker the harness runs `docker run --rm --name <launch name> --network host --gpus all` itself,
mounts the checkpoint read-only at the same path (with the directory its symlinks point into, so a
Hugging Face cache snapshot resolves), and stops the container with `docker stop`.

Threat model (the harness README states it once): one account runs everything on the host, the
recipe is trusted operator configuration, and there is no local adversary. These checks catch an
operator's mistake, not an attack.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

FORMAT = "sparkforge-vllm-recipe/1"
RUNNERS = ("host", "docker")
KEYS = {"format", "runner", "image", "vllm", "python", "args", "env", "mounts", "docker_args"}

# `vllm serve` options the harness sets. vLLM's parser takes `_` for `-` in option names, so names
# are compared with underscores turned into dashes.
OWNED_ARGS = ("--host", "--port", "--uds", "--served-model-name", "--max-model-len", "--max-num-seqs",
              "--enable-prefix-caching", "--no-enable-prefix-caching", "--api-key", "--root-path", "--model",
              "--generation-config", "--override-generation-config")
OWNED_DOCKER_ARGS = ("--name", "--rm", "--network", "--net", "-p", "--publish", "-P", "--publish-all",
                     "--entrypoint", "-d", "--detach", "--gpus")


class RecipeError(ValueError):
    """The recipe can't be used."""


@dataclass
class Recipe:
    runner: str = "host"
    image: str | None = None
    vllm: list[str] = field(default_factory=lambda: ["vllm"])
    python: list[str] = field(default_factory=lambda: ["python3"])
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    mounts: list[str] = field(default_factory=list)
    docker_args: list[str] = field(default_factory=list)


def _strings(v, key: str, nonempty: bool = False) -> list[str]:
    if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v) or (nonempty and not v):
        raise RecipeError(f"recipe {key} must be a list of non-empty strings" + (", not empty" if nonempty else ""))
    return list(v)


def _owned(argv: list[str], owned: tuple[str, ...]) -> list[str]:
    out = []
    for a in argv:
        name = a.split("=", 1)[0]
        if name.startswith("--"):
            name = "--" + name[2:].replace("_", "-")
        if name in owned:
            out.append(a)
    return out


def parse(doc) -> Recipe:
    if not isinstance(doc, dict):
        raise RecipeError("a recipe is a JSON object")
    unknown = sorted(set(doc) - KEYS)
    if unknown:
        raise RecipeError(f"unknown recipe key(s) {unknown}; the keys are {sorted(KEYS)}")
    if doc.get("format") != FORMAT:
        raise RecipeError(f"recipe format must be {FORMAT!r}")
    r = Recipe(runner=doc.get("runner", "host"))
    if r.runner not in RUNNERS:
        raise RecipeError(f"recipe runner must be one of {RUNNERS}, not {r.runner!r}")
    for key in ("vllm", "python"):
        if key in doc:
            setattr(r, key, _strings(doc[key], key, nonempty=True))
    for key in ("args", "mounts", "docker_args"):
        if key in doc:
            setattr(r, key, _strings(doc[key], key))
    env = doc.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(k, str) and k and "=" not in k and isinstance(v, str)
                                            for k, v in env.items()):
        raise RecipeError("recipe env must map variable names to strings")
    r.env = dict(env)
    if r.runner == "docker":
        if not isinstance(doc.get("image"), str) or not doc["image"]:
            raise RecipeError("a docker recipe needs an image")
        r.image = doc["image"]
    elif any(k in doc for k in ("image", "mounts", "docker_args")):
        raise RecipeError("image, mounts and docker_args are for runner \"docker\"")
    bad = _owned(r.args, OWNED_ARGS)
    if bad:
        raise RecipeError(f"recipe args set {bad}, which the harness sets itself (bind, port, served name, context "
                          "length, one sequence, prefix caching off, no generation config)")
    bad = _owned(r.docker_args, OWNED_DOCKER_ARGS)
    if bad:
        raise RecipeError(f"recipe docker_args set {bad}, which the harness sets itself (container name and removal, "
                          "host network, GPUs, entrypoint)")
    return r


def load(path: Path | None) -> Recipe:
    """The recipe in `path`, or the default (vLLM on the host, as `vllm` and `python3`)."""
    if path is None:
        return Recipe()
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise RecipeError(f"can't read the recipe {path}: {e}") from e
    return parse(doc)


def checkpoint_mount(ckpt: Path) -> Path:
    """The directory to mount so the container sees `ckpt` and everything its symlinks point to at the
    same paths: the deepest common ancestor of `ckpt` and the targets of the files in it (a Hugging
    Face snapshot's shards point into ../../blobs)."""
    ckpt = Path(ckpt).resolve()
    paths = [str(ckpt)] + [str(p.resolve()) for p in ckpt.rglob("*") if p.is_symlink()]
    return Path(os.path.commonpath(paths))


def serve_args(ckpt: Path, *, port: int, name: str, max_model_len: int) -> list[str]:
    """The `vllm serve` arguments the harness owns, checkpoint first."""
    return ["serve", str(ckpt), "--host", "127.0.0.1", "--port", str(port), "--served-model-name", name,
            "--max-model-len", str(max_model_len), "--max-num-seqs", "1", "--no-enable-prefix-caching",
            "--generation-config", "vllm"]


def _docker(r: Recipe, name: str | None, entry: list[str], rest: list[str], mounts: list[str],
            network: str) -> list[str]:
    argv = ["docker", "run", "--rm"] + (["--name", name] if name else []) + ["--network", network, "--gpus", "all"]
    argv += r.docker_args
    for m in mounts + r.mounts:
        argv += ["-v", m]
    for k in r.env:
        argv += ["-e", k]  # the value comes from the docker client's environment, never the command line
    return argv + ["--entrypoint", entry[0], r.image, *entry[1:], *rest]


def serve_argv(r: Recipe, ckpt: Path, *, port: int, name: str, max_model_len: int) -> list[str]:
    """The command that runs vLLM in the foreground for one launch."""
    own = serve_args(ckpt, port=port, name=name, max_model_len=max_model_len) + r.args
    if r.runner == "host":
        return [*r.vllm, *own]
    root = checkpoint_mount(ckpt)
    return _docker(r, name, r.vllm, own, [f"{root}:{root}:ro"], "host")


def python_argv(r: Recipe, code: str) -> list[str]:
    """The command that runs `code` in the recipe's Python (the registry read), with no network."""
    if r.runner == "host":
        return [*r.python, "-c", code]
    return _docker(r, None, r.python, ["-c", code], [], "none")


def environment(r: Recipe, base: dict | None = None) -> dict[str, str]:
    """The environment for the recipe's commands: this process's (or `base`) plus the recipe's env."""
    return {**(os.environ if base is None else base), **r.env}
