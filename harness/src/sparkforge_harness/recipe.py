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
      "mounts": ["/host/dir:/container/dir[:ro]"],   (docker) further volumes, docker -v syntax; none
                                          may cover, sit inside or replace the checkpoint mount
      "docker_args": ["--ipc", "host"],   (docker) further `docker run` options, only those in
                                          `DOCKER_ARGS` (--ipc, --ulimit, --shm-size, --privileged)
      "nsys": "/opt/nvidia/nsight-systems/2025.3.2"   the host's Nsight Systems installation (the
                                          directory holding bin/nsys); without it no profile is kept
    }

The harness owns everything that decides what it measures and how it reaches the server, and a
recipe that sets any of it is refused (`OWNED_ARGS`; `docker run` options are an allow-list,
`DOCKER_ARGS`, so volumes, environment values and the rest can't come in through them): the server listens on
127.0.0.1 at a port the harness picks for each launch, serves a model name made for that launch,
decodes one sequence at a time with prefix caching off, and fits the longest bench context. It also
loads no generation config (`--generation-config vllm`): vLLM's default `auto` takes sampling
defaults such as a repetition penalty from the checkpoint's generation_config.json, which would make
the "greedy" decode depend on a file outside the checkpoint identity. With
docker the harness runs `docker run --rm --name <launch name> --network host --gpus all` itself,
mounts the checkpoint read-only at the same path (with the directory its symlinks point into, so a
Hugging Face cache snapshot resolves), and stops the container with `docker stop`.

With `nsys`, the speed bar starts vLLM once more under the profiler to keep a profile of its decode
(spec "vLLM profile kept"). The harness builds that command too (`NSYS_OPTIONS`): `<nsys>/bin/nsys
profile` around the same `vllm serve`, with CUDA and NVTX traces and CUDA-graph nodes, recording only
between vLLM's /start_profile and /stop_profile (`--capture-range=cudaProfilerApi`, with vLLM's
`--profiler-config {"profiler":"cuda"}`, which makes those two calls cudaProfilerStart and Stop), and
ending the server when the capture stops. With docker the installation is mounted read-only at
`NSYS_MOUNT` and the directory the report is written to read-write at its own path; the speed bar
makes that directory writable by any user, since an image may run as a user other than the caller. The timed
launches never run under a profiler: `--profiler-config` is the harness's own.

The checkpoint mount is the deepest directory holding the checkpoint and every symlink target in
it, read-only; an incidental symlink can widen it to an ancestor (accepted: read-only, and the image
is trusted configuration).

Everything else in `args` and `env` is the operator's measurement choice (a vLLM build needs its own
flags; Flash Next's recipe has about twenty), so it isn't policed: the bar records the recipe's
sha256, which attributes it. `args` reach vLLM's command line as written, so secrets belong in `env`,
which is passed by name. VLLM_API_KEY is the one variable refused, and dropped from the inherited
environment, because the harness talks to the server without a key.

Threat model (the harness README states it once): one account runs everything on the host, the
recipe is trusted operator configuration, and there is no local adversary. These checks catch an
operator's mistake, not an attack.
"""
from __future__ import annotations

import json
import os
import posixpath
import shutil
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

FORMAT = "sparkforge-vllm-recipe/1"
RUNNERS = ("host", "docker")
KEYS = {"format", "runner", "image", "vllm", "python", "args", "env", "mounts", "docker_args", "nsys"}

# `vllm serve` options the harness sets. vLLM's parser takes `_` for `-` in option names, so names
# are compared with underscores turned into dashes.
OWNED_ARGS = ("--host", "--port", "--uds", "--served-model-name", "--max-model-len", "--max-num-seqs",
              "--enable-prefix-caching", "--no-enable-prefix-caching", "--api-key", "--root-path", "--model",
              "--generation-config", "--override-generation-config", "--profiler-config")
# The `docker run` options a recipe may add, with how many values each takes. Anything else is
# refused: the harness sets the name, removal, network, GPUs and entrypoint, volumes come only from
# `mounts` and the checkpoint, and environment values only from `env` (by name, never on a command
# line). A new option needs a change here.
DOCKER_ARGS = {"--ipc": 1, "--ulimit": 1, "--shm-size": 1, "--privileged": 0}
# Where a docker recipe's Nsight Systems installation is mounted, read-only.
NSYS_MOUNT = "/opt/sparkforge-nsys"
# `nsys profile` options for the profiled launch, as run on spark-5 on 2026-12-03 (Nsight Systems
# 2025.3.2, sparkforge-probes runs/2026-12-03-SHA-969-llama-8b-bar-profile): vLLM's engine is a child
# process (--trace-fork-before-exec), the capture is what lies between cudaProfilerStart and Stop, and
# the server is shut down when it ends so the report is written without a second signal.
NSYS_OPTIONS = ("--trace=cuda,nvtx", "--cuda-graph-trace=node", "--trace-fork-before-exec=true",
                "--capture-range=cudaProfilerApi", "--capture-range-end=stop-shutdown", "--sample=none",
                "--cpuctxsw=none")
PROFILER_ARGS = ("--profiler-config", '{"profiler":"cuda"}')
# Environment the harness keeps from vLLM: it sends no API key, so a key would lock it out.
OWNED_ENV = {"VLLM_API_KEY"}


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
    nsys: str | None = None


def _strings(v, key: str, nonempty: bool = False) -> list[str]:
    if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v) or (nonempty and not v):
        raise RecipeError(f"recipe {key} must be a list of non-empty strings" + (", not empty" if nonempty else ""))
    return list(v)


def _owned(argv: list[str], owned: tuple[str, ...]) -> list[str]:
    """The owned option names `argv` sets; names only, since a value may be a credential."""
    out = []
    for a in argv:
        name = a.split("=", 1)[0]
        if name.startswith("--"):
            name = "--" + name[2:].replace("_", "-").split(".", 1)[0]  # --profiler-config.profiler sets it too
        if name in owned:
            out.append(name)
    return out


def _docker_args(argv: list[str]) -> None:
    """Refuses any `docker run` option outside `DOCKER_ARGS`; messages name options, never values."""
    i = 0
    while i < len(argv):
        name, eq, _ = argv[i].partition("=")
        if name not in DOCKER_ARGS:
            shown = name if name.startswith("--") else "a short or attached option" if name.startswith("-") else \
                "a bare word"
            raise RecipeError(f"recipe docker_args has {shown}, which isn't one a recipe may set (allowed: "
                              f"{sorted(DOCKER_ARGS)}); volumes go in mounts and environment in env")
        if DOCKER_ARGS[name] == 0:
            if eq:
                raise RecipeError(f"recipe docker_args {name} takes no value")
            i += 1
        elif eq:
            i += 1
        elif i + 1 < len(argv):
            i += 2
        else:
            raise RecipeError(f"recipe docker_args {name} needs a value")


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
    if OWNED_ENV & set(r.env):
        raise RecipeError(f"recipe env sets {sorted(OWNED_ENV & set(r.env))}; the harness talks to the server without "
                          "an API key")
    if r.runner == "docker":
        if not isinstance(doc.get("image"), str) or not doc["image"]:
            raise RecipeError("a docker recipe needs an image")
        r.image = doc["image"]
        client = sorted(k for k in r.env if k.startswith("DOCKER_"))
        if client:
            raise RecipeError(f"recipe env sets {client}; the docker client runs with the recipe's environment (it "
                              "passes values to the container by name), so these would redirect the host's docker")
    elif any(k in doc for k in ("image", "mounts", "docker_args")):
        raise RecipeError("image, mounts and docker_args are for runner \"docker\"")
    bad = _owned(r.args, OWNED_ARGS)
    if bad:
        raise RecipeError(f"recipe args set {bad}, which the harness sets itself (bind, port, served name, context "
                          "length, one sequence, prefix caching off, no generation config, and the profiler "
                          "only in the profiled launch)")
    _docker_args(r.docker_args)
    if "nsys" in doc:
        v = doc["nsys"]
        if not isinstance(v, str) or not v.startswith("/") or v != posixpath.normpath(v) or v.startswith("//") \
                or ":" in v:
            raise RecipeError("recipe nsys must be the absolute path of the host's Nsight Systems installation, "
                              "written plainly (no //, . or .., no colon)")
        r.nsys = v
    for m in r.mounts:
        parts = m.split(":")
        if (len(parts) not in (2, 3) or not all(p.startswith("/") and p == posixpath.normpath(p) for p in parts[:2])
                or parts[1].startswith("//") or parts[2:] not in ([], ["ro"], ["rw"])):
            raise RecipeError("recipe mounts take the form /host/path:/container/path[:ro|rw], both paths absolute "
                              "and written plainly (no //, . or ..)")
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


def _overlap(a: PurePosixPath, b: PurePosixPath) -> bool:
    return a == b or a in b.parents or b in a.parents


def check_mounts(r: Recipe, ckpt: Path, work: Path | None = None) -> None:
    """Refuses a recipe mount whose container path covers, sits inside or equals the checkpoint mount:
    it could put other weights under the path the harness verifies on the host. With `nsys`, the same
    goes for the mounts the profiled launch adds: the installation at `NSYS_MOUNT` and, when given,
    `work`, the directory the report is written to."""
    if r.runner != "docker":
        return
    root = PurePosixPath(checkpoint_mount(ckpt))
    own = [(root, "the checkpoint mount", "so the container could load other weights than the ones the harness "
                                          "verifies")]
    if r.nsys:
        own.append((PurePosixPath(NSYS_MOUNT), "the Nsight Systems mount", "which the profiled launch runs"))
        if work is not None:
            own.append((PurePosixPath(Path(work).resolve()), "the profile's directory",
                        "which the profiled launch writes its report to"))
        for a, what, _ in own[1:]:
            if _overlap(a, root):
                raise RecipeError(f"{what} {a} overlaps the checkpoint mount {root}")
    for m in r.mounts:
        dst = PurePosixPath(m.split(":")[1])  # parse() refused any spelling but the plain one
        for a, what, why in own:
            if _overlap(dst, a):
                raise RecipeError(f"recipe mount onto {dst} overlaps {what} {a}, {why}")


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


def serve_argv(r: Recipe, ckpt: Path, *, port: int, name: str, max_model_len: int,
               profile: Path | None = None) -> list[str]:
    """The command that runs vLLM in the foreground for one launch. With `profile` (the recipe must
    name `nsys`), vLLM runs under `nsys profile`, which writes `<profile>.nsys-rep`; `profile`'s
    directory must exist, and a docker launch mounts it read-write at its own path."""
    own = serve_args(ckpt, port=port, name=name, max_model_len=max_model_len) + r.args
    root = checkpoint_mount(ckpt)
    mounts = [f"{root}:{root}:ro"]
    entry = r.vllm
    if profile is not None:
        if not r.nsys:
            raise RecipeError("the recipe names no nsys installation, so there is no profiler to run vLLM under")
        work = Path(profile).resolve().parent
        if r.runner == "docker" and ":" in str(work):
            raise RecipeError(f"the profile's directory {work} has a colon in its path, which a docker mount "
                              "can't carry")
        nsys = (NSYS_MOUNT if r.runner == "docker" else r.nsys) + "/bin/nsys"
        entry = [nsys, "profile", "-o", str(work / Path(profile).name), *NSYS_OPTIONS, *r.vllm]
        own += PROFILER_ARGS
        mounts += [f"{r.nsys}:{NSYS_MOUNT}:ro", f"{work}:{work}"]
    if r.runner == "host":
        return [*entry, *own]
    return _docker(r, name, entry, own, mounts, "host")


def python_argv(r: Recipe, code: str, name: str | None = None) -> list[str]:
    """The command that runs `code` in the recipe's Python (the registry read), with no network; a
    docker run gets the container name `name`, so it can be removed."""
    if r.runner == "host":
        return [*r.python, "-c", code]
    return _docker(r, name, r.python, ["-c", code], [], "none")


def docker_exe(base: dict | None = None) -> str:
    """The host's docker client, found on this process's (or `base`'s) PATH, so a recipe PATH meant for
    the image can't change which program the harness runs."""
    path = (os.environ if base is None else base).get("PATH", os.defpath)
    return shutil.which("docker", path=path) or "docker"


def host_argv(r: Recipe, argv: list[str], base: dict | None = None) -> list[str]:
    """`argv` (from serve_argv or python_argv) with the docker client resolved by `docker_exe`."""
    return [docker_exe(base), *argv[1:]] if r.runner == "docker" else argv


def environment(r: Recipe, base: dict | None = None) -> dict[str, str]:
    """The environment for the recipe's commands: this process's (or `base`) without OWNED_ENV, plus
    the recipe's env."""
    inherited = {k: v for k, v in (os.environ if base is None else base).items() if k not in OWNED_ENV}
    return {**inherited, **r.env}
