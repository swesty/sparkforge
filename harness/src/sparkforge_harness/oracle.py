"""The oracle: before any agent starts, load the checkpoint in HF transformers and record, teacher
forced on the fixed and held-out prompt sets, the hidden state at every layer boundary and the final
logits, with a checksum manifest; then measure the reference's noise floor (spec
`model-onboarding`).

The fixed set goes to `out`, which agents can read but never change. The held-out set goes to
`judge_out`, which only the judge reads ("Held-out references are visible only to the judge"); the
two directories may not overlap, so mounting `out` in a sandbox exposes nothing held out.

out (agent-readable):
    prompts.json                     {"fixed": token ids per prompt} (what every engine is fed)
    reference/fixed/<n>.safetensors  input_ids, hidden.<i> (the state passed between layers at each layer
                                     boundary: embeddings = 0, then the output of each decoder-layer call in
                                     call order, so a layer the model runs several times per token gives a
                                     boundary per call), final_norm (the input to the output head, after
                                     the final norm), logits, in the dtype the model produced them
    floor/fixed/<n>.safetensors      the same prompts, run with a different attention implementation
                                     (`attention_runs`)
    floor.json                       the noise floor (see `floor`)
    manifest.json                    SHA-256 and size of every file above, model and library versions
judge_out (judge-only):
    prompts.json                     {"held_out": token ids per prompt}
    reference/held_out/<n>.safetensors
    timed.json                       (with --timed) the timed sequences the speed bar decided (see
                                     `timed`), copied as given
    timed/<ctx>-<rep>.safetensors    the reference at each timed sequence's positions ctx-1 to ctx+steps-1
                                     (the prefill's last position, then each timed step's): positions,
                                     token (the token the sequence has next there, which the judge forces),
                                     top1, logprob (log P of token) and top1_logprob, as float32 from one
                                     teacher-forced sdpa pass over prefix + consumed
    manifest.json                    the same, for this directory

A model with several residual streams (Qwen4's hyper-connections) records every stream side by side
at each boundary, `hidden.<i>` being [tokens, streams x hidden] with the embeddings repeated per stream
at boundary 0, and `final_norm` is then the streams' mixed state, the input to lm_head.

A checkpoint transformers maps to no causal LM class, only to a conditional-generation one (Inkling 2
Mini: a vision tower and a text model), loads through that class, and only its text path is run
(`model_loader`).

A ModelOpt checkpoint (`modelopt`) is read by the harness, not transformers: its layout is checked from
the safetensors headers before anything loads, a plain BF16 copy is written to a staging directory
beside `out`, the model is loaded from that copy, and the copy is removed once the model holds it.

With --timed, the timed sequences come from a speed bar run's judge directory, which must be sealed
(its manifest.json and every file it lists check out, `timed.read`) and for this checkpoint. Their
tokens are vLLM's when vLLM supplies the bar ("The bar and the candidates decode the same tokens"),
so the reference can only be computed once they are known.

The references are computed with the GPU otherwise idle ("The oracle measures with the GPU
otherwise idle", `gpu`): the oracle waits for any other GPU process to leave before it loads the
model, and if one appears while the references are computed they are discarded and computed again.
It never stops the other process. A reference computed on the CPU shares no GPU and skips this.

The held-out texts come from the judge's own file (`held_out_prompts`), which must lie outside the
repository checkout, the installed package and both output directories; they are never in the
package. The fixed manifest records the checkpoint's identity (`provenance`), which `speedbar`
checks against the server it measures.

Each directory is built in a temporary sibling and both are swapped in together only after the
whole run succeeds; if either swap fails, both previous bundles are put back. A process killed
between the swaps can't roll back, so it can leave the two directories from different runs (each
manifest carries the run id): `check_pair` refuses such a pair for any reader of both, and the next
oracle run's `recover` puts one run's pair back from the backups the swap leaves. A run holds an
exclusive lock on each destination's parent directory (`publication_lock`), so it can also remove the
staging a killed run left (`clear_staging`) without touching a live run's. A directory is
replaced only when it is empty or an oracle bundle of the same kind holding only directories and
exactly the regular files its manifest lists, so nothing the oracle didn't write (another file, a
symlink, a FIFO or socket) is deleted. Published modes are explicit: the fixed bundle is
world-readable (directories 0755, files 0644), the judge bundle owner-only (0700, 0600).
"""
from __future__ import annotations

import contextlib
import copy
import fcntl
import glob
import hashlib
import json
import os
import platform
import shutil
import stat
import sys
import tempfile
import threading
import uuid
from pathlib import Path

from . import floor as floor_mod
from . import gpu as gpu_mod
from . import modelopt
from . import timed as timed_mod
from .prompts import PromptError, load_held_out, tokenize_sets
from .files import NotRegular, read_regular
from .provenance import checkpoint_identity

FORMAT = "sparkforge-oracle/2"  # 2: floor.json gained per_layer_rel_rms
MODES = {"fixed": (0o755, 0o644), "held_out": (0o700, 0o600)}


# transformers 5.26 is the first release with `qwen4_moe`, the rehearsal model's architecture, and the
# version the lock pins (`from_pretrained(dtype=...)`, which the oracle also relies on, arrived in 4.56).
# pyproject.toml declares the same minimum; this check covers an interpreter given by
# $SPARKFORGE_PYTHON, which runs against whatever that host installed.
MIN_TRANSFORMERS = (5, 26)


class OracleError(Exception):
    """The oracle can't run on this checkpoint; the run stops before any agent starts."""


def check_transformers(version: str) -> None:
    parts = []
    for p in version.split(".")[:2]:
        digits = "".join(c for c in p if c.isdigit()) if p else ""
        parts.append(int(digits) if digits else 0)
    if tuple(parts) < MIN_TRANSFORMERS:
        raise OracleError(f"transformers {version} is older than the oracle's minimum "
                          f"{'.'.join(map(str, MIN_TRANSFORMERS))}; upgrade it in this interpreter's environment")


def check_checkpoint(ckpt: Path, allow_remote_code: bool) -> dict:
    """Refuses what the oracle won't load: weights that aren't safetensors, and modelling code
    shipped with the checkpoint (`auto_map`), which would run on the host. Returns config.json."""
    cfg_path = ckpt / "config.json"
    if not cfg_path.is_file():
        raise OracleError(f"{ckpt} has no config.json")
    cfg = json.loads(cfg_path.read_text())
    auto_map = cfg.get("auto_map") or (cfg.get("text_config") or {}).get("auto_map")
    if auto_map:
        if not allow_remote_code:
            raise OracleError(f"config.json has auto_map {sorted(auto_map)}: the model needs remote modelling code, "
                              "which the oracle refuses by default; allow it (harness.toml, or --allow-remote-code) "
                              "to run it in a container")
        raise OracleError("running remote modelling code in a container with no network or credentials is not "
                          "built yet, so a checkpoint with auto_map can't be onboarded")
    if not any(ckpt.glob("*.safetensors")):
        raise OracleError(f"{ckpt} has no .safetensors weights; the oracle loads safetensors only")
    return cfg


# Quantizers that expand a checkpoint's weights to the model's dtype on load when their `dequantize`
# loading attribute is set (transformers `get_loading_attributes`), leaving plain modules. Any other
# transformers quantizer replaces layers with its own kernels, some fetched from the Hugging Face Hub.
DEQUANTIZE_CONFIGS = {"fp8": "FineGrainedFP8Config", "mxfp4": "Mxfp4Config"}


def effective_quant_method(qc: dict) -> str | None:
    """The quantization method transformers resolves a checkpoint's `quantization_config` to, by its
    own rule (`AutoQuantizationConfig.from_dict` and `supports_quant_method`): a `load_in_4bit` or
    `load_in_8bit` flag means bitsandbytes whatever `quant_method` says, and otherwise `quant_method`
    is used as written. None if there is no method at all."""
    if qc.get("load_in_8bit", False) or qc.get("load_in_4bit", False):
        return "bitsandbytes_4bit" if qc.get("load_in_4bit", False) else "bitsandbytes_8bit"
    method = qc.get("quant_method")
    return method if isinstance(method, str) else None


def quantization_plan(cfg: dict, transformers) -> tuple[dict, dict | None]:
    """How the checkpoint's weights load, so the reference is computed by plain modules: the extra
    `from_pretrained` arguments, and what the manifest records (None for an unquantized checkpoint).
    Raises OracleError for any method other than one transformers dequantizes on load."""
    qc = cfg.get("quantization_config")
    if qc is None:
        return {}, None
    method = effective_quant_method(qc) if isinstance(qc, dict) else None
    if method is None:
        raise OracleError(f"config.json's quantization_config has no quant_method: {qc!r}")
    if method in DEQUANTIZE_CONFIGS:
        config_class = getattr(transformers, DEQUANTIZE_CONFIGS[method], None)
        try:
            override = config_class(dequantize=True)
        except TypeError as e:  # None, or a transformers release without the option
            raise OracleError(f"transformers {transformers.__version__} can't dequantize {method} checkpoints on load, "
                              "and the oracle loads only plain modules") from e
        return ({"quantization_config": override},
                {"quant_method": method, "weights": f"dequantized to bfloat16 by transformers' {method} quantizer"})
    # The registry transformers checks before it skips quantization for an unknown method.
    from transformers.quantizers.auto import AUTO_QUANTIZATION_CONFIG_MAPPING
    if method in AUTO_QUANTIZATION_CONFIG_MAPPING:
        raise OracleError(f"quant_method {method} loads through transformers' {method} quantizer, which can't "
                          f"dequantize on load and replaces layers with its own kernels; the oracle loads only plain "
                          f"modules (it can dequantize {', '.join(sorted(DEQUANTIZE_CONFIGS))})")
    # transformers would skip quantization and leave the tensors to the model's own weight conversion,
    # which nothing checks reads every scale: a checkpoint missing one would load its weights unscaled
    # with no error. The harness reads ModelOpt checkpoints itself instead, for the architectures whose
    # layout it checks (`modelopt.LAYOUTS`); `run` checks the layout before anything loads.
    if method == "modelopt" and cfg.get("model_type") in modelopt.LAYOUTS:
        return {}, {"quant_method": "modelopt"}
    known = (f"; the harness reads modelopt checkpoints itself only for {', '.join(sorted(modelopt.LAYOUTS))}, and "
             f"this one's model_type is {cfg.get('model_type')!r}") if method == "modelopt" else ""
    raise OracleError(f"quant_method {method} has no transformers quantizer, so only the model's own weight "
                      f"conversion could read its quantized tensors, and the oracle can't check that it reads every "
                      f"scale; it loads only formats transformers dequantizes "
                      f"({', '.join(sorted(DEQUANTIZE_CONFIGS))}){known}")


# safetensors dtypes that hold quantized values (8 bits or fewer, or integer codes), which load as
# nonsense if cast to the model's dtype without their scales.
QUANTIZED_STORAGE = {"F8_E4M3", "F8_E5M2", "F8_E8M0", "F6_E2M3", "F6_E3M2", "F4", "U8", "I8", "U4", "I4"}


def check_unquantized_storage(ckpt: Path) -> None:
    """A checkpoint that declares no quantization loads every tensor cast to the model's dtype, so
    one stored in a quantized format would load without its scales. Refuses it, naming the tensors
    (read from each safetensors header, not the data)."""
    found = []
    for f in sorted(ckpt.glob("*.safetensors")):
        with f.open("rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            header = json.loads(fh.read(n))
        found += [f"{k} ({v['dtype']})" for k, v in sorted(header.items())
                  if k != "__metadata__" and v.get("dtype") in QUANTIZED_STORAGE]
    if found:
        raise OracleError(f"{ckpt} declares no quantization_config but stores tensors in a quantized format, which "
                          f"would load without their scales: {', '.join(found[:8])}"
                          + (f" and {len(found) - 8} more" if len(found) > 8 else ""))


def approved_config(cfg: dict, transformers):
    """The model config built from the config.json the oracle checked and planned on, passed to the
    loader so it can't read a different declaration from the file (a quantizer swapped in after
    the plan was made would otherwise load)."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    model_type = cfg.get("model_type")
    if model_type not in CONFIG_MAPPING:
        raise OracleError(f"config.json's model_type {model_type!r} is not one transformers "
                          f"{transformers.__version__} knows")
    return CONFIG_MAPPING[model_type].from_dict(copy.deepcopy(cfg))


def check_load(ckpt: Path, info: dict) -> None:
    """Refuses a load whose model isn't the checkpoint's. transformers initializes a weight the
    checkpoint lacks (or has with another shape), so the reference would be random there; and it
    skips a checkpoint tensor that no module or weight conversion reads, such as the scales of a
    quantized format the architecture can't convert, so the weights next to it load unscaled."""
    problems = []
    uninitialized = sorted(str(k) for k in [*info.get("missing_keys", ()), *info.get("mismatched_keys", ())])
    if uninitialized:
        problems.append(f"weights missing or with a mismatched shape: {', '.join(uninitialized)}")
    unread = sorted(str(k) for k in info.get("unexpected_keys", ()))
    if unread:
        problems.append(f"checkpoint tensors that nothing read: {', '.join(unread)}")
    if problems:
        raise OracleError(f"loading {ckpt} left {'; and '.join(problems)}; so no reference is available")


# One guard at a time in a process: the environment and huggingface_hub's constant are process-wide,
# so a second run that entered while the first was inside would see the first restore Hub access.
_HUB_GUARD = threading.RLock()


@contextlib.contextmanager
def hub_closed():
    """Keeps every path to a Hugging Face Hub kernel shut while the oracle loads and runs the model:
    the Hub offline (huggingface_hub reads `constants.HF_HUB_OFFLINE` on each request, so no download
    starts), an empty `KERNELS_CACHE` (so no kernel downloaded earlier can load from disk), and
    `USE_HUB_KERNELS=NO` (so transformers' lazy kernel lookups don't try). Some quantizers ask for
    Hub kernels whatever `use_kernels` says; with this, those requests fail instead. Restored after.

    It also empties `TIKTOKEN_CACHE_DIR`. transformers reads a tiktoken vocabulary (Qwen4's
    `tiktoken.model`) through tiktoken, which otherwise keeps a copy of every file it reads under a key
    made from the file's path and, with no hash given, returns that copy the next time the path is
    read; a checkpoint replaced at the same path would be tokenized with the old vocabulary.

    Overlapping runs in one process take turns: a second waits until the first has restored
    everything, so no run is ever inside with Hub access back on.

    These settings are process-wide, so while a run is inside, any other Hugging Face Hub request in
    the same process is offline too. The oracle is meant to run as its own process, as the CLI
    (`python -m sparkforge_harness oracle`) does; don't call it from a process doing other Hub work."""
    import huggingface_hub.constants as hub
    names = ("HF_HUB_OFFLINE", "USE_HUB_KERNELS", "KERNELS_CACHE", "TIKTOKEN_CACHE_DIR")
    with _HUB_GUARD, tempfile.TemporaryDirectory(prefix="sparkforge-oracle-no-kernels-") as empty:
        saved_env, saved_offline = {k: os.environ.get(k) for k in names}, hub.HF_HUB_OFFLINE
        os.environ.update(HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", KERNELS_CACHE=empty, TIKTOKEN_CACHE_DIR="")
        hub.HF_HUB_OFFLINE = True
        try:
            yield
        finally:
            hub.HF_HUB_OFFLINE = saved_offline
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


@contextlib.contextmanager
def sequential_load():
    """Has transformers read each checkpoint tensor onto the device only when the parameter it belongs
    to is built (`HF_DEACTIVATE_ASYNC_LOAD=1`, restored after). By default transformers 5 hands every
    tensor to a 4-thread pool that reads it and copies it to the device ahead of the main thread,
    which builds the parameters one at a time, so the tensors read ahead wait in memory. On spark-5,
    loading a 2-layer cut of Qwen4-35B-A3B (5.06 GiB of parameters) with `pread_shards()`, available
    memory fell by at most 7.9 GiB this way against 9.1 GiB with the pool. A reference doesn't need a
    fast load. Process-wide, like `hub_closed()`, inside which it runs."""
    saved = os.environ.get("HF_DEACTIVATE_ASYNC_LOAD")
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("HF_DEACTIVATE_ASYNC_LOAD", None)
        else:
            os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = saved


@contextlib.contextmanager
def pread_shards():
    """Has transformers read the safetensors shards with safetensors' `pread` backend instead of
    `mmap` (restored after). transformers maps every shard privately and keeps them all open until
    the load ends. On a GB10, copying a tensor from such a mapping to the GPU leaves its pages as
    private (anonymous) copies, so the whole checkpoint is held a second time in the memory CPU and
    GPU share: two loads of Qwen4-35B-A3B's 70 GB that way were stopped by a memory guard at under
    2 GiB available. On spark-5's 2-layer cut of that model (5.06 GiB of parameters) the process's
    anonymous memory peaked at 5.5 GiB with `mmap` and 1.4 GiB with `pread`. transformers already
    reads with `pread` on Windows and Apple MPS. Process-wide; runs inside `hub_closed()`."""
    import transformers.modeling_utils as mu
    real = mu.safe_open

    def pread_open(*a, **k):
        k["backend"] = "pread"
        return real(*a, **k)
    mu.safe_open = pread_open
    try:
        yield
    finally:
        mu.safe_open = real


def load_tokenizer(ckpt: Path):
    """The checkpoint's tokenizer, built by transformers from the checkpoint's own files. Its code is
    never run: an `auto_map` in tokenizer_config.json (Qwen4 points one at `tokenization_qwen4.py`) is
    ignored with `trust_remote_code=False`, and a tiktoken vocabulary is converted by transformers
    itself. Call it inside `hub_closed()`, which also turns off tiktoken's file cache."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ckpt, trust_remote_code=False, local_files_only=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(out: Path, meta: dict) -> Path:
    """Checksums every file under `out` except the manifest itself, so a changed oracle file is
    detectable before the judge reads it."""
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json"
                   and p != out / STAGING_MARKER)
    manifest = {
        **meta,
        "files": {str(p.relative_to(out)): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in files},
    }
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path


def verify_manifest(out: Path) -> list[str]:
    """Paths whose content no longer matches the manifest, or that are missing or not regular files
    (a FIFO is never opened, since reading one would block)."""
    manifest = json.loads(read_regular(out / "manifest.json"))

    def matches(p: Path, want: str) -> bool:
        try:
            return hashlib.sha256(read_regular(p)).hexdigest() == want
        except OSError:
            return False
    return [rel for rel, rec in manifest["files"].items() if not matches(out / rel, rec["sha256"])]


def check_finite(tensors: dict, where: str) -> None:
    """A reference with NaN or inf can't be judged against, so it stops the oracle."""
    import numpy as np
    bad = [k for k, v in tensors.items() if k != "input_ids" and not np.isfinite(v).all()]
    if bad:
        raise OracleError(f"{where} has non-finite values in {', '.join(sorted(bad))}")


def decoder_layers(model):
    """The model's list of decoder blocks (`model.model.layers` for Llama, Qwen and most others)."""
    for get in (lambda m: m.model.layers, lambda m: m.get_decoder().layers):
        try:
            layers = get(model)
        except AttributeError:
            continue
        if len(layers):
            return layers
    raise OracleError(f"can't find the decoder layers of {type(model).__name__}, so the layer boundaries "
                      "can't be recorded")


def forward_dump(model, ids: list[int], path: Path) -> dict:
    """Runs one teacher-forced forward pass and writes its tensors in the dtype the model produced
    them (bf16 for a bf16 model, so nothing is rounded); returns them as float32 numpy arrays.

    `hidden.<i>` is the state passed between layers at boundary i: the embeddings for i = 0, then the
    output of the i-th decoder-layer call (the residual stream for most models; for a model with
    attention residuals such as Inkling 2 Mini, the partial block, which every later layer reads
    alongside earlier boundaries). A model that runs some layers several times per token (Inkling's
    layers 6 to 17, three passes) has a boundary per call, 49 for its 24 layers, and HF's
    `hidden_states` records one entry per call too. It gives exactly the boundaries except
    for its last entry, which Llama-family models take after the final RMSNorm, so the last call's
    raw output is captured with forward hooks instead, and HF's last entry is kept as `final_norm`."""
    import torch
    from safetensors.torch import save_file

    layers = decoder_layers(model)
    captured = {"calls": 0}

    def keep_output(module, args, output):
        captured["calls"] += 1
        captured["last"] = output[0] if isinstance(output, (tuple, list)) else output
    handles = [layer.register_forward_hook(keep_output) for layer in layers]
    try:
        with torch.no_grad():
            x = torch.tensor([ids], device=model.device)
            out = model(input_ids=x, output_hidden_states=True, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    states, calls = out.hidden_states, captured["calls"]
    if calls == 0 or len(states) != calls + 1:
        raise OracleError(f"{type(model).__name__} gave {len(states)} hidden states for {calls} calls of its "
                          f"{len(layers)} decoder layers, so its layer boundaries can't be matched up")
    tensors = {"input_ids": x[0].to(torch.int64).cpu().contiguous(), "logits": out.logits[0].cpu().contiguous()}
    for i, h in enumerate(states[:-1]):
        tensors[f"hidden.{i}"] = h[0].cpu().contiguous()
    tensors[f"hidden.{calls}"] = captured["last"][0].cpu().contiguous()
    tensors["final_norm"] = states[-1][0].cpu().contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))
    return {k: (v.numpy() if k == "input_ids" else v.float().numpy()) for k, v in tensors.items()}


FP32_EAGER = "sparkforge_eager_fp32"


def eager_fp32(module, query, key, value, attention_mask, *args, **kwargs):
    """The model's own eager attention (its module's `eager_attention_forward`) computed in float32:
    every floating-point input (query, key, value, mask, and terms such as Inkling's position bias
    and sinks) is upcast, so the scores, softmax and weighted sum are fp32, and the output is
    rounded back to the query's dtype once. The reference attention of a model with no SDPA attention
    (`attention_runs`)."""
    import torch
    own = getattr(sys.modules.get(type(module).__module__), "eager_attention_forward", None)
    if own is None:
        raise OracleError(f"{type(module).__name__}'s module has no eager_attention_forward to run in float32, so "
                          "a model without SDPA attention has no reference")

    def up(t):
        return t.float() if isinstance(t, torch.Tensor) and t.is_floating_point() else t
    out, weights = own(module, up(query), up(key), up(value), up(attention_mask), *map(up, args),
                       **{k: up(v) for k, v in kwargs.items()})
    return out.to(query.dtype), weights


def model_loader(config, transformers) -> tuple:
    """The auto class that builds the checkpoint's model, and the two attention implementations of
    the floor (`attention_runs`). A checkpoint transformers maps to no causal LM class but to an
    image-text-to-text one (Inkling 2 Mini) loads through that, and is run on input ids only."""
    for auto in (transformers.AutoModelForCausalLM, transformers.AutoModelForImageTextToText):
        try:
            cls = auto._model_mapping[type(config)]
        except KeyError:
            continue
        return auto, attention_runs(bool(getattr(cls, "_supports_sdpa", False)))
    raise OracleError(f"transformers {transformers.__version__} has no causal LM or image-text-to-text class for "
                      f"model_type {getattr(config, 'model_type', None)!r}, so no reference is available")


def attention_runs(sdpa: bool) -> tuple[str, str]:
    """The reference's attention and the floor's second run's, which differ only in rounding: SDPA
    against eager, or for a model with no SDPA attention (Inkling's per-token sinks), eager computed
    in float32 against eager. Either way the reference forms attention scores in fp32, as SDPA and
    the serving engines do, where transformers' eager rounds them to the model's dtype. On Llama 3.2
    1B, eager against float32 eager tracks SDPA against eager at every layer and passes an SDPA
    engine (sparkforge-probes `SHA-1023-inkling-oracle`)."""
    if sdpa:
        return ("sdpa", "eager")
    import transformers
    from transformers.masking_utils import AttentionMaskInterface, eager_mask
    transformers.AttentionInterface.register(FP32_EAGER, eager_fp32)
    # Eager's mask too: transformers builds no mask at all for a name it has no mask function for,
    # so the run would attend to later tokens.
    AttentionMaskInterface.register(FP32_EAGER, eager_mask)
    return (FP32_EAGER, "eager")


def set_attention(model, impl: str) -> None:
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(impl)
    else:
        model.config._attn_implementation = impl


def _inside(path: Path, root: Path) -> bool:
    path, root = path.resolve(), root.resolve()
    return path == root or root in path.parents


def checkout_roots() -> list[Path]:
    """Directories agents may be given that hold this package's source: the installed package and,
    when it runs from a source tree, the harness project and the repository checkout around it
    (the nearest ancestor with `.git`)."""
    pkg = Path(__file__).resolve().parent
    roots = [pkg]
    project = next((d for d in pkg.parents if (d / "pyproject.toml").is_file() and (d / "src" / pkg.name).is_dir()),
                   None)
    if project is not None:
        roots.append(project)
        repo = next((d for d in (project, *project.parents) if (d / ".git").exists()), None)
        if repo is not None:
            roots.append(repo)
    return roots


def check_held_out_path(path: Path, out: Path, judge_out: Path, label: str = "held-out prompts file") -> None:
    """The held-out file must stay where only the judge looks: not in a sparkforge checkout (this
    one, or any other with the harness source in it), the installed package, or either output
    directory."""
    if not path.is_file():
        raise OracleError(f"{label} {path} doesn't exist")
    for root in checkout_roots():
        if _inside(path, root):
            raise OracleError(f"{label} {path} is inside {root}, which ships with or holds the harness "
                              "source; keep it in judge-controlled storage outside the repository")
    for d in path.resolve().parents:
        if (d / "harness" / "src" / "sparkforge_harness").is_dir() or (d / "src" / "sparkforge_harness").is_dir():
            raise OracleError(f"{label} {path} is inside a sparkforge checkout ({d}); "
                              "keep it in judge-controlled storage outside the repository")
    for flag, d in (("--out", out), ("--judge-out", judge_out)):
        if _inside(path, d):
            raise OracleError(f"{label} {path} is inside {flag} ({d}), which the oracle replaces "
                              "and (for --out) agents can read")


def check_bundle(d: Path, kind: str) -> None:
    """`d` may be replaced only if it is missing, empty, or an oracle bundle of this kind whose live
    files are all listed in its manifest (files it lists that are gone are fine: the bundle is
    damaged and being rebuilt). Anything else would delete something the oracle didn't write."""
    if not d.exists():
        return
    if not d.is_dir() or d.is_symlink():
        raise OracleError(f"{d} exists and isn't a directory the oracle wrote, so it won't replace it")
    if not any(d.iterdir()):
        return
    try:
        manifest = json.loads(read_regular(d / "manifest.json"))
    except NotRegular:
        raise OracleError(f"{d}/manifest.json isn't a regular file (a symlink, FIFO or other special entry), so "
                          f"{d} isn't an oracle bundle and the oracle won't replace it")
    except (OSError, ValueError):
        raise OracleError(f"{d} isn't an oracle bundle (no readable manifest.json), so the oracle won't replace it")
    if (not isinstance(manifest, dict) or manifest.get("format") != FORMAT or manifest.get("set") != kind
            or not isinstance(manifest.get("files"), dict)):
        raise OracleError(f"{d}/manifest.json isn't a {FORMAT} manifest of the {kind} set, so the oracle won't "
                          "replace that directory")
    # The oracle writes only directories and regular files. Anything else (a symlink, a FIFO, a
    # socket, a device), listed or not, isn't the oracle's and would be deleted with the directory.
    entries = list(d.rglob("*"))
    special = sorted(str(p.relative_to(d)) for p in entries
                     if p.is_symlink() or not (stat.S_ISDIR(p.lstat().st_mode) or stat.S_ISREG(p.lstat().st_mode)))
    if special:
        raise OracleError(f"{d} holds entries that aren't regular files or directories ({', '.join(special)}), which "
                          "the oracle never writes; move them out before rerunning the oracle, which replaces the "
                          "whole directory")
    live = {str(p.relative_to(d)) for p in entries if stat.S_ISREG(p.lstat().st_mode) and p != d / "manifest.json"}
    extra = sorted(live - set(manifest["files"]))
    if extra:
        raise OracleError(f"{d} holds files its oracle manifest doesn't list ({', '.join(extra)}); move them out "
                          "before rerunning the oracle, which replaces the whole directory")


def _nearest_existing(p: Path) -> Path:
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def case_insensitive(d: Path) -> bool:
    """Whether names in directory `d` ignore case (macOS volumes usually do). Asked of the
    filesystem (`pathconf`) where it can answer, else probed with a temporary file; when neither
    works, assumed so, since the caller only refuses more on that answer."""
    name = os.pathconf_names.get("PC_CASE_SENSITIVE")
    if name is not None:
        try:
            return os.pathconf(d, name) == 0
        except OSError:
            pass
    try:
        fd, probe = tempfile.mkstemp(prefix=".oracle-case-probe-", dir=d)
    except OSError:
        return True
    try:
        os.close(fd)
        p = Path(probe)
        return (p.parent / p.name.swapcase()).exists()
    finally:
        os.unlink(probe)


def check_outputs(out: Path, judge_out: Path) -> None:
    """The two directories may not be the same or nest, since anything under `out` may be shown to
    agents; and each may replace only what `check_bundle` allows. On a filesystem that ignores case,
    `results/Oracle` and `results/oracle` are the same directory, so the comparison folds case there;
    two that already exist are also compared by inode."""
    a, b = out.resolve(), judge_out.resolve()
    if any(case_insensitive(_nearest_existing(p)) for p in (a, b)):
        a, b = Path(str(a).casefold()), Path(str(b).casefold())
    same = out.exists() and judge_out.exists() and os.path.samefile(out, judge_out)
    if same or a == b or a in b.parents or b in a.parents:
        raise OracleError(f"--judge-out ({judge_out}) must be outside --out ({out}) and not contain it: "
                          "agents can read --out, and held-out references must stay out of their reach")
    check_bundle(out, "fixed")
    check_bundle(judge_out, "held_out")


STAGING_MARKER = ".sparkforge-oracle-staging"
STAGING_MARKER_TEXT = "a sparkforge oracle run is building this directory\n"


def stage(dest: Path) -> Path:
    """A fresh temporary directory beside `dest`, so the final rename stays on one filesystem. It
    holds a marker file from creation until just before publication, which is what lets
    `clear_staging` tell a killed run's staging from a directory that only shares the name."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix=f".{dest.name}.tmp-", dir=dest.parent))
    (d / STAGING_MARKER).write_text(STAGING_MARKER_TEXT)
    return d


def is_staging(d: Path) -> bool:
    try:
        return read_regular(d / STAGING_MARKER).decode("utf-8", "replace") == STAGING_MARKER_TEXT
    except OSError:
        return False


def set_modes(root: Path, kind: str) -> None:
    dir_mode, file_mode = MODES[kind]
    for p in sorted(root.rglob("*")):
        p.chmod(dir_mode if p.is_dir() else file_mode)
    root.chmod(dir_mode)


def _move(src: Path, dst: Path) -> None:
    src.rename(dst)


def commit(pairs: list[tuple[Path, Path, str]]) -> list[str]:
    """Moves each staged bundle onto its destination as one unit. Every previous bundle is moved
    aside first and deleted only after all new ones are in place; if any move fails, the new
    bundles already placed are removed and every previous bundle goes back where it was. A backup
    is checked again just before it is deleted, since a file (a `speedbar.json` renamed in by a
    concurrent run) can land in the old bundle after the check at the start; such a backup is kept.
    Returns what it kept, for the caller to print."""
    for _, dest, kind in pairs:
        check_bundle(dest, kind)  # again: something may have been added during the run
    backups: list[tuple[Path, Path]] = []
    placed: list[Path] = []
    try:
        for staged, dest, _ in pairs:
            if dest.exists():
                aside = Path(tempfile.mkdtemp(prefix=f".{dest.name}.old-", dir=dest.parent))
                _move(dest, aside / "bundle")
                backups.append((dest, aside))
            _move(staged, dest)
            placed.append(dest)
    except BaseException as e:
        problems = []
        for dest in placed:
            try:
                shutil.rmtree(dest)
            except OSError as err:
                problems.append(f"remove new {dest}: {err}")
        for dest, aside in backups:
            try:
                (aside / "bundle").rename(dest)
                aside.rmdir()
            except OSError as err:
                problems.append(f"restore {dest} from {aside / 'bundle'}: {err}")
        if problems:
            raise OracleError("publishing failed and the previous bundles couldn't all be restored: "
                              + "; ".join(problems)) from e
        raise
    kept = []
    kinds = {dest: kind for _, dest, kind in pairs}
    for dest, aside in backups:
        try:
            check_bundle(aside / "bundle", kinds[dest])
        except OracleError as e:
            kept.append(f"kept the previous bundle of {dest} at {aside / 'bundle'}: {e}")
            continue
        try:
            shutil.rmtree(aside)
        except OSError as e:
            # Both new bundles are live, so this is cleanup, not a failed publication.
            kept.append(f"published, but couldn't remove the previous bundle of {dest} at {aside}: {e}")
    return kept


def bundle_run(d: Path, kind: str) -> str | None:
    """The run id of the oracle bundle of `kind` at `d`, or None when `d` isn't one. Bundles move by
    rename, so one with a manifest is whole."""
    if d.is_symlink() or not d.is_dir():
        return None
    try:
        m = json.loads(read_regular(d / "manifest.json"))
    except (OSError, ValueError):
        return None
    if (not isinstance(m, dict) or m.get("format") != FORMAT or m.get("set") != kind
            or not isinstance(m.get("run"), str) or not isinstance(m.get("files"), dict)):
        return None
    return m["run"]


def check_pair(out: Path, judge_out: Path) -> str:
    """The run id both published bundles share. A reader that uses both (the judge) calls this
    first: a pair from different runs, left by a publication that was killed part way, is refused
    until the next oracle run recovers it."""
    a, b = bundle_run(out, "fixed"), bundle_run(judge_out, "held_out")
    if a is None or b is None:
        raise OracleError(f"{out if a is None else judge_out} isn't a published oracle bundle; run the oracle")
    if a != b:
        raise OracleError(f"{out} (run {a}) and {judge_out} (run {b}) come from different oracle runs, as a killed "
                          "publication leaves them; rerun the oracle, which recovers or rebuilds the pair")
    return a


def _asides(dest: Path) -> list[Path]:
    """The backups `commit` makes beside `dest` (`.<name>.old-*`), oldest name first."""
    return sorted(p for p in dest.parent.glob(f".{glob.escape(dest.name)}.old-*") if p.is_dir() and not p.is_symlink())


@contextlib.contextmanager
def publication_lock(dests: list[Path]):
    """Holds an exclusive lock on each destination's parent directory (flock on the directory
    itself, so nothing is left behind) for a whole run. Two oracle runs therefore can't publish into
    the same directory at once, and staging names a run finds there belong to no live run. A second
    run fails at once rather than waiting."""
    held: list[tuple[int, Path]] = []
    try:
        for dest in sorted({d.resolve() for d in dests}, key=str):
            dest.parent.mkdir(parents=True, exist_ok=True)
            if any(os.path.samefile(parent, dest.parent) for _, parent in held):
                continue  # one lock per directory: a second flock from this process would conflict
            fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
            held.append((fd, dest.parent))
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise OracleError(f"another oracle run is publishing into {dest.parent}; wait for it to finish") from None
        yield
    finally:
        for fd, _ in held:
            os.close(fd)


def clear_staging(dests: list[Path]) -> list[str]:
    """Removes the staging directories a killed run left beside each destination (a crash or
    SIGKILL skips the cleanup in `run`), so retries don't pile up full sets of references until the
    disk fills. Only a `.<name>.tmp-*` directory holding the oracle's staging marker is removed; one
    that merely shares the name is left in place and reported. Call it only under
    `publication_lock`, which guarantees no live run owns them."""
    did = []
    for dest in dests:
        for p in sorted(dest.parent.glob(f".{glob.escape(dest.name)}.tmp-*")):
            if not p.is_dir() or p.is_symlink():
                continue
            if not is_staging(p):
                did.append(f"left {p} in place: it has no oracle staging marker, so it may not be the oracle's")
                continue
            try:
                shutil.rmtree(p)
            except OSError as e:
                did.append(f"couldn't remove {p}, staging left by an interrupted run: {e}")
                continue
            did.append(f"removed {p}, staging left by an interrupted run")
    return did


def recover(pairs: list[tuple[Path, str]]) -> list[str]:
    """Settles a publication that `commit` didn't finish because the process was killed (a crash or
    SIGKILL skips its rollback). `commit` moves each old bundle to a `.<name>.old-*/bundle` backup
    before putting the new one in place, so a killed run leaves backups, and maybe a pair from two
    runs. If the destinations already share a run, the backups are stale and are deleted. Otherwise
    the newest run that every destination can be given, from its current bundle or a backup, is put
    back in place. A backup that isn't an oracle bundle of the right kind is never touched. Returns
    what was done, for the caller to print."""
    did: list[str] = []
    sides = []
    for dest, kind in pairs:
        backups = []
        for aside in _asides(dest):
            if not any(aside.iterdir()):
                aside.rmdir()  # made by mkdtemp, killed before the rename into it
                continue
            run_id = bundle_run(aside / "bundle", kind)
            if run_id is not None and [p.name for p in aside.iterdir()] == ["bundle"]:
                backups.append((aside, run_id))
        sides.append((dest, kind, bundle_run(dest, kind), backups))
    if not any(backups for *_, backups in sides):
        return did
    current = {cur for _, _, cur, _ in sides}
    if len(current) == 1 and None not in current:
        target = current.pop()
    else:
        common = set.intersection(*({cur} | {r for _, r in backups} for _, _, cur, backups in sides)) - {None}
        if not common:
            return [f"a killed publication left backups beside {', '.join(str(d) for d, *_ in sides)} with no pair from "
                    "one run to restore; this run rebuilds both and leaves the backups in place"]
        # Prefer a run some destination already holds (the latest publication), else the newest backup.
        held = [cur for _, _, cur, _ in sides if cur in common]
        target = held[0] if held else max(common, key=lambda r: max(
            a.stat().st_mtime for _, _, _, b in sides for a, rr in b if rr == r))
    for dest, kind, cur, backups in sides:
        if cur != target:
            if dest.exists() or dest.is_symlink():
                if cur is None:
                    raise OracleError(f"recovering a killed publication would replace {dest}, which isn't an oracle "
                                      f"bundle of the {kind} set; move it out of the way")
                aside = Path(tempfile.mkdtemp(prefix=f".{dest.name}.old-", dir=dest.parent))
                _move(dest, aside / "bundle")
                backups.append((aside, cur))
            src = next(a for a, r in backups if r == target)
            _move(src / "bundle", dest)
            src.rmdir()
            backups = [(a, r) for a, r in backups if a != src]
            did.append(f"restored {dest} to run {target} from a killed publication")
        for aside, _ in backups:
            # A backup is deleted only if it still holds nothing but what its manifest lists (the
            # same rule as replacing a published bundle); one with anything added is kept.
            try:
                check_bundle(aside / "bundle", kind)
            except OracleError as e:
                did.append(f"kept the stale backup {aside}: {e}")
                continue
            try:
                shutil.rmtree(aside)
            except OSError as e:
                did.append(f"couldn't remove the stale backup {aside}: {e}")
                continue
            did.append(f"removed the stale backup {aside}")
    return did


def _uses_gpu(torch, device: str) -> bool:
    """Whether the reference runs on CUDA: then the GPU must be otherwise idle, and nvidia-smi must work
    to show it."""
    return device != "cpu" and torch.cuda.is_available()


def forward_timed(model, seq: dict, path: Path) -> dict:
    """The reference at a timed sequence's positions ctx-1 .. ctx+steps-1, from one teacher-forced
    pass over prefix + consumed. Row i is the prediction made at position ctx-1+i, which the
    sequence answers with consumed[i] (and the last row with `last`)."""
    import torch
    from safetensors.torch import save_file

    ids = seq["prefix"] + seq["consumed"]
    answer = seq["consumed"] + [seq["last"]]
    k = len(answer)
    with torch.no_grad():
        x = torch.tensor([ids], device=model.device)
        try:
            # Only the timed rows' logits: over a 32K prefix the full logits alone would be gigabytes.
            logits = model(input_ids=x, use_cache=False, logits_to_keep=k).logits[0]
        except TypeError:
            logits = model(input_ids=x, use_cache=False).logits[0]
        logits = logits[-k:].float()
        lp = torch.log_softmax(logits, dim=-1)
        token = torch.tensor(answer, device=lp.device)
        tensors = {
            "positions": torch.arange(seq["ctx"] - 1, seq["ctx"] - 1 + k, dtype=torch.int64),
            "token": token.to(torch.int64).cpu(),
            "top1": lp.argmax(dim=-1).to(torch.int64).cpu(),
            "logprob": lp.gather(-1, token[:, None])[:, 0].cpu(),
            "top1_logprob": lp.max(dim=-1).values.cpu(),
        }
    tensors = {name: v.contiguous() for name, v in tensors.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))
    return {name: v.numpy() for name, v in tensors.items()}


def _references(model, sets: dict, timed_doc: dict | None, so: Path, sj: Path, runs: tuple[str, str]) -> dict:
    """Every reference (attention `runs[0]`) and the floor (against `runs[1]`); returns the floor."""
    dirs = {"fixed": so, "held_out": sj}
    set_attention(model, runs[0])
    # Each reference is checked as soon as it is written. Only the fixed set's are kept, for the
    # floor comparison below; a held-out one is dropped at once, so memory doesn't grow with the
    # size of the judge's set (float32 logits over a 128K vocabulary are 0.5 MB per token).
    fixed_reference = []
    for name, prompts in sets.items():
        for n, ids in enumerate(prompts):
            r = forward_dump(model, ids, dirs[name] / "reference" / name / f"{n}.safetensors")
            check_finite(r, f"the {name} reference for prompt {n}")
            if name == "fixed":
                fixed_reference.append(r)
            del r
    for q in (timed_doc or {}).get("sequences", []):
        r = forward_timed(model, q, sj / "timed" / f"{q['ctx']}-{q['rep']}.safetensors")
        check_finite(r, f"the timed reference for context {q['ctx']} repeat {q['rep']}")
    set_attention(model, runs[1])
    other = [forward_dump(model, ids, so / "floor" / "fixed" / f"{n}.safetensors")
             for n, ids in enumerate(sets["fixed"])]
    for n, o in enumerate(other):
        check_finite(o, f"the floor run for fixed prompt {n}")
    return floor_mod.floor([floor_mod.compare(r, o) for r, o in zip(fixed_reference, other)])


IDLE_TIMEOUT_S = 600
IDLE_POLL_S = 5
OVERLAP_RETRIES = 3


def run(ckpt: Path, out: Path, judge_out: Path, held_out_prompts: Path, *, allow_remote_code: bool = False,
        max_tokens: int = 512, device: str = "auto", timed: Path | None = None) -> dict:
    """Records the reference and the floor for one checkpoint: the fixed set into `out`, the
    held-out set (texts from `held_out_prompts`) into `judge_out`. Returns `out`'s manifest. The
    floor's two runs differ only in the attention implementation (`attention_runs`). Nothing in
    either directory changes unless the whole run succeeds. With `timed` (a speed bar run's judge
    directory), the timed-position references go into `judge_out` too."""
    import torch
    import transformers

    check_transformers(transformers.__version__)
    cfg = check_checkpoint(ckpt, allow_remote_code)
    quant_kwargs, quantization = quantization_plan(cfg, transformers)
    layout = None
    if quantization is None:
        check_unquantized_storage(ckpt)
    elif quantization["quant_method"] == "modelopt":
        try:
            layout = modelopt.check_layout(ckpt, cfg)
        except modelopt.ModelOptError as e:
            raise OracleError(f"modelopt checkpoint {ckpt} refused before loading: {e}") from e
        quantization = layout.record()
    if timed is not None and (_inside(Path(timed), out) or Path(timed).resolve() == Path(out).resolve()):
        raise OracleError(f"--timed ({timed}) is inside --out, which agents can read; the timed sequences are "
                          "judge-only")
    check_outputs(out, judge_out)
    with publication_lock([out, judge_out]), hub_closed():
        for line in clear_staging([out, judge_out]) + recover([(judge_out, "held_out"), (out, "fixed")]):
            print(f"oracle: {line}", file=sys.stderr)
        try:
            return _run_locked(ckpt, out, judge_out, held_out_prompts, cfg, torch, transformers, max_tokens, device,
                               quant_kwargs, quantization, timed, layout)
        except (gpu_mod.GpuBusy, gpu_mod.GpuQueryError) as e:
            raise OracleError(f"{e}; nothing was published") from e


def _run_locked(ckpt: Path, out: Path, judge_out: Path, held_out_prompts: Path, cfg: dict, torch, transformers,
                max_tokens: int, device: str, quant_kwargs: dict, quantization: dict | None,
                timed: Path | None = None, layout: modelopt.Layout | None = None) -> dict:
    check_held_out_path(held_out_prompts, out, judge_out)
    try:
        held_out = load_held_out(held_out_prompts)
    except PromptError as e:
        raise OracleError(str(e)) from e
    # The identity is taken before anything is loaded and again before publishing. If the files
    # changed in between (the path switched to another checkpoint while the model held the first),
    # the references would carry the wrong identity, so the run publishes nothing.
    identity = checkpoint_identity(ckpt)
    timed_doc, timed_bytes, timed_manifest = None, None, None
    if timed is not None:
        try:
            timed_bytes, timed_doc, timed_manifest = timed_mod.read(Path(timed), identity["sha256"])
        except timed_mod.TimedError as e:
            raise OracleError(f"--timed: {e}") from e
    staged = {}
    try:
        so = staged["out"] = stage(out)
        sj = staged["judge"] = stage(judge_out)
        tok = load_tokenizer(ckpt)
        try:
            sets = tokenize_sets(tok, max_tokens, held_out)
        except PromptError as e:
            raise OracleError(str(e)) from e
        (so / "prompts.json").write_text(json.dumps({"fixed": sets["fixed"]}) + "\n")
        (sj / "prompts.json").write_text(json.dumps({"held_out": sets["held_out"]}) + "\n")
        if timed_doc is not None:
            try:
                # Agents can read the fixed prompts, so no timed prefix may share a cache block with one.
                timed_mod.check_distinct([(f"{q['ctx']}/{q['rep']}", q["prefix"]) for q in timed_doc["sequences"]],
                                         sets["fixed"])
            except timed_mod.TimedError as e:
                raise OracleError(str(e)) from e
            (sj / "timed.json").write_bytes(timed_bytes)
        gpu_on = _uses_gpu(torch, device)  # a CPU reference doesn't share the GPU, so it needs no idle GPU
        say = lambda m: print(f"oracle: {m}", file=sys.stderr)  # noqa: E731
        source, load_cfg = ckpt, cfg
        if layout is not None:
            # A plain BF16 copy beside --out, in a staging directory so a killed run's copy is removed
            # by the next run's clear_staging like any other staging.
            source = staged["dequantized"] = stage(out)
            say(f"dequantizing the modelopt checkpoint into {source} (about "
                f"{modelopt.output_bytes(layout) / 1e9:.1f} GB)")
            try:
                modelopt.dequantize_checkpoint(ckpt, layout, source, cfg)
            except modelopt.ModelOptError as e:
                raise OracleError(f"modelopt checkpoint {ckpt}: {e}; nothing was published") from e
            check_unquantized_storage(source)  # every quantized tensor was dequantized or kept out
            load_cfg = {k: v for k, v in cfg.items() if k != "quantization_config"}
        if gpu_on:
            gpu_mod.wait_idle({os.getpid()}, timeout_s=IDLE_TIMEOUT_S, poll_s=IDLE_POLL_S, say=say)
        try:
            # use_kernels=False: transformers 5 loads Hugging Face Hub kernels by default
            # (USE_HUB_KERNELS defaults to YES), swapping downloaded code into the model on CUDA, so
            # the reference would stop being plain transformers. local_files_only: the checkpoint is a
            # local directory, so the oracle never needs the network and fetches nothing. Quantizers that
            # ask for Hub kernels regardless fail inside hub_closed(); quant_kwargs dequantizes those
            # that can (quantization_plan).
            config = approved_config(load_cfg, transformers)
            auto, runs = model_loader(config, transformers)
            with sequential_load(), pread_shards(), \
                    modelopt.fp8_tables(layout) if layout is not None else contextlib.nullcontext():
                model, info = auto.from_pretrained(
                    source, config=config, dtype=torch.bfloat16, use_safetensors=True,
                    trust_remote_code=False, attn_implementation=runs[0], device_map=device, use_kernels=False,
                    local_files_only=True, output_loading_info=True, **quant_kwargs)
        except OracleError:
            raise
        except Exception as e:  # any loader failure means no reference
            raise OracleError(f"HF transformers couldn't load {source}, so no reference is available: "
                              f"{type(e).__name__}: {e}") from e
        check_load(ckpt, info)
        if layout is not None:
            try:
                modelopt.fill_tables(model, ckpt, layout)
            except modelopt.ModelOptError as e:
                raise OracleError(f"modelopt checkpoint {ckpt}: {e}; so no reference is available") from e
            # The model holds its weights now; free the disk early. Registered until the deletion
            # succeeds, so a failed one is retried by the cleanup below.
            shutil.rmtree(staged["dequantized"])
            del staged["dequantized"]
        model.eval()
        for _ in range(OVERLAP_RETRIES + 1):
            if gpu_on:
                gpu_mod.wait_idle({os.getpid()}, timeout_s=IDLE_TIMEOUT_S, poll_s=IDLE_POLL_S, say=say)
            failed = None
            with gpu_mod.Watch({os.getpid()}) if gpu_on else gpu_mod.Unwatched() as watch:
                if watch.clean:  # a process already listed at the start spoils the pass before it runs
                    try:
                        noise = _references(model, sets, timed_doc, so, sj, runs)
                    except torch.cuda.OutOfMemoryError as e:  # retried only if another process overlapped
                        failed = e
            if watch.clean:
                if failed is not None:
                    raise failed
                break
            say(f"discarded the references: {watch.why()}"
                + (f" (the pass ran out of GPU memory: {failed})" if failed is not None else "")
                + "; computing them again")
            failed = None
            if gpu_on:
                torch.cuda.empty_cache()
            for d in (so / "reference", so / "floor", sj / "reference", sj / "timed"):
                shutil.rmtree(d, ignore_errors=True)
        else:
            raise OracleError(f"every one of {OVERLAP_RETRIES + 1} reference runs was overlapped by another GPU process "
                              f"({watch.why()}); the oracle never stops another process, so free the GPU and rerun")
        (so / "floor.json").write_text(json.dumps({"runs": list(runs), **noise}, indent=2,
                                                  allow_nan=False) + "\n")
        if checkpoint_identity(ckpt) != identity:
            raise OracleError(f"{ckpt} changed during the run (its identity before loading differs from its identity "
                              "now), so the references can't be tied to one checkpoint; nothing was published")
        meta = {
            "format": FORMAT,
            "run": uuid.uuid4().hex,  # the same in both manifests, so a mismatched pair is detectable
            "checkpoint": str(ckpt),
            "checkpoint_identity": identity,
            "model_type": cfg.get("model_type"),
            "dtype": "bfloat16",
            "quantization": quantization,
            "max_tokens": max_tokens,
            "timed": None if timed_doc is None else {
                "source": timed_doc["source"], "steps": timed_doc["steps"],
                "sequences": [[q["ctx"], q["rep"]] for q in timed_doc["sequences"]],
                "sha256": hashlib.sha256(timed_bytes).hexdigest(), "speedbar_run": timed_manifest.get("run")},
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "host": platform.node(),
        }
        write_manifest(sj, {**meta, "set": "held_out"})
        write_manifest(so, {**meta, "set": "fixed"})
        set_modes(sj, "held_out")
        set_modes(so, "fixed")
        (sj / STAGING_MARKER).unlink()  # last of all: from here on they are bundles, not staging
        (so / STAGING_MARKER).unlink()
        for line in commit([(sj, judge_out, "held_out"), (so, out, "fixed")]):
            print(f"oracle: {line}", file=sys.stderr)
    finally:
        for d in staged.values():
            if d.exists():
                shutil.rmtree(d)
    return json.loads((out / "manifest.json").read_text())
