"""ModelOpt checkpoints the oracle can load (spec `model-onboarding`, "Quantized checkpoints load
through plain modules").

transformers has no quantizer for `quant_method: modelopt`. It skips quantization and leaves the
tensors to the model's own weight conversion, which for most architectures reads none of the scales:
an FP8 weight is then cast to BF16 unscaled, with nothing missing or mismatched to notice. So the
harness reads ModelOpt checkpoints itself, and only for architectures whose layout it checks
(`LAYOUTS`):

1. `check_layout` reads every safetensors header (no tensor data) and refuses the checkpoint, naming
   the tensor, unless every quantized layer `quantization_config.quantized_layers` declares has
   exactly the tensors its format needs, and nothing outside those layers is stored in a quantized
   dtype or looks like a scale.
2. `dequantize_checkpoint` writes a plain BF16 copy of the checkpoint (every quantized layer
   dequantized, every scale consumed, every other tensor copied unchanged), which transformers then
   loads like any unquantized checkpoint; `check_load` still checks that load.
3. An FP8 embedding table (Qwen4's n-gram table, 20.5B entries) stays FP8: `fp8_tables` puts an
   `Fp8Table` in its place while the model is built, and `fill_tables` copies it from the original
   checkpoint. A lookup dequantizes only the rows it gathers, with the same arithmetic as
   dequantizing the whole table, so the values are exactly those of the BF16 table; dequantized,
   the table alone would take 41 GB of a GB10's 128 GB.

Formats, as ModelOpt writes them (each dequantized value is the exact product rounded once to
float32, then to bfloat16):

- NVFP4: `weight` U8 [out, in/2], two E2M1 codes per byte (the first in the low nibble);
  `weight_scale` F8_E4M3 [out, in/16], one per 16 values; `weight_scale_2` F32 scalar, global.
  value = e2m1 * weight_scale * weight_scale_2. `input_scale` (F32 scalar) quantizes activations at
  inference, which a BF16 reference doesn't do: it must be present, and is not applied.
- MXFP8: `weight` F8_E4M3 [out, in]; `weight_scale` E8M0 (stored as U8) [out, in/32].
  value = e4m3 * 2^(e8m0 - 127).
- FP8, per tensor: `shard_<i>.weight` F8_E4M3 [rows_i, dim] for i = 0..n-1, concatenated in index
  order; `weight_scale` [1]. value = e4m3 * weight_scale.

Inkling 2 Mini declares its layout in `hf_quant_config.json` (`quant_method: inkling2`), not in
`quantized_layers`: parameter groups that list every weight, each with its format. Its experts are
stacked per layer, `w13_weight` [experts, out, ...] and `w2_weight`. NVFP4 ones carry `_scale` (E4M3,
one per 16) and an outer scale per expert, `_amax` [experts] / `_outer_scale_denominator` [1],
rounded once to float32; MXFP8 ones carry `_scale` (E8M0 as U8, one per 32). The arithmetic is
that of transformers' own conversion (`Inkling2LoopDequantizeExperts`), except that transformers
5.26.0 casts `_amax` to bfloat16 before the conversion sees it; the harness keeps it float32, as
stored and as vLLM and SGLang use it. That conversion reads whatever scales it finds: without
`_amax` it decodes NVFP4 codes as MXFP8, and with no scale at all it casts.

`k_scale` and `v_scale` on the attention projections quantize the KV cache at inference
(`kv_cache_scheme`); like `input_scale` they must be present where declared and are not applied.
"""
from __future__ import annotations

import contextlib
import importlib
import json
import math
import re
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path

# safetensors dtypes that hold quantized values or codes (the oracle's own list, repeated here so
# this module stands alone; oracle.QUANTIZED_STORAGE must stay equal, which a test checks).
QUANTIZED_STORAGE = {"F8_E4M3", "F8_E5M2", "F8_E8M0", "F6_E2M3", "F6_E3M2", "F4", "U8", "I8", "U4", "I4"}
# Tensor names that hold a scale. A scale outside a checked layer means some weight would load
# without it, so one is refused wherever it appears.
SCALE_NAME = re.compile(r"(^|\.)(weight_scale|weight_scale_2|weight_scale_inv|input_scale|k_scale|v_scale|"
                        r"pre_quant_scale|\w*_amax)$")
SCALAR_SHAPES = ([], [1])
INDEX = "model.safetensors.index.json"
# safetensors' own limit on a header's length: a longer declared length is a damaged file, and
# reading it would pull tensor data into memory before the JSON parse failed.
MAX_HEADER_BYTES = 100_000_000
DTYPE_BYTES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
               "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1}
# Where qwen4_moe keeps its n-gram tables: exactly this path, one per PLE layer.
TABLE_PATH = re.compile(r"model\.language_model\.layers\.(0|[1-9][0-9]*)\.ple\.ple_embedding\.ngram_embedding")
CHUNK_BYTES = 1 << 30  # the BF16 copy is written in files of about this size, so no file is held whole


class ModelOptError(Exception):
    """The checkpoint isn't one the harness can load with every scale read; nothing was loaded."""


@dataclass(frozen=True)
class Linear:
    """One quantized linear layer: its weight and every scale tensor, by role."""
    name: str          # checkpoint module path, e.g. model.language_model.layers.0.linear_attn.out_proj
    algo: str          # NVFP4 or MXFP8
    group: int         # values per block scale
    weight: str
    scales: dict       # role -> tensor name; roles: block, global (NVFP4)
    unapplied: dict    # role -> tensor name; roles: input, k_cache, v_cache


@dataclass(frozen=True)
class Table:
    """One per-tensor FP8 embedding table stored as row shards, kept FP8 when loaded."""
    name: str          # checkpoint module path, e.g. model.language_model.layers.1.ple.ple_embedding.ngram_embedding
    shards: tuple      # tensor names in concatenation order
    scale: str
    rows: int
    dim: int


@dataclass
class Layout:
    model_type: str
    linears: list = field(default_factory=list)
    tables: list = field(default_factory=list)
    files: dict = field(default_factory=dict)    # tensor -> safetensors file name
    header: dict = field(default_factory=dict)   # tensor -> {"dtype", "shape", ...}
    activations: dict = field(default_factory=dict)  # group -> the activation quantization it declares

    def consumed(self) -> set:
        """Every checkpoint tensor the quantized layers account for."""
        names = set()
        for lin in self.linears:
            names |= {lin.weight, *lin.scales.values(), *lin.unapplied.values()}
        for t in self.tables:
            names |= {*t.shards, t.scale}
        return names

    def record(self) -> dict:
        """What the manifest says about how the weights loaded."""
        count = lambda algo: sum(1 for lin in self.linears if lin.algo == algo)  # noqa: E731
        unapplied = {}
        for lin in self.linears:
            for role in lin.unapplied:
                unapplied[role] = unapplied.get(role, 0) + 1
        declared = {"activations_declared": {
            "by_group": self.activations, "applied": False,
            "why": "the reference computes activations in bfloat16; it doesn't apply the quantization the checkpoint "
                   "declares for them"}} if self.activations else {}
        return {
            **declared,
            "quant_method": "modelopt",
            "weights": ("dequantized to bfloat16 by the harness's ModelOpt reader; FP8 embedding tables kept in FP8 "
                        "and dequantized row by row on lookup, which gives the same values"),
            "layers": {"NVFP4": count("NVFP4"), "MXFP8": count("MXFP8"), "FP8 tables": len(self.tables)},
            "tables": {t.name: {"rows": t.rows, "dim": t.dim, "shards": len(t.shards)} for t in self.tables},
            "scales_not_applied": {
                "counts": unapplied,
                "why": "input and KV-cache scales quantize activations and the KV cache at inference; a BF16 "
                       "reference quantizes neither",
            },
        }


def checkpoint_files(ckpt: Path) -> tuple[list, dict | None]:
    """The safetensors files transformers loads, and the index's weight map: the files the index
    names when there is one, else `model.safetensors`. Another safetensors file in the directory
    (a backup, a leftover from an interrupted update) is never loaded, so it is never read here."""
    index = ckpt / INDEX
    if not index.is_file():
        if (ckpt / "model.safetensors").is_file():
            return ["model.safetensors"], None
        raise ModelOptError(f"{ckpt} has neither {INDEX} nor model.safetensors")
    try:
        weight_map = json.loads(index.read_text())["weight_map"]
    except (ValueError, KeyError, TypeError) as e:
        raise ModelOptError(f"{INDEX} has no readable weight_map ({type(e).__name__}: {e})") from e
    if not isinstance(weight_map, dict) or not weight_map or not all(
            isinstance(f, str) and f and Path(f).name == f for f in weight_map.values()):
        raise ModelOptError(f"{INDEX}'s weight_map must map each tensor to a file name in {ckpt}")
    for f in set(weight_map.values()):
        if not (ckpt / f).is_file():
            raise ModelOptError(f"{INDEX} puts tensors in {f}, which isn't in {ckpt}")
    return sorted(set(weight_map.values())), weight_map


def _read_header(path: Path) -> dict:
    """One file's header, refused unless it fits the file and every tensor's data lies inside the
    file with the size its dtype and shape give: a tensor the conversion never opens (an input or
    KV-cache scale) is otherwise never checked by safetensors itself."""
    size = path.stat().st_size
    with path.open("rb") as fh:
        raw = fh.read(8)
        n = int.from_bytes(raw, "little") if len(raw) == 8 else None
        if n is None or n > MAX_HEADER_BYTES or 8 + n > size:
            raise ModelOptError(f"{path.name} declares a header of {n} bytes in a file of {size} bytes (safetensors "
                                f"allows at most {MAX_HEADER_BYTES}), so it is damaged")
        try:
            h = json.loads(fh.read(n))
        except ValueError as e:
            raise ModelOptError(f"{path.name}'s header isn't JSON ({e})") from e
    if not isinstance(h, dict):
        raise ModelOptError(f"{path.name}'s header isn't a JSON object")
    data = size - 8 - n
    for k, v in h.items():
        if k == "__metadata__":
            continue
        offsets, shape = (v.get("data_offsets"), v.get("shape")) if isinstance(v, dict) else (None, None)
        if not (isinstance(offsets, list) and len(offsets) == 2 and all(isinstance(x, int) for x in offsets)
                and isinstance(shape, list) and all(isinstance(x, int) and x >= 0 for x in shape)):
            raise ModelOptError(f"{k} in {path.name} has no valid shape and data_offsets")
        begin, end = offsets
        if not 0 <= begin <= end <= data:
            raise ModelOptError(f"{k}'s data (bytes {begin} to {end}) runs past the {data} bytes of data in "
                                f"{path.name}, so the file is truncated or damaged")
        width = DTYPE_BYTES.get(v.get("dtype"))
        if width is not None and end - begin != math.prod(shape) * width:
            raise ModelOptError(f"{k} in {path.name} is {v['dtype']} {shape}, {math.prod(shape) * width} bytes, but its "
                                f"data spans {end - begin}")
    return h


def read_headers(ckpt: Path) -> tuple[dict, dict]:
    """Every tensor's header entry and file across the files transformers loads (`checkpoint_files`),
    read without the data. Refuses a damaged file (`_read_header`), a tensor stored in two files
    (which copy loads would be up to the loader), and any disagreement between the index and the
    files: a tensor the index puts in a file that doesn't hold it, or one a file holds that the index
    puts elsewhere or doesn't list."""
    names, weight_map = checkpoint_files(ckpt)
    header, files = {}, {}
    for name in names:
        for k, v in _read_header(ckpt / name).items():
            if k == "__metadata__":
                continue
            if k in files:
                raise ModelOptError(f"{k} is stored in both {files[k]} and {name}")
            if weight_map is not None and weight_map.get(k) != name:
                raise ModelOptError(f"{k} is stored in {name}, but {INDEX} "
                                    + (f"puts it in {weight_map[k]}" if k in weight_map else "doesn't list it"))
            header[k], files[k] = v, name
    if weight_map is not None:
        missing = sorted(k for k in weight_map if k not in files)
        if missing:
            raise ModelOptError(f"{INDEX} puts tensors in files that don't hold them: "
                                + _names([f"{k} ({weight_map[k]})" for k in missing]))
    return header, files


def _names(names: list[str]) -> str:
    shown = ", ".join(names[:8])
    return shown + (f" and {len(names) - 8} more" if len(names) > 8 else "")


def _need(header: dict, name: str, layer: str, role: str, dtypes: set, shape=None) -> dict:
    v = header.get(name)
    if v is None:
        raise ModelOptError(f"{layer} has no {role} ({name}), so its weights would load without it")
    if v["dtype"] not in dtypes:
        raise ModelOptError(f"{name} ({role} of {layer}) is {v['dtype']}, not {' or '.join(sorted(dtypes))}")
    if shape is not None and v["shape"] not in (shape if shape is SCALAR_SHAPES else [shape]):
        raise ModelOptError(f"{name} ({role} of {layer}) has shape {v['shape']}, not "
                            f"{'a scalar' if shape is SCALAR_SHAPES else shape}")
    return v


def _nvfp4(header: dict, name: str, group: int, kv: bool) -> Linear:
    w = _need(header, f"{name}.weight", name, "NVFP4 weight", {"U8"})
    if len(w["shape"]) != 2:
        raise ModelOptError(f"{name}.weight has shape {w['shape']}, not [out, in/2]")
    out, packed = w["shape"]
    if (2 * packed) % group:
        raise ModelOptError(f"{name}.weight holds {2 * packed} values per row, not a multiple of the group size {group}")
    _need(header, f"{name}.weight_scale", name, "NVFP4 block scale", {"F8_E4M3"}, [out, 2 * packed // group])
    _need(header, f"{name}.weight_scale_2", name, "NVFP4 global scale", {"F32"}, SCALAR_SHAPES)
    _need(header, f"{name}.input_scale", name, "NVFP4 input scale", {"F32"}, SCALAR_SHAPES)
    return Linear(name, "NVFP4", group, f"{name}.weight",
                  {"block": f"{name}.weight_scale", "global": f"{name}.weight_scale_2"},
                  {"input": f"{name}.input_scale", **_kv_scales(header, name, kv)})


def _mxfp8(header: dict, name: str, group: int, kv: bool) -> Linear:
    w = _need(header, f"{name}.weight", name, "MXFP8 weight", {"F8_E4M3"})
    if len(w["shape"]) != 2:
        raise ModelOptError(f"{name}.weight has shape {w['shape']}, not [out, in]")
    out, cols = w["shape"]
    if cols % group:
        raise ModelOptError(f"{name}.weight has {cols} columns, not a multiple of the group size {group}")
    _need(header, f"{name}.weight_scale", name, "MXFP8 block scale", {"U8", "F8_E8M0"}, [out, cols // group])
    return Linear(name, "MXFP8", group, f"{name}.weight", {"block": f"{name}.weight_scale"},
                  _kv_scales(header, name, kv))


def _kv_scales(header: dict, name: str, kv: bool) -> dict:
    """The KV-cache scale a key or value projection carries when the checkpoint declares a quantized
    KV cache: required then, refused otherwise (as any scale outside a checked layer is)."""
    found = {}
    for proj, scale, role in (("k_proj", "k_scale", "k_cache"), ("v_proj", "v_scale", "v_cache")):
        if kv and name.endswith(f".{proj}"):
            _need(header, f"{name}.{scale}", name, f"{role.replace('_', ' ')} scale", {"F32"}, SCALAR_SHAPES)
            found[role] = f"{name}.{scale}"
    return found


def _fp8_table(header: dict, name: str, parts: int) -> Table:
    shards = []
    rows, dim = 0, None
    for i in range(parts):
        v = _need(header, f"{name}.shard_{i}.weight", name, f"FP8 table shard {i} of {parts}", {"F8_E4M3"})
        if len(v["shape"]) != 2 or (dim is not None and v["shape"][1] != dim):
            raise ModelOptError(f"{name}.shard_{i}.weight has shape {v['shape']}, not [rows, {dim or 'dim'}]")
        dim = v["shape"][1]
        rows += v["shape"][0]
        shards.append(f"{name}.shard_{i}.weight")
    _need(header, f"{name}.weight_scale", name, "FP8 table scale", {"BF16", "F16", "F32"}, SCALAR_SHAPES)
    return Table(name, tuple(shards), f"{name}.weight_scale", rows, dim)


def _qwen4_moe(ckpt: Path, cfg: dict, header: dict) -> tuple[list, list, dict]:
    """Qwen4-35B-A3B as ModelOpt exports it: NVFP4 routed experts (`...mlp.experts`, one linear layer
    per expert and projection), MXFP8 attention and linear-attention projections, and the PLE n-gram
    table as one per-tensor FP8 table in `split_ngram_parts` shards."""
    qc = cfg.get("quantization_config") or {}
    layers = qc.get("quantized_layers")
    if not isinstance(layers, dict) or not layers:
        raise ModelOptError("quantization_config has no quantized_layers, so which layers are quantized, and how, "
                            "isn't declared")
    kv = bool(qc.get("kv_cache_scheme") or qc.get("kv_cache_quant_algo"))
    text = cfg.get("text_config") or {}
    experts, parts = text.get("num_experts"), text.get("split_ngram_parts")
    linears, tables = [], []
    for name, spec in sorted(layers.items()):
        algo, group = spec.get("quant_algo"), spec.get("group_size")
        if algo == "NVFP4" and name.endswith(".mlp.experts"):
            if not isinstance(experts, int) or experts < 1:
                raise ModelOptError(f"text_config.num_experts is {experts!r}, so {name} can't be checked")
            # Each expert's projections are their own linear layers; an expert with none would show up
            # as missing at load, and one with only some as a missing NVFP4 weight here.
            linears += [_nvfp4(header, f"{name}.{e}.{p}", group or 16, kv)
                        for e in range(experts) for p in ("gate_proj", "up_proj", "down_proj")]
        elif algo == "NVFP4":
            linears.append(_nvfp4(header, name, group or 16, kv))
        elif algo == "MXFP8":
            linears.append(_mxfp8(header, name, group or 32, kv))
        elif algo == "FP8" and name.endswith(".ngram_embedding"):
            # By exact path, so no second declaration can resolve to the same embedding and stand in
            # for its table; and only on a layer that has an n-gram embedding.
            m = TABLE_PATH.fullmatch(name)
            if m is None:
                raise ModelOptError(f"FP8 table {name} isn't at model.language_model.layers.<i>.ple.ple_embedding."
                                    f"ngram_embedding, the only place qwen4_moe has an n-gram table")
            if int(m.group(1)) + 1 not in (text.get("ple_layer_ids") or []):
                raise ModelOptError(f"FP8 table {name} is on layer {m.group(1)}, which has no n-gram embedding "
                                    f"(text_config.ple_layer_ids is {text.get('ple_layer_ids')!r})")
            if not isinstance(parts, int) or parts < 1:
                raise ModelOptError(f"text_config.split_ngram_parts is {parts!r}, so {name} can't be checked")
            tables.append(_fp8_table(header, name, parts))
        else:
            raise ModelOptError(f"quantized layer {name} is {algo} (group size {group}), which the harness can't read "
                                f"for qwen4_moe; it reads NVFP4 and MXFP8 linear layers and the FP8 n-gram table")
    return linears, tables, {}


INKLING_EXPERTS = re.compile(r"model\.llm\.layers\.(0|[1-9][0-9]*)\.mlp\.experts\.w(13|2)_weight")
INKLING_CAST = {"float32": "F32", "bfloat16": "BF16"}


def _inkling_experts(header: dict, name: str, algo: str, experts) -> Linear:
    if INKLING_EXPERTS.fullmatch(name) is None:
        raise ModelOptError(f"{algo} tensor {name} isn't model.llm.layers.<i>.mlp.experts.w13_weight or w2_weight, "
                            f"the only {algo} tensors inkling2_loop has")
    w = _need(header, name, name, f"{algo} weight", {"U8"} if algo == "NVFP4" else {"F8_E4M3"})
    group = 16 if algo == "NVFP4" else 32
    if len(w["shape"]) != 3 or w["shape"][0] != experts:
        raise ModelOptError(f"{name} has shape {w['shape']}, not [{experts} experts, out, in]")
    e, rows, cols = w["shape"]
    cols *= 2 if algo == "NVFP4" else 1
    if cols % group:
        raise ModelOptError(f"{name} holds {cols} values per row, not a multiple of the group size {group}")
    scales = {"block": f"{name}_scale"}
    if algo == "NVFP4":
        _need(header, f"{name}_scale", name, "NVFP4 block scale", {"F8_E4M3"}, [e, rows, cols // group])
        _need(header, f"{name}_amax", name, "NVFP4 per-expert amax", {"F32"}, [e])
        _need(header, f"{name}_outer_scale_denominator", name, "NVFP4 outer scale denominator", {"F32"},
              SCALAR_SHAPES)
        scales |= {"amax": f"{name}_amax", "denominator": f"{name}_outer_scale_denominator"}
    else:
        _need(header, f"{name}_scale", name, "MXFP8 block scale", {"U8", "F8_E8M0"}, [e, rows, cols // group])
    return Linear(name, algo, group, name, scales, {})


def _inkling2_loop(ckpt: Path, cfg: dict, header: dict) -> tuple[list, list, dict]:
    """Inkling 2 Mini as Thinking Machines exports it: `hf_quant_config.json` lists every tensor
    exactly once in a group, cast (float32 or bfloat16) or quantized (the NVFP4 and the MXFP8
    experts), and the only tensors it leaves out are the quantized experts' scales. Its `mtp` groups
    list the multi-token-prediction weights, which this checkpoint doesn't hold and the oracle
    doesn't load, so only `model` groups are checked."""
    try:
        hq = json.loads((ckpt / "hf_quant_config.json").read_text())
    except (OSError, ValueError) as e:
        raise ModelOptError(f"hf_quant_config.json isn't readable JSON ({type(e).__name__}: {e}), so which tensors are "
                            f"quantized, and how, isn't declared") from e
    hq = hq if isinstance(hq, dict) else {}
    model = hq.get("model") if isinstance(hq.get("model"), dict) else {}
    groups = model.get("parameter_groups")
    if hq.get("quant_method") != "inkling2" or not isinstance(groups, list) or not groups:
        raise ModelOptError("hf_quant_config.json has no inkling2 model.parameter_groups, so which tensors are "
                            "quantized, and how, isn't declared")
    experts = (cfg.get("text_config") or {}).get("n_routed_experts")
    linears, listed, activations = [], set(), {}
    for i, g in enumerate(groups):
        tensors = g.get("tensors") if isinstance(g, dict) else None
        if not isinstance(tensors, list) or not tensors:
            raise ModelOptError(f"hf_quant_config.json parameter group {i} lists no tensors")
        kind = (g.get("compute_dtype"), g.get("output_dtype"), g.get("weight_transform"),
                g.get("weight_scale_format"), g.get("weight_block_shape"))
        for name in tensors:
            if not isinstance(name, str) or name in listed:
                raise ModelOptError(f"hf_quant_config.json lists {name!r} twice or not as a name")
            listed.add(name)
            if kind[:3] in {(k, k, "cast") for k in INKLING_CAST}:
                _need(header, name, f"parameter group {i}", "tensor it lists", {INKLING_CAST[kind[0]]})
            elif kind == ("nvfp4", "uint8", "nvfp4_nearest", "amax_denominator", [1, 16]):
                linears.append(_inkling_experts(header, name, "NVFP4", experts))
            elif kind == ("mxfp8", "float8_e4m3fn", "mxfp8_nearest", None, [32, 32]):
                linears.append(_inkling_experts(header, name, "MXFP8", experts))
            else:
                raise ModelOptError(f"hf_quant_config.json parameter group {i} is {kind}, which the harness can't "
                                    f"read for inkling2_loop; it reads float32 and bfloat16 casts and the NVFP4 "
                                    f"(amax / denominator) and MXFP8 experts")
        if g.get("required_activation_quantization"):
            activations[f"group {i} ({kind[0]}, {len(tensors)} tensors)"] = g["required_activation_quantization"]
    # transformers reads every scale it finds beside an expert weight: one hf_quant_config.json doesn't
    # account for (an `_amax` beside an MXFP8 expert) would change how that expert decodes.
    layers = (cfg.get("text_config") or {}).get("num_hidden_layers")
    if not isinstance(layers, int) or layers < 1:
        raise ModelOptError(f"text_config.num_hidden_layers is {layers!r}, so the experts can't be checked")
    # A projection missing from both the groups and the checkpoint would otherwise pass unnoticed here.
    for name in (f"model.llm.layers.{i}.mlp.experts.w{p}_weight" for i in range(layers) for p in (13, 2)):
        if name not in listed:
            raise ModelOptError(f"hf_quant_config.json lists no {name.split('.')[-1]} for layer "
                                f"{name.split('.')[3]} ({name}), so that layer's experts would load without it")
    accounted = listed | {s for lin in linears for s in lin.scales.values()}
    unlisted = sorted(set(header) - accounted)
    if unlisted:
        raise ModelOptError(f"tensors neither hf_quant_config.json nor a quantized expert accounts for: "
                            f"{_names(unlisted)}")
    return linears, [], activations


# The architectures whose quantized layout the harness checks, each with its own reader.
LAYOUTS = {"qwen4_moe": _qwen4_moe, "inkling2_loop": _inkling2_loop}


def check_layout(ckpt: Path, cfg: dict) -> Layout:
    """Reads the checkpoint's headers and returns its quantized layers, or refuses the checkpoint,
    naming the tensor, before anything loads."""
    model_type = cfg.get("model_type")
    if model_type not in LAYOUTS:
        raise ModelOptError(f"model_type {model_type!r} has no ModelOpt layout check (the harness checks "
                            f"{', '.join(sorted(LAYOUTS))})")
    header, files = read_headers(ckpt)
    linears, tables, activations = LAYOUTS[model_type](ckpt, cfg, header)
    layout = Layout(model_type, linears, tables, files, header, activations)
    consumed = layout.consumed()
    stray_quantized = sorted(k for k, v in header.items() if v["dtype"] in QUANTIZED_STORAGE and k not in consumed)
    if stray_quantized:
        raise ModelOptError(f"tensors outside quantization_config.quantized_layers are stored in a quantized dtype, so "
                            f"they would load without scales: "
                            + _names([f"{k} ({header[k]['dtype']})" for k in stray_quantized]))
    stray_scales = sorted(k for k in header if SCALE_NAME.search(k) and k not in consumed)
    if stray_scales:
        raise ModelOptError(f"scale tensors outside the quantized layers' checked layout, so some weight would load "
                            f"without them: {_names(stray_scales)}")
    return layout


# --- dequantization -------------------------------------------------------------------------------

def _e2m1(torch):
    return torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                        dtype=torch.float32)


def dequantize_nvfp4(packed, block, global_scale, group: int = 16):
    import torch
    codes = torch.stack([packed & 0x0F, packed >> 4], dim=-1).flatten(-2).long()
    values = _e2m1(torch)[codes]
    scale = block.to(torch.float32).repeat_interleave(group, dim=-1)
    # e2m1 * e4m3 is exact in float32 (at most 6 significant bits), so the one rounding is the global scale's.
    return ((values * scale) * global_scale.to(torch.float32).reshape(())).to(torch.bfloat16)


def dequantize_mxfp8(weight, scale, group: int = 32):
    import torch
    exponents = scale.view(torch.uint8).to(torch.int32)
    if bool((exponents == 255).any()):
        raise ModelOptError("an MXFP8 block scale is 0xFF, which E8M0 defines as NaN")
    factor = torch.ldexp(torch.ones_like(exponents, dtype=torch.float32), exponents - 127)  # exact powers of two
    return (weight.to(torch.float32) * factor.repeat_interleave(group, dim=-1)).to(torch.bfloat16)


def dequantize_fp8(values, scale):
    import torch
    return (values.to(torch.float32) * scale.to(torch.float32).reshape(())).to(torch.bfloat16)


def dequantize_linear(lin: Linear, get):
    """The BF16 weight of one quantized linear layer; `get(name)` reads a checkpoint tensor. Stacked
    experts ([experts, out, in], Inkling's) are dequantized one expert at a time."""
    import torch
    weight, block = get(lin.weight), get(lin.scales["block"])
    if weight.dim() == 2:
        if lin.algo == "NVFP4":
            return dequantize_nvfp4(weight, block, get(lin.scales["global"]), lin.group)
        return dequantize_mxfp8(weight, block, lin.group)
    if lin.algo == "NVFP4":
        # One outer scale per expert, amax / denominator rounded once to float32, from the float32 amax
        # (transformers' own load rounds amax to bfloat16 first).
        outer = get(lin.scales["amax"]).float() / get(lin.scales["denominator"]).float().reshape(())
    rows, cols = weight.shape[1], weight.shape[2] * (2 if lin.algo == "NVFP4" else 1)
    out = torch.empty((weight.shape[0], rows, cols), dtype=torch.bfloat16)
    for e in range(weight.shape[0]):
        out[e] = (dequantize_nvfp4(weight[e], block[e], outer[e], lin.group) if lin.algo == "NVFP4"
                  else dequantize_mxfp8(weight[e], block[e], lin.group))
    return out


def output_bytes(layout: Layout) -> int:
    """About how many bytes `dequantize_checkpoint` writes: each dequantized weight as BF16, each
    tensor copied as it is, nothing for scales or FP8 tables."""
    consumed = layout.consumed()
    total = 0
    for lin in layout.linears:
        shape = layout.header[lin.weight]["shape"]
        total += 2 * math.prod(shape) * (2 if lin.algo == "NVFP4" else 1)
    for k, v in layout.header.items():
        if k not in consumed:
            total += v["data_offsets"][1] - v["data_offsets"][0]
    return total


def dequantize_checkpoint(ckpt: Path, layout: Layout, dest: Path, cfg: dict) -> None:
    """Writes a plain BF16 checkpoint to `dest`: config.json without quantization_config, each
    quantized linear layer's weight dequantized under its own name, every other tensor copied
    unchanged, and no scale or FP8 table tensor. transformers renames and fuses the tensors as it
    would for the original. Refuses before writing if `dest`'s filesystem lacks the room."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    need = output_bytes(layout)
    free = shutil.disk_usage(dest).free
    if free < need + (1 << 30):
        raise ModelOptError(f"the dequantized copy needs about {need / 1e9:.1f} GB and {dest} has "
                            f"{free / 1e9:.1f} GB free")
    plain = {k: v for k, v in cfg.items() if k != "quantization_config"}
    (dest / "config.json").write_text(json.dumps(plain, indent=2) + "\n")

    weights = {lin.weight: lin for lin in layout.linears}
    skip = layout.consumed() - set(weights)
    handles: dict = {}

    def get(name):
        f = layout.files[name]
        if f not in handles:
            handles[f] = stack.enter_context(safe_open(str(ckpt / f), framework="pt", device="cpu"))
        return handles[f].get_tensor(name)

    weight_map, chunk, size, n = {}, {}, 0, 0

    def flush():
        nonlocal chunk, size, n
        if chunk:
            name = f"model-{n:05d}.safetensors"
            save_file(chunk, str(dest / name), metadata={"format": "pt"})
            weight_map.update({k: name for k in chunk})
            chunk, size, n = {}, 0, n + 1

    with contextlib.ExitStack() as stack:
        for name in sorted(layout.header, key=lambda k: (layout.files[k], k)):
            if name in skip:
                continue
            t = dequantize_linear(weights[name], get) if name in weights else get(name)
            chunk[name] = t.contiguous()
            size += t.numel() * t.element_size()
            if size >= CHUNK_BYTES:
                flush()
        flush()
    (dest / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum((dest / f).stat().st_size for f in set(weight_map.values()))},
                    "weight_map": weight_map}, indent=2, sort_keys=True) + "\n")


# --- FP8 tables ---------------------------------------------------------------------------------

def _table_class():
    import torch

    class Fp8Table(torch.nn.Module):
        """An embedding table kept in FP8 with one scale: a lookup gathers FP8 rows and dequantizes
        only those, elementwise, exactly as dequantizing the whole table would. It holds no
        parameters, so the load neither expects its weight from the checkpoint nor allocates it;
        `install` sets the table after the load."""

        def __init__(self, num_embeddings: int, embedding_dim: int):
            super().__init__()
            self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
            # Empty non-persistent buffers: nothing for the load to fill or initialize, and
            # `install` can register the real ones under the same names.
            self.register_buffer("table", None, persistent=False)
            self.register_buffer("scale", None, persistent=False)

        @property
        def weight(self):  # the n-gram module reads `.weight.device` to place its lookup ids
            if self.table is None:
                raise RuntimeError("Fp8Table used before install()")
            return self.table

        def install(self, table, scale) -> None:
            if tuple(table.shape) != (self.num_embeddings, self.embedding_dim) or table.dtype != torch.float8_e4m3fn:
                raise ModelOptError(f"FP8 table {tuple(table.shape)} {table.dtype} doesn't fit an embedding of "
                                    f"{self.num_embeddings} x {self.embedding_dim}")
            self.register_buffer("table", table, persistent=False)
            self.register_buffer("scale", scale.to(device=table.device, dtype=torch.float32).reshape(()),
                                 persistent=False)

        def forward(self, ids):
            # Indexing goes through the bytes: gathering float8 rows directly isn't implemented on every device.
            rows = self.table.view(torch.uint8)[ids].view(torch.float8_e4m3fn)
            return (rows.to(torch.float32) * self.scale).to(torch.bfloat16)

        def extra_repr(self) -> str:
            return f"{self.num_embeddings}, {self.embedding_dim}, float8_e4m3fn"
    return Fp8Table


_PATCH_LOCK = threading.Lock()


@contextlib.contextmanager
def fp8_tables(layout: Layout):
    """While the model is built, makes each Qwen4 n-gram module hold an `Fp8Table` in place of its
    BF16 `nn.Embedding`, so the 41 GB BF16 table is never allocated (the `nn.Embedding` it replaces
    is built on the meta device during `from_pretrained`). Process-wide while inside, like
    `oracle.hub_closed`, so one load at a time."""
    if not layout.tables:
        yield
        return
    mod = importlib.import_module("transformers.models.qwen4_moe.modeling_qwen4_moe")
    cls, table = mod.Qwen4MoeTextNGramEmbedding, _table_class()
    original = cls.__init__

    def init(self, *a, **k):
        original(self, *a, **k)
        emb = self.ngram_embedding
        self.ngram_embedding = table(emb.num_embeddings, emb.embedding_dim)

    with _PATCH_LOCK:
        cls.__init__ = init
        try:
            yield
        finally:
            cls.__init__ = original


def fill_tables(model, ckpt: Path, layout: Layout) -> None:
    """Copies each FP8 table from the original checkpoint into its model's `Fp8Table`, shard by shard
    on the model's device. Refuses a table with no module to go to, and a module left without one."""
    import torch
    from safetensors import safe_open

    if not layout.tables:  # nothing to fill, and a model without FP8 tables needn't have Qwen4's structure
        return
    layers = model.model.layers
    want = {}
    for i, layer in enumerate(layers):
        ple = getattr(layer, "ple", None)
        if ple is not None:
            want[i] = ple.ple_embedding.ngram_embedding
    have = {}
    for t in layout.tables:
        m = TABLE_PATH.fullmatch(t.name)
        if m is None or int(m.group(1)) not in want:
            raise ModelOptError(f"FP8 table {t.name} matches no n-gram embedding in {type(model).__name__}")
        if int(m.group(1)) in have:
            raise ModelOptError(f"FP8 tables {have[int(m.group(1))].name} and {t.name} are both for layer "
                                f"{m.group(1)}'s n-gram embedding")
        have[int(m.group(1))] = t
    if set(have) != set(want):
        raise ModelOptError(f"n-gram embeddings of layers {sorted(set(want) - set(have))} have no FP8 table")
    device = model.model.embed_tokens.weight.device
    with contextlib.ExitStack() as stack:
        handles = {}

        def get(name):
            f = layout.files[name]
            if f not in handles:
                handles[f] = stack.enter_context(safe_open(str(ckpt / f), framework="pt", device="cpu"))
            return handles[f].get_tensor(name)

        for i, t in sorted(have.items()):
            module = want[i]
            if (t.rows, t.dim) != (module.num_embeddings, module.embedding_dim):
                raise ModelOptError(f"FP8 table {t.name} is {t.rows} x {t.dim}, but layer {i}'s n-gram embedding is "
                                    f"{module.num_embeddings} x {module.embedding_dim}")
            full = torch.empty((t.rows, t.dim), dtype=torch.float8_e4m3fn, device=device)
            row = 0
            for shard in t.shards:
                x = get(shard)
                full[row:row + x.shape[0]].copy_(x)
                row += x.shape[0]
            module.install(full, get(t.scale))
