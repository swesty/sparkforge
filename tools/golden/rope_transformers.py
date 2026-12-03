# SPDX-License-Identifier: Apache-2.0
# Author: swesty
#
# Golden RoPE values for sparkforge, from HF transformers' own rotary-embedding modules.
#
# From the repository root (CPU only, no GPU or network needed):
#   cd harness && uv run --frozen python ../tools/golden/rope_transformers.py ../tests/golden/rope_transformers.json
#
# It builds each model's config with transformers' config class from the config.json sparkforge ships,
# instantiates the model's rotary-embedding module, and records:
#   - inv_freq, the module's buffer;
#   - attention_scaling, the factor the module multiplies cos and sin by;
#   - for each position in POSITIONS: the angles (position * inv_freq, formed in f32 the way the
#     module's forward does) and the cos and sin the module's forward returns for an f32 input.
# Every f32 is stored as its bit pattern (8 hex digits), so the Rust test compares exact values.
# (In a bf16 model the modules return cos and sin rounded to bf16; these are the f32 values before
# that cast.)
#
# Flash Next's positions go through Qwen4ExpTextRotaryEmbedding's interleaved mrope path with text
# positions: all three (T, H, W) components equal, as the model builds them for text-only input.
import json
import os
import platform
import re
import stat
import sys
import tempfile

import torch
import transformers
from transformers import LlamaConfig, Qwen3MoeConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRotaryEmbedding
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRotaryEmbedding

POSITIONS = [1, 4095, 32767, 131071]


def bits(t):
    t = t.detach().to(torch.float32).contiguous().reshape(-1)
    return [f"{v & 0xFFFFFFFF:08x}" for v in t.view(torch.int32).tolist()]


def record(name, config_path, change, rotary, mrope):
    inv = rotary.inv_freq
    half = inv.numel()
    x = torch.zeros(1, dtype=torch.float32)
    pos = torch.tensor(POSITIONS, dtype=torch.int64)
    if mrope:
        # Text-only input: the model expands its position ids to (3, batch, seq) with T = H = W.
        cos, sin = rotary(x, pos.view(1, 1, -1).expand(3, 1, -1))
    else:
        cos, sin = rotary(x, pos.view(1, -1))
    cos, sin = cos.reshape(len(POSITIONS), -1), sin.reshape(len(POSITIONS), -1)
    assert cos.shape[-1] == 2 * half, (name, cos.shape, half)
    # The angle the forward forms (`position_ids[..., None].float() * inv_freq`, in both modules).
    angles = pos[:, None].float() * inv.float()
    # With T = H = W the interleaved recomposition picks the same angle at every index, so each half
    # of the module's cos/sin is the plain cos/sin of these angles.
    for h in (slice(0, half), slice(half, 2 * half)):
        assert torch.equal(cos[:, h], angles.cos() * rotary.attention_scaling), name
        assert torch.equal(sin[:, h], angles.sin() * rotary.attention_scaling), name
    return {
        "name": name,
        "config": config_path,
        "change": change,
        "module": type(rotary).__name__,
        "rope_type": rotary.rope_type,
        "rotary_dim": 2 * half,
        "attention_scaling": float(rotary.attention_scaling),
        "inv_freq": bits(inv),
        "positions": [
            {"position": p, "angle": bits(angles[i]), "cos": bits(cos[i]), "sin": bits(sin[i])}
            for i, p in enumerate(POSITIONS)
        ],
    }


def main(out):
    torch.set_num_threads(1)
    cases = []

    llama_path = "configs/llama-3.1-8b.json"
    llama = json.load(open(f"../{llama_path}"))
    cases.append(record("llama-3.1-8b-llama3", llama_path, None, LlamaRotaryEmbedding(LlamaConfig(**llama)), False))
    default = {k: v for k, v in llama.items() if k != "rope_scaling"}
    cases.append(record("llama-3.1-8b-default", llama_path, "rope_scaling removed (default RoPE, same rope_theta)",
                        LlamaRotaryEmbedding(LlamaConfig(**default)), False))

    qwen3_path = "configs/qwen3-30b-a3b.json"
    qwen3 = Qwen3MoeConfig(**json.load(open(f"../{qwen3_path}")))
    cases.append(record("qwen3-30b-a3b", qwen3_path, None, Qwen3MoeRotaryEmbedding(qwen3), False))

    flash_path = "configs/qwen3.8-flash-next-nvfp4.json"
    flash = Qwen4ExpConfig(**json.load(open(f"../{flash_path}")))
    cases.append(record("qwen3.8-flash-next", flash_path, None, Qwen4ExpTextRotaryEmbedding(flash.text_config), True))

    doc = {
        "source": "HF transformers rotary-embedding modules (LlamaRotaryEmbedding, Qwen3MoeRotaryEmbedding, Qwen4ExpTextRotaryEmbedding), CPU, f32",
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "host": f"{platform.system()} {platform.machine()}, torch CPU capability {torch.backends.cpu.get_cpu_capability()}",
        "command": "cd harness && uv run --frozen python ../tools/golden/rope_transformers.py ../tests/golden/rope_transformers.json",
        "cases": cases,
    }
    text = json.dumps(doc, indent=1)
    # One line per array of f32 bit patterns, so the file reads (and diffs) one vector per line.
    text = re.sub(r'\[\n\s*("[0-9a-f]{8}"(?:,\n\s*"[0-9a-f]{8}")*)\n\s*\]',
                  lambda m: "[" + re.sub(r",\n\s*", ", ", m.group(1)) + "]", text)
    assert json.loads(text) == doc
    # Write a temporary file beside the fixture and rename it over the fixture, so an interrupted or
    # failed run leaves the existing file as it was.
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(out)), prefix=".rope_transformers.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text + "\n")
            f.flush()
            os.fsync(f.fileno())
        # mkstemp creates the file 0600; keep the fixture's own mode (0644 for a new one).
        os.chmod(tmp, stat.S_IMODE(os.stat(out).st_mode) if os.path.exists(out) else 0o644)
        os.replace(tmp, out)
    except BaseException:
        os.unlink(tmp)
        raise
    for c in cases:
        print(c["name"], c["module"], c["rope_type"], "rotary_dim", c["rotary_dim"], "attention_scaling", c["attention_scaling"])


if __name__ == "__main__":
    main(sys.argv[1])
