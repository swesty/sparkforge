"""The reference's noise floor: how far two runs of the same reference drift apart when they differ
only in kernel rounding. The correctness gate takes its limits from it ("Correctness is gated before
speed is claimed", add-inference-engine: errors and top-1 disagreement at most 1.5 times the
floor's, mean log-likelihood within 3 standard errors of its noise), so a model with no measured
floor can't be judged.

The metrics are the gate's (add-inference-engine task 2.3): per-layer error, teacher-forced top-1
agreement, mean and p99 absolute logprob difference at the target tokens, and the mean
log-likelihood difference. The gate's own implementation must use the same definitions.

The per-layer error the gate limits is the relative RMS, pooled over a set: the squared
differences of every prompt summed, over the squared reference values summed, square-rooted
(`layer_sums`, `pooled_rel_rms`). The largest element's error (`layer_error`, worst prompt) is
recorded beside it for information only: on bf16 activations it moves in whole steps of the largest
element, so one rounding flip puts a correct engine over a limit that is itself one step. Pooling
rather than taking the worst prompt matters as much: one prompt's error depends on its content (a
log of timestamps and numbers runs about twice the others on Llama 3.1 8B), so a worst-prompt limit
is set by whichever prompt is hardest, and a correct engine on a different set can exceed it
(add-inference-engine design decision 10, SHA-1001).
"""
from __future__ import annotations

import numpy as np


class FloorError(Exception):
    """The floor couldn't be measured."""


def layer_error(other: np.ndarray, ref: np.ndarray) -> float:
    """max|other - ref| / max|ref| over the tensor, the decode-step error `verify` uses. Recorded
    for information only; the gate limits `layer_rel_rms`."""
    ref = ref.astype(np.float64)
    scale = float(np.max(np.abs(ref)))
    diff = float(np.max(np.abs(other.astype(np.float64) - ref)))
    return diff / scale if scale > 0 else diff


def layer_sums(other: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """(sum of (other - ref)^2, sum of ref^2) over the tensor: what `pooled_rel_rms` adds up."""
    ref = ref.astype(np.float64)
    return float(np.sum((other.astype(np.float64) - ref) ** 2)), float(np.sum(ref * ref))


def pooled_rel_rms(sums: list[tuple[float, float]]) -> float:
    """sqrt(sum d2 / sum r2) over the given (d2, r2) pairs; sqrt(sum d2) when the reference is all
    zero. A NaN anywhere stays NaN."""
    d2 = sum(d for d, _ in sums)
    r2 = sum(r for _, r in sums)
    return float(np.sqrt(d2 / r2)) if r2 > 0 else float(np.sqrt(d2))


def layer_rel_rms(other: np.ndarray, ref: np.ndarray) -> float:
    """||other - ref||_2 / ||ref||_2 over one tensor: the per-layer error of a single prompt."""
    return pooled_rel_rms([layer_sums(other, ref)])


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def compare(ref: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> dict:
    """One prompt's two runs. Each dict holds `input_ids` [seq], `logits` [seq, vocab] and
    `hidden.<i>` [seq, hidden]. Position t's logits predict token t + 1 (teacher forcing)."""
    layers = sorted(int(k.split(".")[1]) for k in ref if k.startswith("hidden."))
    targets = ref["input_ids"][1:]
    lp_ref = log_softmax(ref["logits"][:-1])
    lp_other = log_softmax(other["logits"][:-1])
    rows = np.arange(len(targets))
    at_ref, at_other = lp_ref[rows, targets], lp_other[rows, targets]
    return {
        "per_layer_error": [layer_error(other[f"hidden.{i}"], ref[f"hidden.{i}"]) for i in layers],
        "per_layer_sums": [layer_sums(other[f"hidden.{i}"], ref[f"hidden.{i}"]) for i in layers],
        "top1_match": (np.argmax(ref["logits"], -1) == np.argmax(other["logits"], -1)).tolist(),
        "abs_logprob_diff": np.abs(at_other - at_ref).tolist(),
        "loglik_ref": float(at_ref.mean()) if len(targets) else 0.0,
        "loglik_other": float(at_other.mean()) if len(targets) else 0.0,
    }


def floor(pairs: list[dict]) -> dict:
    """Pools `compare` results over prompts: the relative RMS of each layer over every prompt's
    positions, the worst prompt's largest-element error (information), top-1 agreement and logprob
    differences over every position, and the difference of the mean log-likelihoods. Raises FloorError when a metric is NaN or inf, and when the two runs were
    bit-identical, since a zero floor would make every limit zero."""
    if not pairs:
        raise FloorError("no prompts to measure a floor on")
    n_layers = len(pairs[0]["per_layer_error"])
    per_layer = [max(p["per_layer_error"][i] for p in pairs) for i in range(n_layers)]
    per_layer_rms = [pooled_rel_rms([p["per_layer_sums"][i] for p in pairs]) for i in range(n_layers)]
    matches = [m for p in pairs for m in p["top1_match"]]
    diffs = np.array([d for p in pairs for d in p["abs_logprob_diff"]], dtype=np.float64)
    loglik = abs(np.mean([p["loglik_other"] for p in pairs]) - np.mean([p["loglik_ref"] for p in pairs]))
    out = {
        "per_layer_error": per_layer,
        "per_layer_rel_rms": per_layer_rms,
        "top1_agreement": float(np.mean(matches)) if matches else 1.0,
        "mean_abs_logprob_diff": float(diffs.mean()) if diffs.size else 0.0,
        "p99_abs_logprob_diff": float(np.percentile(diffs, 99)) if diffs.size else 0.0,
        "mean_loglik_diff": float(loglik),
    }
    bad = [k for k, v in out.items() if not all(np.isfinite(v if isinstance(v, list) else [v]))]
    if bad:
        raise FloorError(f"the noise floor is non-finite in {', '.join(bad)}: a reference run produced NaN or inf, "
                         "so its limits would be unusable")
    if (max(per_layer, default=0.0) == 0.0 and max(per_layer_rms, default=0.0) == 0.0 and out["top1_agreement"] == 1.0
            and out["mean_abs_logprob_diff"] == 0.0 and out["mean_loglik_diff"] == 0.0):
        raise FloorError("the two reference runs are bit-identical, so no floor can be measured; "
                         "they must differ in kernel rounding (for example the attention implementation)")
    return out
