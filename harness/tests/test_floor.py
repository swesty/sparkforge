import numpy as np
import pytest

from sparkforge_harness.floor import FloorError, compare, floor, layer_error, log_softmax


def run(seed=0, layers=3, seq=6, hidden=8, vocab=11):
    rng = np.random.default_rng(seed)
    d = {"input_ids": rng.integers(0, vocab, size=seq), "logits": rng.normal(size=(seq, vocab))}
    for i in range(layers):
        d[f"hidden.{i}"] = rng.normal(size=(seq, hidden))
    return d


def perturbed(d, eps):
    return {k: (v if k == "input_ids" else v + eps) for k, v in d.items()}


def test_identical_runs_stop_the_oracle():
    r = run()
    with pytest.raises(FloorError, match="bit-identical"):
        floor([compare(r, {k: v.copy() for k, v in r.items()})])


def test_runs_that_differ_give_a_nonzero_floor():
    r = run()
    f = floor([compare(r, perturbed(r, 1e-3))])
    assert all(e > 0 for e in f["per_layer_error"])
    assert f["top1_agreement"] == 1.0  # a uniform shift doesn't change any argmax
    assert f["mean_abs_logprob_diff"] < 1e-9  # nor any logprob: log_softmax is shift-invariant


def test_layer_error_is_scaled_by_the_reference():
    ref = np.array([[2.0, -4.0]])
    assert layer_error(ref + np.array([[0.0, 0.4]]), ref) == pytest.approx(0.1)


def test_doubled_logits_move_logprobs_but_not_top1():
    r = run()
    other = dict(r, logits=r["logits"] * 2)
    f = floor([compare(r, other)])
    assert f["top1_agreement"] == 1.0
    assert f["mean_abs_logprob_diff"] > 0.1 and f["mean_loglik_diff"] > 0


def test_logprobs_are_taken_at_the_next_token():
    r = run(seq=3)
    c = compare(r, perturbed(r, 0.0) | {"logits": r["logits"].copy()})
    assert len(c["abs_logprob_diff"]) == 2  # positions 0 and 1 predict tokens 1 and 2
    lp = log_softmax(r["logits"])
    assert np.allclose(np.exp(lp).sum(-1), 1.0)


def test_floor_pools_prompts_and_keeps_the_worst_layer():
    a, b = run(seed=1), run(seed=2)
    f = floor([compare(a, perturbed(a, 1e-4)), compare(b, perturbed(b, 1e-2))])
    assert f["per_layer_error"] == [max(x, y) for x, y in zip(
        compare(a, perturbed(a, 1e-4))["per_layer_error"], compare(b, perturbed(b, 1e-2))["per_layer_error"])]


@pytest.mark.parametrize("where", ["logits", "hidden.1"])
def test_a_non_finite_floor_stops_the_oracle(where):
    r = run()
    other = perturbed(r, 1e-3)
    other[where] = other[where].copy()
    other[where][0, 0] = np.nan  # row 0 of the logits is scored: it predicts token 1
    with pytest.raises(FloorError, match="non-finite"):
        floor([compare(r, other)])
