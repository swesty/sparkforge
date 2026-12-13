import numpy as np
import pytest

from sparkforge_harness.floor import FloorError, compare, floor, layer_error, layer_rel_rms, log_softmax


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
    assert all(e > 0 for e in f["per_layer_error"]) and all(e > 0 for e in f["per_layer_rel_rms"])
    assert f["top1_agreement"] == 1.0  # a uniform shift doesn't change any argmax
    assert f["mean_abs_logprob_diff"] < 1e-9  # nor any logprob: log_softmax is shift-invariant


def test_layer_error_is_scaled_by_the_reference():
    ref = np.array([[2.0, -4.0]])
    assert layer_error(ref + np.array([[0.0, 0.4]]), ref) == pytest.approx(0.1)


def test_layer_rel_rms_is_the_norm_of_the_difference_over_the_norm_of_the_reference():
    ref = np.array([[3.0, 0.0], [0.0, -4.0]])  # norm 5
    assert layer_rel_rms(ref + np.array([[0.0, 0.3], [0.4, 0.0]]), ref) == pytest.approx(0.1)  # norm 0.5
    assert layer_rel_rms(np.array([[0.5, 0.0]]), np.zeros((1, 2))) == pytest.approx(0.5)  # zero reference: the norm
    # compare() reports it per layer boundary, beside the largest-element error.
    r = {"input_ids": np.array([0, 1]), "logits": np.zeros((2, 3)), "hidden.0": ref}
    c = compare(r, dict(r, **{"hidden.0": ref + np.array([[0.0, 0.3], [0.0, 0.0]])}))
    assert c["per_layer_rel_rms"] == [pytest.approx(0.06)] and c["per_layer_error"] == [pytest.approx(0.075)]


def test_one_flip_at_the_largest_value_moves_the_max_metric_not_the_rms():
    # A layer of 32 positions of 4096 values with one outlier, rounded differently at every fifth value: one more
    # bf16-sized step at the outlier multiplies the largest-element error, barely the relative RMS.
    rng = np.random.default_rng(0)
    ref = rng.uniform(-2, 2, size=(32, 4096))
    ref[3, 1001] = 40.0
    floor_run = ref.copy()
    floor_run.flat[::5] += 2.0 ** (np.floor(np.log2(np.abs(ref.flat[::5]))) - 7)  # one bf16 step each
    flipped = floor_run.copy()
    flipped[3, 1001] += 2 * 0.25  # two bf16 steps at 40
    assert layer_error(flipped, ref) > 10 * layer_error(floor_run, ref)
    assert layer_rel_rms(flipped, ref) < 1.5 * layer_rel_rms(floor_run, ref)
    dropped = floor_run.copy()
    dropped[:, :128] = 0.0  # one head of 32 zeroed
    assert layer_rel_rms(dropped, ref) > 10 * layer_rel_rms(floor_run, ref)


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
    for key in ("per_layer_error", "per_layer_rel_rms"):
        assert f[key] == [max(x, y) for x, y in zip(
            compare(a, perturbed(a, 1e-4))[key], compare(b, perturbed(b, 1e-2))[key])]


@pytest.mark.parametrize("where", ["logits", "hidden.1"])
def test_a_non_finite_floor_stops_the_oracle(where):
    r = run()
    other = perturbed(r, 1e-3)
    other[where] = other[where].copy()
    other[where][0, 0] = np.nan  # row 0 of the logits is scored: it predicts token 1
    with pytest.raises(FloorError, match="non-finite"):
        floor([compare(r, other)])
