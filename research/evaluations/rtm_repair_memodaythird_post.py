"""R8482. Verify the extra receipt and both Bayesian posterior controls."""

import numpy as np
import rtm_repair_memodaythird_data as data
from rtm_repair_memodayflow_check import _filter
from rtm_repair_memodaythird_check import check, joint


def _receipts(public, extra, fork, seed):
    """Rebuild the selected SKU's answer from the seeded supplier histories."""
    n = len(public["sku"])
    if (
        fork.shape != (n,)
        or fork.dtype.kind not in "iu"
        or not ((0 <= fork) & (fork < 4)).all()
    ):
        raise ValueError("Invalid grading fork")
    if extra.shape != (3, n) or extra.dtype != np.int64:
        raise ValueError("Invalid third receipt array")
    rng = np.random.default_rng(seed)
    rows = np.arange(n)
    a = rng.integers(4, size=(n, 4, 8))
    old = rng.integers(4, size=n)
    exception = rng.integers(4, size=(n, 8)) == 0
    offset = rng.integers(1, 4, size=(n, 8))
    history = (a[rows, old] + exception * offset) % 4
    np.testing.assert_array_equal(a, public["a"])
    np.testing.assert_array_equal(history, public["h"])
    switched = (old + rng.integers(1, 4, size=n)) % 4
    provider = np.where(fork >= 2, switched, old)
    sku = public["sku"]
    keep = (fork % 2 == 1) & exception[rows, sku]
    answer = np.where(keep, history[rows, sku], a[rows, provider, sku])
    np.testing.assert_array_equal(extra, np.where(public["selected"], answer, -1))


def _forecast(base, mass, sku, selected, extra):
    # The fourth arm and all rows without budget retain the two-probe forecast.
    # Conditioning is local to the selected order, with no later state update.
    forecast = np.tile(base, (4, 1, 1))
    policy, row = np.nonzero(selected)
    likelihood = mass[row, sku[row], extra[policy, row]]
    normalizer = likelihood.sum(axis=1, keepdims=True)
    if (normalizer <= 0).any():
        raise AssertionError("Unreachable third response")
    forecast[policy, row] = likelihood / normalizer
    return forecast


def verify(public, extra, policy, truth, test=None):
    """Validate the sealed third-query plan, receipts, probabilities and argmaxes."""
    seed, streams, length, *params_test = data.TEST if test is None else test
    n = streams * length
    panel = data.panel(public)
    if len(panel["h"]) != n:
        raise ValueError("Unexpected stream count")
    choice = np.asarray(policy["choice"])
    if (
        choice.shape != (2, 3, n, 23)
        or choice.dtype.kind not in "iu"
        or not ((0 <= choice) & (choice <= 3)).all()
    ):
        raise ValueError("Invalid day choices")
    train_mass = check(panel, public, length)
    extra = np.asarray(extra)
    _receipts(public, extra, np.asarray(truth["fork"]), seed)
    for start, key, params in (
        (15, "trainExtra", (1 / 32, 0.1, 0.9)),
        (19, "testExtra", params_test),
    ):
        filtered = _filter(panel, streams, length, *params)
        mass = (
            train_mass if start == 15 else joint(panel, filtered["prior"], *params[1:])
        )
        expected = _forecast(
            filtered["filter"], mass, public["sku"], public["selected"], extra
        )
        got = np.asarray(policy[key])
        if got.shape != expected.shape or got.dtype != np.float64:
            raise ValueError(f"Invalid {key} probabilities")
        np.testing.assert_allclose(
            got, expected, atol=1e-12, rtol=0, equal_nan=False, err_msg=key
        )
        values = expected.transpose(1, 0, 2)[None, None]
        picks = choice[..., start : start + 4, None]
        picked = np.take_along_axis(values, picks, axis=-1)[..., 0]
        if (values.max(axis=-1) - picked > 1e-12).any():
            raise AssertionError(f"Nonmaximal choice under {key}")
    return True
