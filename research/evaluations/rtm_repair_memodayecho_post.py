"""R8503. Reconstruct stale diagnostic replies and verify uncertainty-aware vetoes."""

import numpy as np
from rtm_repair_memodayflow_check import _filter
from rtm_repair_memodaythird_check import check as check_plan
from rtm_repair_memodaythird_check import joint


def _receipts(public, extra, fork, seed, streams, length):
    """Reconstruct the diagnostic result on the selected account in each quartet."""
    n = streams * length
    if (
        fork.shape != (n,)
        or fork.dtype.kind not in "iu"
        or (fork < 0).any()
        or (fork > 3).any()
    ):
        raise ValueError("Invalid grading fork")
    mask = public["selected"][0]
    if not (mask.reshape(streams // 4, 4, length).sum(axis=1) == 1).all():
        raise AssertionError("Expected one extra query per quartet and time")

    rng = np.random.default_rng(seed)
    a = rng.integers(4, size=(n, 4, 8))
    old = rng.integers(4, size=n)
    exceptional = rng.integers(4, size=(n, 8)) == 0
    shifts = rng.integers(1, 4, size=(n, 8))
    h = (a[np.arange(n), old] + exceptional * shifts) % 4
    np.testing.assert_array_equal(public["a"], a)
    np.testing.assert_array_equal(public["h"], h)
    change = rng.integers(1, 4, size=n)
    rows = np.flatnonzero(mask)
    sku = public["sku"][rows]
    provider = (old[rows] + (fork[rows] // 2) * change[rows]) % 4
    keep = (fork[rows] % 2 == 1) & exceptional[rows, sku]
    fresh = np.where(keep, h[rows, sku], a[rows, provider, sku])
    stale = (np.random.default_rng(seed + 2).random(n) < 0.5) & mask
    archived = h[rows, sku]
    expected = np.where(stale[rows], archived, fresh)
    np.testing.assert_array_equal(extra[0, rows], expected)
    changed = np.zeros(n, dtype=bool)
    changed[rows] = stale[rows] & (archived != fresh)
    return stale, changed


def _check_predictions(choice, start, values, filtered, mass, rows, public, extra):
    """Integrate out the third receipt unless an actual query was allocated."""
    two = filtered["filter"]
    three = two.copy()
    # For each latent fresh response, a fair coin either transmits that
    # response or replaces it with the archived day of the same SKU.
    sku = public["sku"]
    archived = public["h"][np.arange(len(sku)), sku]
    eye = np.eye(4)
    channel = (eye[None, :, :] + eye[archived, :, None]) / 2
    mixed = channel @ mass[np.arange(len(sku)), sku]
    np.testing.assert_allclose(mixed.sum(axis=(1, 2)), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(mixed.sum(axis=1), two, atol=1e-12, rtol=0)
    evidence = mixed[rows, extra[0, rows]]
    total = evidence.sum(axis=1, keepdims=True)
    if not (total > 0).all():
        raise AssertionError("Impossible third receipt")
    three[rows] = evidence / total
    expected = np.stack((two, three))
    if values.shape != expected.shape or values.dtype != np.float64:
        raise ValueError("Invalid posterior pair")
    np.testing.assert_allclose(values, expected, atol=1e-12, rtol=0, equal_nan=False)
    # Require exact choices from the frozen probabilities, even when alternative
    # floating-point summation orders give a slightly different tied maximum.
    predicted = values.argmax(axis=2).T
    actual = choice[..., start : start + 2]
    np.testing.assert_array_equal(actual, np.broadcast_to(predicted, actual.shape))


def verify(public, extra, policy, truth, test=None):
    """Verify the budget, archived answer, four forecasts and internal veto."""
    if test is None:
        from rtm_repair_memodayecho_data import TEST

        test = TEST
    seed, streams, length, *params_test = test
    n = streams * length
    choice = np.asarray(policy["choice"])
    if (
        streams < 4
        or streams % 4
        or length < 1
        or len(public["h"]) != n
        or choice.shape != (2, 3, n, 28)
        or choice.dtype.kind not in "iu"
        or (choice < 0).any()
        or (choice > 3).any()
    ):
        raise ValueError("Expected grouped streams and 28 valid choices")
    mass = check_plan(public, public, length)
    extra = np.asarray(extra)
    rows = np.flatnonzero(public["selected"][0])
    if (
        extra.shape != (1, n)
        or extra.dtype != np.int64
        or (extra < -1).any()
        or (extra > 3).any()
    ):
        raise ValueError("Invalid third receipt codes")
    np.testing.assert_array_equal(extra[0] >= 0, public["selected"][0])
    archived = public["h"][np.arange(n), public["item"]]
    np.testing.assert_array_equal(choice[..., 19], np.broadcast_to(archived, (2, 3, n)))
    for start, key, params in (
        (20, "trainExtra", (1 / 32, 0.1, 0.9)),
        (22, "testExtra", params_test),
    ):
        filtered = _filter(public, streams, length, *params)
        if key == "testExtra":
            mass = joint(public, filtered["prior"], *params[1:])
        _check_predictions(
            choice,
            start,
            np.asarray(policy[key]),
            filtered,
            mass,
            rows,
            public,
            extra,
        )
    # Compare only the two proposed actions. A tie accepts the third receipt.
    posterior = policy["trainExtra"][1]
    a, b = choice[..., 2], choice[..., 1]
    idx = np.arange(n)
    veto = np.where(posterior[idx, a] > posterior[idx, b], a, b)
    np.testing.assert_array_equal(choice[..., 24], veto)
    # Reveal the hidden coin only after reconstructing the frozen controls.
    return _receipts(public, extra, np.asarray(truth["fork"]), seed, streams, length)
