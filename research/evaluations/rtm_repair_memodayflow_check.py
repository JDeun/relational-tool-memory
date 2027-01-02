"""Independent delivery stream reconstruction and causal two-state filtering."""

from itertools import product
from operator import index

import numpy as np
from rtm_repair_memotwofetch_recount import _questions


def _rebuild(seed, streams, length, switch, low, high):
    """Recreate the matched SQL alternatives and choose one per order."""
    n = streams * length
    rows = np.arange(n)
    rng = np.random.default_rng(seed)
    a = rng.integers(4, size=(n, 4, 8))
    old = rng.integers(4, size=n)
    special = rng.integers(4, size=(n, 8)) == 0
    shifts = rng.integers(1, 4, size=(n, 8))
    original = a[rows, old]
    h = (original + shifts * special) % 4
    switched = (old + rng.integers(1, 4, size=n)) % 4
    other = a[rows, switched]
    alternatives = np.stack((original, h, other, np.where(special, h, other)), axis=1)

    rng = np.random.default_rng(seed + 1)
    initial = rng.integers(2, size=streams)
    flips = rng.random((streams, length - 1)) < switch
    changed = rng.integers(2, size=n)
    u = rng.random(n)
    item = 4 + rng.integers(4, size=n)
    korean = rng.integers(2, size=n)
    state = np.empty((streams, length), dtype=np.int64)
    age = np.zeros_like(state)
    state[:, 0] = initial
    for t in range(1, length):
        state[:, t] = state[:, t - 1] ^ flips[:, t - 1]
        age[:, t] = np.where(flips[:, t - 1], 0, age[:, t - 1] + 1)
    state = state.ravel()
    keep = u < np.where(state, high, low)
    fork = 2 * changed + keep
    days = alternatives[rows, fork]
    target = days[rows, item]
    previous = np.full((streams, length), -1, dtype=np.int64)
    previous[:, 1:] = target.reshape(streams, length)[:, :-1]
    probes = np.empty((n, 2), dtype=np.int64)
    receipts = np.empty_like(probes)
    for start in range(0, n, 512):
        section = slice(start, start + 512)
        probes[section], receipts[section], _ = _questions(
            a[section], h[section], days[section]
        )
    return {
        "a": a,
        "h": h,
        "item": item,
        "korean": korean,
        "probes": probes,
        "receipts": receipts,
        "previous": previous.ravel(),
    }, {
        "target": target,
        "state": state,
        "fork": fork,
        "exception": special[rows, item],
        "age": age.ravel(),
    }


def _likelihood(public, low, high):
    """Joint likelihood of observed receipts and each possible target day.

    First sum over supplier pairs at fixed retention. Factors independent of
    the hidden regime and day cancel when normalizing the filter.
    """
    a, h = public["a"], public["h"]
    probes, receipts, item = (public[k] for k in ("probes", "receipts", "item"))
    rows = np.arange(len(h))
    mass = np.zeros((len(h), 2, 4), dtype=np.int64)
    for old, now, keep in product(range(4), range(4), range(2)):
        match = h == a[:, old]
        # Relative day likelihood .75/(1/12) = 9, relative supplier
        # likelihood .5/(.5/3) = 3 for a stable provider.
        weight = 9 ** match.sum(1) * (3 if old == now else 1)
        outcome = np.where(~match, h, a[:, now]) if keep else a[:, now]
        agrees = (np.take_along_axis(outcome, probes, axis=1) == receipts).all(1)
        mass[rows, keep, outcome[rows, item]] += weight * agrees
    mix = np.array([[1 - low, low], [1 - high, high]], dtype=np.float64)
    return mix @ mass


def _filter(public, streams, length, switch, low, high):
    """Use the last order's feedback at the start of the next order only."""
    joint = _likelihood(public, low, high).reshape(streams, length, 2, 4)
    previous = public["previous"].reshape(streams, length)
    transition = np.array(
        [[1 - switch, switch], [switch, 1 - switch]], dtype=np.float64
    )
    reset = np.full((streams, 2), 0.5)
    feedback = blind = reset
    prior = np.empty((streams, length))
    outputs = {
        key: np.empty((streams, length, 4))
        for key in ("filter", "static", "noFeedback")
    }

    def normalize(x):
        total = x.sum(axis=1, keepdims=True)
        if (total <= 0).any():
            raise AssertionError("Unreachable observation")
        return x / total

    for t in range(length):
        if t:
            past = joint[:, t - 1]
            seen = np.take_along_axis(past, previous[:, t, None, None], axis=2)[..., 0]
            feedback = normalize(feedback * seen) @ transition
            blind = normalize(blind * past.sum(axis=2)) @ transition
        prior[:, t] = feedback[:, 1]
        for key, belief in (
            ("filter", feedback),
            ("static", reset),
            ("noFeedback", blind),
        ):
            forecast = np.einsum("sz,szd->sd", belief, joint[:, t])
            outputs[key][:, t] = normalize(forecast)
    return {
        "prior": prior.ravel(),
        **{key: arr.reshape(-1, 4) for key, arr in outputs.items()},
    }


def verify(panel, seed, streams, length, switch, low, high, forecast=None):
    """Verify the public stream and optional forecasts, then return grading data."""
    seed, streams, length = map(index, (seed, streams, length))
    if streams <= 0 or length <= 0 or not all(0 <= p <= 1 for p in (switch, low, high)):
        raise ValueError(
            "Invalid stream size or transition and retention probabilities"
        )
    public, truth = _rebuild(seed, streams, length, switch, low, high)
    for key, expected in public.items():
        if panel[key].dtype != np.int64:
            raise TypeError(f"Expected int64 for {key}")
        np.testing.assert_array_equal(panel[key], expected, err_msg=key)
    if "label" in panel:
        np.testing.assert_array_equal(panel["label"], truth["target"], err_msg="label")
    if forecast is not None:
        for key, expected in _filter(
            public, streams, length, switch, low, high
        ).items():
            actual = forecast[key]
            if actual.shape != expected.shape or actual.dtype != np.float64:
                raise ValueError(f"Invalid {key} shape or dtype")
            np.testing.assert_allclose(
                actual, expected, atol=1e-12, rtol=0, equal_nan=False, err_msg=key
            )
    return truth
