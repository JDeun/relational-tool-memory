"""Exact causal delivery forecasts with and without delayed target feedback."""

from operator import index

import numpy as np


def _codes(panel, key, shape, lo, hi):
    array = np.asarray(panel[key])
    if (
        array.shape != shape
        or array.dtype.kind not in "iu"
        or (array < lo).any()
        or (array > hi).any()
    ):
        raise ValueError(f"Invalid {key} codes")
    return array.astype(np.int64, copy=False)


def _normalize(mass, observation):
    total = mass.sum(axis=-1, keepdims=True)
    if not (total > 0).all():
        raise ValueError(f"Contradictory {observation}")
    return mass / total


def _evidence(a, h, item, probes, receipts, rates):
    """Joint mass of the receipts and each target day, given low or high.

    The selected probe IDs are fixed by the public history and first receipt.
    They supply no additional independent observation about the hidden state.
    """
    old, now, keep = np.indices((4, 4, 2)).reshape(3, 32)
    n = len(a)
    rows = np.arange(n)[:, None]
    world = np.arange(32)
    match = a == h[:, None]
    # Omit only common constants, preserving relative likelihood across states.
    weight = np.where(match, 9, 1).prod(axis=2, dtype=np.int64)[:, old]
    weight *= np.where(old == now, 3, 1)
    days = np.where(
        (~match[:, old]) & (keep == 1)[None, :, None], h[:, None], a[:, now]
    )
    for question in range(2):
        seen = days[rows, world, probes[:, question, None]]
        weight *= seen == receipts[:, question, None]
    target = days[rows, world, item[:, None]]
    counts = np.zeros((n, 2, 4), dtype=np.int64)
    np.add.at(counts, (rows, keep, target), weight)
    return counts[:, :1] * (1 - rates) + counts[:, 1:] * rates


def estimate(panel, length, switch, low, high):
    """Predict each target day using only public histories and received evidence.

    Histories are contiguous within each stream. The full prior for order t
    conditions on the delayed target at t-1, then applies the Markov transition.
    No-feedback updates on the past two-probe observations alone. Static starts
    from the fair state prior for each order. All three use the current probes.
    """
    if isinstance(length, (bool, np.bool_)) or index(length) <= 0:
        raise ValueError("Stream length must be a positive integer")
    length = index(length)
    params = np.asarray([switch, low, high], dtype=float)
    if (
        params.shape != (3,)
        or not np.isfinite(params).all()
        or ((params < 0) | (params > 1)).any()
    ):
        raise ValueError("Expected valid transition and retention probabilities")
    switch = params[0]
    rates = params[1:, None]
    n = len(panel["a"])
    a = _codes(panel, "a", (n, 4, 8), 0, 3)
    h = _codes(panel, "h", (n, 8), 0, 3)
    item = _codes(panel, "item", (n,), 4, 7)
    probes = _codes(panel, "probes", (n, 2), 0, 3)
    receipts = _codes(panel, "receipts", (n, 2), 0, 3)
    previous = _codes(panel, "previous", (n,), -1, 3)
    if (probes[:, 0] == probes[:, 1]).any():
        raise ValueError("Repeated diagnostic SKU")
    if not np.array_equal(previous == -1, np.arange(n) % length == 0):
        raise ValueError("Expected -1 exactly at stream starts")

    likelihood = np.empty((n, 2, 4))
    for start in range(0, n, 1024):
        part = slice(start, start + 1024)
        likelihood[part] = _evidence(
            a[part], h[part], item[part], probes[part], receipts[part], rates
        )
    static = _normalize(likelihood.sum(axis=1), "probe observations")
    prior = np.empty(n)
    forecasts = np.empty((n, 2, 4))
    # Advance all streams at the same offset. The last may be a partial prefix.
    streams = np.arange(0, n, length)
    state = np.full((len(streams), 2, 2), 0.5)
    joint = None
    for t in range(min(length, n)):
        rows = streams[streams + t < n] + t
        if joint is not None:
            # Condition the previous joint belief on the delayed day exactly
            # once. Reusing a new independent retention coin would double-count.
            full = joint[np.arange(len(rows)), 0, :, previous[rows]]
            probes_only = joint[: len(rows), 1].sum(axis=-1)
            posterior = _normalize(
                np.stack((full, probes_only), axis=1), "delayed target"
            )
            state = (1 - switch) * posterior + switch * posterior[..., ::-1]
        prior[rows] = state[:, 0, 1]
        joint = state[..., None] * likelihood[rows, None]
        forecasts[rows] = _normalize(joint.sum(axis=2), "state and probe observations")
    return {
        "filter": forecasts[:, 0],
        "static": static,
        "noFeedback": forecasts[:, 1],
        "prior": prior,
    }
