"""Independent replay of the R6039–6045 inspection budget and feature timing."""

import numpy as np


def _error(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    if actual.shape != expected.shape:
        raise ValueError(f"expected {expected.shape}, received {actual.shape}")
    err = float(np.max(np.abs(actual - expected.astype(np.float64))))
    if not np.isfinite(err) or err > 1e-12:
        raise ValueError(f"trace audit failed with maximum error {err}")
    return err


def _rejections(state):
    """Replay both possible actions and check the resulting observations."""
    first = np.zeros(state.shape[:-1], dtype=np.int64)
    shared = np.zeros_like(first)
    separate = np.zeros_like(first)
    for current in np.moveaxis(state, -1, 0):
        # Separate inspection reveals only the source before conversion.
        attempted = 1 + current // 2
        rejected = attempted != current
        separate += rejected
        observed = np.where(rejected, 0, attempted)

        # Under sharing, the round trip precedes the first source lookup.
        failed = current // 2 != current % 2
        inspect = failed & (first == 0)
        first[inspect] = 1 + current[inspect] // 2
        wrong = failed & (first != current)
        shared += wrong
        inferred = np.where(failed, np.where(wrong, 3 - first, first), 0)
        if not np.array_equal(inferred, observed):
            raise ValueError("inspection paths returned different directions")
    return shared, separate


def verify(state, high, choices, pair, rates):
    """Reconstruct all stream costs and pooled status rates from the decisions."""
    state, high, choices = map(np.asarray, (state, high, choices))
    w, n = state.shape[:2]
    if state.shape != (w, n, 24, 8) or high.shape != (n, 192):
        raise ValueError("invalid stream shape")
    if choices.shape != (2, choices.shape[1], w, n, 24) or choices.dtype != np.bool_:
        raise ValueError("invalid decision table")
    for data in (state, high):
        if data.dtype.kind not in "iu" or np.any((data < 0) | (data > 3)):
            raise ValueError("invalid endpoint state")

    shared, separate = _rejections(state)
    rejected = np.where(choices, shared, separate).sum(axis=-1)
    # A shared group consumes one extra check even if all round trips pass.
    remaining = 80 - choices.sum(axis=-1)
    deferred = np.zeros_like(remaining)
    silent = np.zeros_like(remaining)
    for tools in (high[:, :96], high[:, 96:]):
        for current in tools.T:
            failed = current // 2 != current % 2
            inspect = failed & (remaining > 0)
            remaining -= inspect
            deferred += failed & ~inspect
            # Only the selected failures receive a directed conversion.
            actual = np.broadcast_to(current, inspect.shape)[inspect]
            if np.any(1 + actual // 2 != actual):
                raise ValueError("wrong high-cost conversion")
    # Unused checks go to successful cases and still incur the full fee.
    exact = 384 - rejected - silent - deferred
    status = np.stack((exact, rejected, silent, deferred), axis=-1)
    fractions = status.mean(axis=-2) / 384
    cost = (rejected + 0.65 * deferred + 0.06 * 464) / 384
    return max(_error(pair, cost), _error(rates, fractions))


def check_features(keys, counts, x, encode):
    """Change withheld directions, including at the decision time, on eight streams."""
    keys, counts, x = map(np.asarray, (keys, counts, x))
    if keys.ndim != 3 or keys.shape[1:] != (24, 3) or len(keys) < 8:
        raise ValueError("invalid key shape")
    if not np.isin(keys, (0, 1)).all():
        raise ValueError("keys must be binary")
    if counts.shape != (len(keys), 24, 2) or np.any(counts < 0):
        raise ValueError("invalid direction counts")
    if not np.isfinite(counts).all() or np.any(counts.sum(axis=-1) > 8):
        raise ValueError("invalid number of failures")
    if x.ndim != 3 or x.shape[:2] != keys.shape[:2] or not np.isfinite(x).all():
        raise ValueError("invalid features")
    ids = np.linspace(0, len(keys) - 1, 8, dtype=int)
    k, c, expected = keys[ids], counts[ids], x[ids]
    err = _error(encode(k.copy(), c.copy()), expected)
    # Rotate the three counts AB, BA, success. No feasible integer triple
    # summing to eight is invariant under this rotation.
    triple = np.concatenate((c, 8 - c.sum(axis=-1, keepdims=True)), axis=-1)
    for shift in (1, 2):
        alternate = np.roll(triple, shift, axis=-1)[..., :2]
        for t in range(24):
            changed = c.copy()
            changed[:, t:] = alternate[:, t:]
            result = np.asarray(encode(k.copy(), changed))
            if result.shape != expected.shape:
                raise ValueError("encoding shape changed")
            err = max(err, _error(result[:, : t + 1], expected[:, : t + 1]))
    return err
