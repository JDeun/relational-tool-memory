"""R7631. Exact dependence decisions and parity-based response reconstruction."""

from fractions import Fraction
from itertools import product
from math import prod

import numpy as np
from rtm_repair_apimemo_verify import _check

# Integer masses for no error, left only, right only and both sides.
_LAWS = ((14, 1, 1, 4), (2, 1, 1, 0), (9, 3, 3, 1))


def _preference(law):
    """Probability of the mismatch rule using the sample covariance sign."""
    twice = 0
    for events in product(range(4), repeat=4):
        left = sum(e & 1 for e in events)
        right = sum(e >> 1 for e in events)
        cov = 4 * events.count(3) - left * right
        twice += (1 + (cov > 0) - (cov < 0)) * prod(law[e] for e in events)
    return Fraction(twice, 2 * sum(law) ** 4)


def _rates(preference, law):
    # After one replay, exactly the unchecked side can be wrong. Its
    # error mass splits into simultaneous errors and isolated errors.
    clean, single, other, both = (Fraction(n, sum(law)) for n in law)
    if single != other or single + both != Fraction(1, 4):
        raise ValueError("Expected both marginal error rates to be one quarter")
    once = 1 - single - both
    mismatch = once + both
    match = once + single / 3
    adaptive = preference * mismatch + (1 - preference) * match
    random = once + (1 - once) / 4
    restore = (adaptive, clean, once, 1, random, mismatch, match, max(mismatch, match))
    # Only the no-replay policy can leave two wrong records in place.
    parity = list(restore)
    parity[1] += both
    return np.array(restore, float), np.array(parity, float)


def _clean(vote):
    if (
        vote.shape != (2, 32, 8, 4, 14)
        or vote.dtype.kind != "i"
        or vote.min() < -1
        or vote.max() > 1
    ):
        raise ValueError("Expected R7626 signed votes")
    # No right response can enter the left-only channel, and conversely.
    # The blocked channel may vary by prompt but never by ledger.
    for method, pairs in (
        (9, ((0, 1), (2, 3))),
        (10, ((0, 2), (1, 3))),
        (11, ((0, 1), (0, 2), (0, 3))),
    ):
        for a, b in pairs:
            np.testing.assert_array_equal(vote[..., a, method], vote[..., b, method])
    # A ledger-independent choice, or any choice depending on only one
    # side, cancels separately for each task and display in this contrast.
    a, b, c, d = np.moveaxis(vote.astype(np.int64), 3, 0)
    contrast = (a - b) - (c - d)
    np.testing.assert_array_equal(contrast[..., 9:12], 0)
    sign = np.array([1, -1, -1, 1] * 2)
    return 0.5 + (contrast * sign[None, None, :, None]).mean(axis=(1, 2)) / 8


def recount(x):
    clean = _clean(np.asarray(x["vote"]))
    restore = np.empty((3, 3, 8))
    parity = np.empty_like(restore)
    for history, prior in enumerate(_LAWS):
        preference = _preference(prior)
        for now, law in enumerate(_LAWS):
            restore[history, now], parity[history, now] = _rates(preference, law)
    # Each conditional replay rule costs 1.25 calls, since a mismatch
    # occurs with probability 1/4, and a match triggers with probability 1/3.
    calls = np.broadcast_to(
        [1.25, 0, 1, 2, 1.25, 1.25, 1.25, 1.25], restore.shape
    ).copy()
    # Every residual error mask permutes the four equiprobable worlds.
    # Even masks preserve each displayed target and odd masks reverse it.
    # This identity also holds when the reader ties and receives half.
    response = 0.5 + (2 * parity[..., None, None] - 1) * (clean - 0.5)
    np.testing.assert_array_equal(response[..., 9:12], 0.5)
    return {"restore": restore, "parity": parity, "calls": calls, "response": response}


def verify(d, x, z, y):
    """Bypass R7629's per-case allocations and recompute the four measurements."""
    if "runs" in d:
        runs = np.asarray(d["runs"])
        if runs.shape != (32, 2, 2, 3) or np.any(runs[:, :, 0, 1] == runs[:, :, 0, 2]):
            raise ValueError("A replay must distinguish the two original rules")
    result = recount(x)
    _check({key: y[key] for key in result}, result)
    return result


def report():
    import rtm_repair_memodepend_policy as p
    import rtm_repair_memojoin_data as src

    sources = (7623, 7626, 7629, 7630)
    names = (src.DEST, src.file(7626, "policy"), p.DEST, p.file(7630, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for n, path in zip(sources, names, strict=True))
    )
    return {
        "run": 7631,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Exact covariance signs over independent four-case histories. Derive restoration from residual error mass and recover response by balanced parity contrasts.",
    }, result


if __name__ == "__main__":
    import rtm_repair_memodepend_policy as p

    p.io.save(p.file(7631, "verify"), *report())
