"""R7282. Integer-weight certificates for the Qwen slot decision."""

from math import comb, gcd

import numpy as np
import rtm_repair_twosided_policy as prev

io, PINS = prev.io, prev.PINS
REG = "f58a1e6733aec40e59cd5c57e4ceea175c122f62"
SOURCES = (*prev.SOURCES, 7279, 7280)
DEN = 100**16 * 10_000


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-smallmix-{label}.json"


DEST = file(7282, "policy")


def grid(support):
    if (
        support.shape != (4,)
        or not np.array_equal(support, np.unique(support))
        or not np.isin(support, range(82)).all()
    ):
        raise ValueError("Expected four active settings")
    mixes = []
    for d in range(1, 17):
        for a in range(d + 1):
            for b in range(d - a + 1):
                for c in range(d - a - b + 1):
                    row = (a, b, c, d - a - b - c)
                    if gcd(*row) == 1:
                        mixes.append(row)
    return np.array(mixes, dtype=np.int64)


def weights(state):
    if state.shape != (17, 4, 2, 2, 2, 16) or not np.isin(state, range(4)).all():
        raise ValueError("Invalid inspection tree")
    # Combine binomial numerators and integer joint error probabilities before
    # assigning the weight to each final orientation. Includes the factor 1/5
    # for the rate, 1/10 for the initial state, 1/2 for the first input.
    joint = np.zeros((17, 2, 2), object)
    for j in range(5):
        z = 16 - 4 * j
        law = np.array([[80 - z, z], [z, 20 - z]], dtype=object)
        for k in range(17):
            joint[k] += law * (comb(16, k) * (2 * z) ** k * (100 - 2 * z) ** (16 - k))
    path = (
        joint[:, None, None, :, :, None]
        * np.array([7, 1, 1, 1], object)[None, :, None, None, None, None]
    )
    freq = np.stack([((state == i) * path).sum((0, 1, 2, 3, 4)) for i in range(4)])
    if not (freq.sum(0) == DEN).all():
        raise ValueError("Missing measure")
    return freq


def report():
    idx, f, mass, options = prev.inputs()
    policy = io.load(prev.DEST, PINS[7279])
    support = np.flatnonzero(policy["slotMix"][0] > 1)
    d, w = prev.payoff(idx, f["state"], f["raw"][0], mass, options, True)
    freq = weights(f["state"])
    np.testing.assert_allclose(freq.astype(float) / DEN / 256, w, atol=1e-14, rtol=0)
    return {
        "run": 7282,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "denominator": str(DEN),
        "layout": "Qwen only. Integer frequency numerators by final state and slot. Doubled total margins on eight tickets per slot. Candidate weights on four active settings.",
    }, {
        "support": support,
        "grid": grid(support),
        "payoff": d,
        "numerator": freq.astype(str),
        "counts": policy["slot"][0],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
