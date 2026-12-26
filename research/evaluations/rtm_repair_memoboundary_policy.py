"""R7695. Predict switch direction when one observed bit carries no regime information."""

import numpy as np
import rtm_repair_memofactor_data as src
from rtm_repair_memodepend_policy import execute

io, PINS = src.io, src.PINS
REG = "db7ee3453745719dab78616401384d4fa9be4bd9"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoboundary-{label}.json"


DEST = file(7695, "policy")
H = np.array([0.0, 0.02, 0.125, 0.25, 0.5, 0.75, 1.0])
METHODS = (
    "learn direction",
    "stay",
    "known direction",
    "one each",
    "always double",
    "first only",
    "known optimal",
)


def emitted():
    # old world, observed side, regime, measured bit: counts over the coin.
    counts = np.zeros((4, 2, 2, 2), int)
    joint = np.zeros((4, 2, 4), int)
    for i, s, c in np.ndindex(4, 2, 2):
        state = i ^ (2 * c + (c ^ s))
        joint[i, s, state] += 1
        for side in (0, 1):
            counts[i, side, s, (state >> (1 - side)) & 1] += 1
    np.testing.assert_array_equal(counts, 1)
    return counts, joint


def plan(h, n=32):
    if not 0 <= h <= 1 or not n >= 1:
        raise ValueError("Invalid regime")
    # Renewal at every two-observation audit. Block length includes the audit.
    value = np.zeros(n + 1)
    length = np.zeros(n + 1, int)
    timing = np.zeros(n, bool)
    gain = 0.25 * abs(1 - 2 * h) ** np.arange(n)
    block = 0.75 * np.arange(1, n + 1) + np.cumsum(np.r_[0.0, gain[1:]])
    for left in range(1, n + 1):
        scores = block[:left] + value[left - 1 :: -1]
        j = np.flatnonzero(scores >= scores.max() - 1.0e-12)[0]
        length[left] = j + 1
        value[left] = scores[j]
    t = 0
    while t < n:
        timing[t] = True
        t += length[n - t]
    return timing


def policy(d, items):
    responses = execute(items)
    np.testing.assert_array_equal(responses, d["runs"][:, :, 0])
    if np.any(responses[:, :, 1] == responses[:, :, 2]):
        raise ValueError("Need identifiable old inputs")
    counts, joint = emitted()
    audit = np.zeros((len(H), 32, len(METHODS)), bool)
    audit[:, ::3, :3] = True
    audit[:, :, 4] = True
    audit[:, 0, 5] = True
    t = np.arange(32)
    since = t[None, :, None] - np.maximum.accumulate(
        np.where(audit, t[None, :, None], -1), axis=1
    )
    direction = np.ones(audit.shape)
    direction[:, :, 3] = 0
    # Each sign is a transition between two consecutively audited regimes.
    # A tie splits the action equally. No unaudited events are available here.
    law = np.zeros((len(H), 11, 21))
    law[:, 0, 10] = 1.0
    for k, h in enumerate(H):
        audit[k, :, 6] = plan(h)
        since[k, :, 6] = t - np.maximum.accumulate(np.where(audit[k, :, 6], t, -1))
        prob = (1 + (1 - 2 * h) ** 3) / 2
        for j in range(10):
            law[k, j + 1] = np.convolve(law[k, j], [1 - prob, 0, prob], mode="same")
        for m in (2, 6):
            direction[k, :, m] = np.sign((1 - 2 * h) ** since[k, :, m])
        mean = law[k] @ np.sign(np.arange(-10, 11))
        direction[k, :, 0] = np.where(since[k, :, 0] % 2, mean[t // 3], 1.0)
    np.testing.assert_allclose(law.sum(-1), 1.0, atol=1.0e-12, rtol=0)
    return {
        "h": H,
        "methods": np.array(METHODS),
        "audit": audit,
        "since": since,
        "direction": direction,
        "law": law,
        "counts": counts,
        "joint": joint,
        "responses": responses,
    }


def report():
    d = io.load(src.DEST, PINS[7686])
    return {
        "run": 7695,
        "registration": REG,
        "sources": [PINS[7686]],
        "layout": "Hazard, pair and method. Direction is expected signed choice relative to the last verified cause. Law uses completed intervals and a score offset of ten. Each pair uses exactly two observations. Timing differs.",
    }, policy(d, src.factories())


if __name__ == "__main__":
    io.save(DEST, *report())
