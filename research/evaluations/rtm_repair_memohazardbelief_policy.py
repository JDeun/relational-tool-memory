"""R7768. Joint forward law over the unseen polarity and a one-check reader state."""

import numpy as np
import rtm_repair_memoallocshift_policy as src

io, PINS = src.io, src.PINS
REG = "3c7e83cc2503f38c58369347f8a26575771e2b32"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memohazardbelief-{label}.json"


DEST = file(7768, "policy")
LOW = np.array([9, 7, 5, 3]) / 40
HAZARD = np.array([0, 0.01, 0.03, 0.06, 0.12])


def update(b, reported, changed):
    # Integer odds ensure exact round-to-even at Bernoulli grid midpoints.
    a, c = (4, 1) if reported else (1, 4)
    if not changed:
        a, c = 10 - a, 10 - c
    den = b * a + (256 - b) * c
    num = 8 * den + 240 * b * a
    q, r = np.divmod(num, den)
    return q + ((2 * r > den) | ((2 * r == den) & (q % 2 == 1)))


def transition(mode):
    if mode not in (0, 1, 2):
        raise ValueError("Missing policy")
    cap = (128, 6, 288)[mode]
    ix = np.arange(2 * cap + 1)
    score = ix - cap
    band = 77 if mode == 0 else 3
    action = np.where(score >= band, 0, np.where(score <= -band, 2, 1))
    events = []
    for reported in (True, False):
        prob = 1 - action * 0.5 if reported else action * 0.5
        for changed in (True, False):
            if mode == 0:
                new = update(ix, reported, changed)
            else:
                step = (3 if changed else -1) * (1 if reported else -1)
                new = np.clip(ix + step, 0, 2 * cap)
            events.append((new, prob, reported, changed))
    return ix, action, events


def propagate(mode, n=96):
    if not 1 <= n <= 96:
        raise ValueError("Incorrect horizon")
    ix, action, events = transition(mode)
    size = len(ix)
    # The action map knows the report but never the true polarity.
    states = np.zeros((4, 5, 2, size))
    states[..., size // 2] = 0.5
    mask = np.eye(3)[action]
    low = LOW[:, None, None]
    hazard = HAZARD[None, :, None, None]
    out = []
    for t in range(n):
        before = states @ mask
        out.append(before[:, :, 0] + before[:, :, 1, ::-1])
        fresh = np.zeros_like(states)
        for dest, q, reported, changed in events:
            pr = np.stack([0.5 - low, low], axis=2)
            if not reported:
                pr = pr[:, :, ::-1]
            weight = (pr if changed else 1 - pr) * q
            np.add.at(fresh.T, dest, (states * weight).T)
        states = (1 - hazard) * fresh + hazard * fresh[:, :, ::-1]
    trace = np.stack(out, 2)
    np.testing.assert_allclose(trace.sum(-1), 1, rtol=0, atol=1e-12)
    return trace


def policy():
    return {
        "mix": np.stack([propagate(j) for j in range(3)], axis=2),
        "low": LOW,
        "hazard": HAZARD,
    }


def report():
    return {
        "run": 7768,
        "registration": REG,
        "sources": [],
        "layout": "Low risk, true flip rate, policy (Bayes, clipped, sum), pre-check time and action relative to truth (choose high, defer to margin, choose low). Estimated hazard is always 1/32.",
    }, policy()


if __name__ == "__main__":
    io.save(DEST, *report())
