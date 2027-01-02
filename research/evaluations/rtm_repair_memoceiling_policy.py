"""R7650. Value of old evidence with known persistence, fixed cost per history."""

from fractions import Fraction

import numpy as np
import rtm_repair_memorecent_policy as recent

io, PINS = recent.io, recent.PINS
REG = "eb7898756cd916002e03d1db811a0b2151ddde72"
METHODS = ("both optimal", "recent optimal", "recent protected", "uniform")
QUARTERS = np.arange(5, dtype=np.int64)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoceiling-{label}.json"


DEST = file(7650, "policy")


def protected(high, low):
    if (
        high.ndim != 1
        or high.shape != low.shape
        or min(high.min(), low.min()) <= 0
        or high.sum() != low.sum()
    ):
        raise ValueError("Expected positive equal-mass likelihoods")
    groups = {}
    for i, (h, l) in enumerate(zip(high, low, strict=True)):
        groups.setdefault(Fraction(int(h), int(l)), []).append(i)
    a = np.zeros(len(low))
    budget = Fraction(int(low.sum()), 4)
    for ratio, idx in sorted(groups.items(), reverse=True):
        if 3 * ratio <= 1 or not budget:
            break
        cost = int(low[idx].sum())
        fraction = min(Fraction(1), budget / cost)
        a[idx] = float(fraction)
        budget -= fraction * cost
    if a @ high < high.sum() / 4 - 1.0e-8 or a @ low > low.sum() / 4 + 1.0e-8:
        raise ArithmeticError("Regime guarantee failed")
    return a


def action(h, l):
    # 3h-l has the same sign as expected gain from selecting checks on mismatches.
    return np.where(3 * h > l, 1.0, np.where(3 * h == l, 0.25, 0.0))


def policy(w):
    if (
        w.shape != (2, 256)
        or w.dtype.kind != "i"
        or (w <= 0).any()
        or not (w.sum(1) == 80**4).all()
    ):
        raise ValueError("Incorrect likelihood rows")
    h, l = w.astype(np.int64)
    # For t=j/4, old likelihood conditional on current H or L is a mixture.
    t = QUARTERS[:, None, None]
    a = (t * h[None, :, None] + (4 - t) * l[None, :, None]) * h
    b = (t * l[None, :, None] + (4 - t) * h[None, :, None]) * l
    rules = np.stack(
        np.broadcast_arrays(action(a, b), action(h, l), protected(h, l), 0.25), -1
    )
    np.testing.assert_array_equal(rules[2, ..., 0], rules[2, ..., 1])
    return {
        "action": rules,
        "weight": w,
        "quarters": QUARTERS,
        "names": np.asarray(METHODS),
    }


def report():
    z = io.load(recent.DEST, PINS[7647])
    return {
        "run": 7650,
        "registration": REG,
        "sources": [PINS[7647]],
        "layout": "Probability of checking after a mismatch, by persistence in quarters, old audit sequence, recent sequence and rule. Matched cost in every history.",
    }, policy(z["historyMass"][:2])


if __name__ == "__main__":
    io.save(DEST, *report())
