"""R1550. Bounds on trusting or ignoring a received answer without inversion."""

from fractions import Fraction

import numpy as np
import rtm_age_audit_channel_ceiling as cap
import torch
from rtm_trust_receipt_exact import dyadic

UNIT = cap.UNIT


def fixed(p, r, y):
    # Sum squared errors before averaging. Choose a constant coefficient in [0,1].
    (base, reply), scale = dyadic(np.stack([p, r]))
    residual = base - scale * np.asarray(y, dtype=object)
    delta = reply - base
    a = int(delta @ delta)
    b = int(residual @ delta)
    c = int(residual @ residual)
    alpha = Fraction(min(max(-b, 0), a), a) if a else Fraction(0)
    cost = (c + alpha * (2 * b + a * alpha)) / (scale**2)
    assert cost >= 0
    return alpha, cost


def down(p, y):
    result = np.empty(p.shape, dtype=np.int64)
    for i in np.ndindex(p.shape):
        u, d = float(p[i]).as_integer_ratio()
        result[i] = ((u - int(y[i[:-1]]) * d) ** 2 * UNIT) // (d * d)
    return result


def bounds(p, r, y):
    assert p.shape == r.shape == (*y.shape, 2)
    low = np.minimum(down(p, y), down(r, y))
    history = np.zeros_like(low)
    for i in range(len(y)):
        for bit in range(2):
            _, loss = fixed(p[i, :, bit], r[i, :, bit], y[i])
            # Only the history sum is used for the paired comparisons.
            total = loss.numerator * UNIT // loss.denominator
            n = len(y[i])
            each, rem = divmod(total, n)
            history[i, :, bit] = each
            history[i, :rem, bit] += 1
    assert (low.sum(1) <= history.sum(1)).all()
    return {"site": low, "history": history}


def run():
    _, p, _, y, _, _ = cap.score.load(cap.experiment.SOURCE)
    oracle = bounds(p["noCheck"], p["received"], y.astype(int))
    upper = {k: cap.upward(v, y) for k, v in p.items()}
    results = {}
    for mode, cost in oracle.items():
        results[mode] = {
            name: {k: cap.report((v - cost)[sl]) for k, v in upper.items()}
            for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128)))
        }
    return {
        "run": 1550,
        "newTargets": 0,
        "source": cap.experiment.SOURCE,
        "bounds": results,
        "denominator": str(4096 * UNIT),
        "uniformDenominator": str(16 * 4096 * UNIT),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cap.experiment.seal.b.decoder.print_report(run())
