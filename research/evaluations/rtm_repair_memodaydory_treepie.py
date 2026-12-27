"""TREEPIE. Repeated reports can share a hidden orientation error."""

import json
from fractions import Fraction as Q
from math import comb

MARGINAL = Q(1, 8)
FIXED = (Q(0), Q(1, 16), Q(1, 8))
ODDS = 27


def jitter(f):
    """Find the independent per-report error for the fixed marginal."""
    assert 0 <= f <= MARGINAL
    q = (MARGINAL - f) / (1 - 2 * f)
    assert f * (1 - q) + (1 - f) * q == MARGINAL
    return q


def masses(n, negatives, f):
    """Joint probabilities for C=+ and C=- and the given negative count."""
    q = jitter(f)
    p = comb(n, negatives) * q**negatives * (1 - q) ** (n - negatives)
    r = comb(n, negatives) * q ** (n - negatives) * (1 - q) ** negatives
    return (
        ODDS * ((1 - f) * p + f * r) / (ODDS + 1),
        ((1 - f) * r + f * p) / (ODDS + 1),
    )


def evaluate(n, actual, assumed):
    """Evaluate an assumed posterior with respect to the actual count law."""
    correct = negative = brier = total = Q(0)
    for k in range(n + 1):
        a, b = masses(n, k, actual)
        if a + b == 0:
            continue
        pos, neg = masses(n, k, assumed)
        prob = neg / (pos + neg)
        if neg > pos:
            correct += b
            negative += b
        else:
            correct += a
        brier += a * prob**2 + b * (1 - prob) ** 2
        total += a + b
    assert total == 1
    pos, neg = masses(n, n, assumed)
    return {
        "accuracy": correct,
        "negative_accuracy": negative * (ODDS + 1),
        "brier": brier,
        "posterior_negative_if_all_negative": neg / (pos + neg),
    }


def limit(f):
    # Infinite reports identify the device-oriented sign because q < 1/2.
    # Even when this sign is negative, the likelihood ratio is only (1-f)/f.
    # For f=0 use the posterior directly to avoid dividing by zero.
    p = (1 - f) / (1 - f + ODDS * f)
    return {"max_posterior_negative": p, "can_choose_negative": p > Q(1, 2)}


def study():
    # With a fresh device at every step the marginal channel is IID for all f.
    fresh = {n: evaluate(n, Q(0), Q(0)) for n in range(1, 10)}
    shared = {}
    for f in FIXED:
        rows = {}
        for n, baseline in fresh.items():
            exact = evaluate(n, f, f)
            iid = evaluate(n, f, Q(0))
            assert exact["accuracy"] >= iid["accuracy"]
            assert exact["brier"] <= iid["brier"]
            if n == 1 or f == 0:
                assert exact == iid == baseline
            rows[n] = {"exact": exact, "assume_iid": iid}
        shared[str(f)] = {"jitter": jitter(f), "limit": limit(f), "counts": rows}
    return {
        "never_choose_negative_from_f": Q(1, ODDS + 1),
        "fresh": fresh,
        "shared": shared,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))
