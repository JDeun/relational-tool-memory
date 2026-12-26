"""MENKAR. Infer device linkage from paired disagreements, independent of targets."""

import json
from fractions import Fraction as Q
from math import fsum

N = (0, 128, 1024, 8192)
DEN = 5000


def disagreements():
    # Given S, each independent J gives mismatch probabilities 4/50 or 10/50.
    # Sharing J instead makes the sensor input common, marginally uniform.
    independent = (Q(4, 50) ** 2 + Q(10, 50) ** 2) / 2
    common = (Q(1, 50) ** 2 + Q(13, 50) ** 2) / 2
    return independent, (independent + common) / 2


def pmf(n, x):
    """Scale the binomial mode to 1 and recur outwards for stable tails."""
    y = DEN - x
    mode = (n + 1) * x // DEN
    weights = [0.0] * (n + 1)
    weights[mode] = 1.0
    for i in range(mode, 0, -1):
        weights[i - 1] = weights[i] * (i * y / ((n - i + 1) * x))
    for i in range(mode, n):
        weights[i + 1] = weights[i] * ((n - i) * x / ((i + 1) * y))
    total = fsum(weights)
    return [w / total for w in weights]


def index(a, b, hard=False):
    """Integer likelihoods, equal priors, break both kinds of ties upward."""
    if hard:
        return 64 if b >= a else 0
    return (128 * b + a + b) // (2 * (a + b))


def bins(n, hard=False):
    """Conditional PMFs of posterior index 0..64 for eta=0 and eta=1."""
    if not 0 <= n <= 8192:
        raise ValueError("expected 0..8192 calibration histories")
    x, y = (int(q * DEN) for q in disagreements())
    p, q = pmf(n, x), pmf(n, y)
    # The combinatorial factors cancel. Use exact integer likelihoods up
    # through the first count in the top bin, then monotonicity suffices.
    a, b = (DEN - x) ** n, (DEN - y) ** n
    groups = [[] for _ in range(65)]
    for k in range(n + 1):
        j = index(a, b, hard)
        if j == 64:
            groups[64].extend(range(k, n + 1))
            break
        groups[j].append(k)
        if k < n:
            a = a // (DEN - x) * x
            b = b // (DEN - y) * y
    result = [(fsum(p[k] for k in g), fsum(q[k] for k in g)) for g in groups]
    if any(abs(fsum(side) - 1) > 1e-14 for side in zip(*result, strict=True)):
        raise ArithmeticError("conditional mass")
    return result


def study():
    result = {"disagreement": [float(q) for q in disagreements()], "rows": {}}
    for n in N:
        hard = bins(n, True)
        hit0, hit1 = hard[0][0], hard[64][1]
        error0, error1 = hard[64][0], hard[0][1]
        result["rows"][n] = {
            "hit": (hit0 + hit1) / 2,
            "error": (error0 + error1) / 2,
            "hit_by_eta": [hit0, hit1],
            "error_by_eta": [error0, error1],
            "cost": n / 128,
        }
    return result


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
