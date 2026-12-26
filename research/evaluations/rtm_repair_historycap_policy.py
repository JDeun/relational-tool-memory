"""R6896. Use only sign-invariant historical evidence in a robust threshold rule."""

from fractions import Fraction as F
from math import comb, lcm

import numpy as np
import rtm_repair_uncertain_policy as src

io, PINS = src.io, src.PINS
REG = "903d9e2254ee4c5cff4f9a8f91b640648954bc25"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-historycap-{label}.json"


DEST = file(6896, "policy")


def mass(n, z):
    return [comb(n, k) * (1 + z) ** k * (1 - z) ** (n - k) / 2**n for k in range(n + 1)]


def old(z):
    f = mass(16, z)
    return [(x + y) / 2 for x, y in zip(f, reversed(f), strict=True)]


def allocate():
    a, lo, hi = F(1, 2), F(3, 20), F(7, 20)
    h0, h1 = old(a * lo), old(a * hi)
    plus, independent = mass(20, a * lo), mass(20, F(0))
    groups = {}
    for i, k in np.ndindex(17, 21):
        gain = (
            h0[i]
            * (a * abs(plus[k] - plus[20 - k]) - lo * (plus[k] + plus[20 - k]))
            / 8
        )
        cost = h1[i] * hi * independent[k] / 4
        if gain > 0:
            groups.setdefault(gain / cost, []).append((i, k, gain, cost))
    balance = F(1, 100)
    result = np.full((17, 21), F(0), dtype=object)
    for rate in sorted(groups, reverse=True):
        price = sum(row[3] for row in groups[rate])
        p = min(F(1), balance / price)
        for i, k, _, _ in groups[rate]:
            result[i, k] = p
        balance -= price * p
        if balance == 0:
            break
    if (
        balance != 0
        or not np.array_equal(result, result[::-1])
        or not np.array_equal(result, result[:, ::-1])
    ):
        raise ValueError("Asymmetric or incomplete allocation")
    return result


def report():
    w = allocate()
    denominator = lcm(*(v.denominator for v in w.flat))
    numerators = np.array([str(int(v * denominator)) for v in w.flat]).reshape(w.shape)
    return {
        "run": 6896,
        "registration": REG,
        "sources": [PINS[6895]],
        "limits": [[0.75, 0.85], [0.575, 0.675]],
        "loss": 0.01,
        "layout": "Probability of reversing the weaker answer on conflict only. Rows count historical agreements, columns count fresh agreements. Row symmetry discards historical direction. Exact weights are numerator strings over one denominator.",
    }, {"flip": w.astype(float), "num": numerators, "den": np.asarray(str(denominator))}


if __name__ == "__main__":
    io.save(DEST, *report())
