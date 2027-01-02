"""SUNSTONE. Infer channel noise from past relationships, without inspecting D."""

import json
from fractions import Fraction as Q
from functools import cache
from math import comb

import rtm_repair_memodaydory_parallax as p
from rtm_repair_memodaydory_parallax import t


def alignment(histories, minimum):
    total = kept = signal = 0
    for (pos, _), (neg, _) in histories:
        n = pos + neg
        total += n
        if abs(pos - neg) >= minimum * n:
            kept += n
            signal += abs(pos - neg)
    return Q(kept, total), Q(signal, kept)


def mismatch(c, strength):
    # Independent residual flips have correlation 48/50 given agreement.
    return (1 - strength * Q(24, 25) * (1 - 2 * c)) / 2


def likelihood(n, count, strength):
    return tuple(
        comb(n, count) * x**count * (1 - x) ** (n - count)
        for x in (mismatch(c, strength) for c in p.RATES)
    )


def simulate(n, strength, choose):
    weighted = [Q(0)] * len(p.RATES)
    probabilities = [Q(0)] * len(p.RATES)
    mse = 0
    for i in range(n + 1):
        likelihoods = likelihood(n, i, strength)
        post = sum(c * w for c, w in zip(p.RATES, likelihoods, strict=True)) / sum(
            likelihoods
        )
        ends = choose(post)
        for j, (c, w) in enumerate(zip(p.RATES, likelihoods, strict=True)):
            weighted[j] += w * p.realize(ends, c)[-1]
            probabilities[j] += w
            mse += w * (post - c) ** 2
    if set(probabilities) != {1}:
        raise ArithmeticError("missing calibration outcomes")
    return mse / len(p.RATES), weighted


def study():
    bins, joint, _, scale = t.inputs()
    rows = t.data(bins, joint)
    mass = len(bins) * scale ** (t.N + 2)
    if sum(t.pool(pair)[0] for pair in rows) != mass:
        raise ArithmeticError("past mass")
    options = [p.options(pair) for pair in rows]

    @cache
    def choose(c):
        return p.select(options, mass, c)

    best = [p.realize(choose(c), c)[-1] for c in p.RATES]
    prior = p.mean(p.RATES)
    baseline = [p.realize(choose(prior), c)[-1] for c in p.RATES]
    results = []
    for name, (coverage, rho) in (
        ("all", alignment(rows, 0)),
        ("strong", alignment(rows, Q(1, 2))),
        ("source", (Q(1), Q(1))),
    ):
        for n in p.AUDITS:
            mse, nets = simulate(n, rho, choose)
            if any(x > limit for x, limit in zip(nets, best, strict=True)):
                raise ArithmeticError("outperformed known rate")
            if p.mean(nets) < p.mean(baseline):
                raise ArithmeticError("negative information value")
            gain = [x - y for x, y in zip(nets, baseline, strict=True)]
            results.append(
                {
                    "method": name,
                    "kept": n,
                    "rho": rho,
                    "coverage": coverage,
                    "seen": n / (p.AGREE * coverage),
                    "mse": mse,
                    "net": p.mean(nets),
                    "gain": p.mean(gain),
                    "by_rate_gain": gain,
                }
            )
    return {
        "study": "SUNSTONE",
        "rates": p.RATES,
        "histories": len(rows),
        "rows": results,
        "unit": "Archive acquisition costs excluded; prediction net includes optional pair and natural probe. Seen counts all inspected contexts.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
