"""GIMBAL. Exact h estimation from fixed mixes of fresh and repeated checks."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb

# Uniform prior. Sensor error is in eighths and reversal rate in quarters.
STATES = tuple(product((1, 2, 3), range(5)))
IGNORE = tuple(Q(h - 2, 4) ** 2 for _, h in STATES)


def kernel(a, h):
    """Integer masses for single (0, 1) /32 and paired (00, mixed, 11) /256."""
    b = 8 - a
    single = ((4 - h) * b + h * a, (4 - h) * a + h * b)
    # One polarity draw per pair. Both orders of disagreement have mass ab/64.
    paired = ((4 - h) * b**2 + h * a**2, 8 * a * b, (4 - h) * a**2 + h * b**2)
    return single, paired


def histograms(singles, pairs):
    """Yield counts (ones, mixed, elevens) and mass numerators in STATES order."""
    laws = [kernel(a, h) for a, h in STATES]
    for ones in range(singles + 1):
        single = [
            comb(singles, ones) * x ** (singles - ones) * y**ones for (x, y), _ in laws
        ]
        for mixed in range(pairs + 1):
            for elevens in range(pairs - mixed + 1):
                zeros = pairs - mixed - elevens
                ways = comb(pairs, mixed) * comb(pairs - mixed, elevens)
                yield (
                    (ones, mixed, elevens),
                    [
                        s * ways * x**zeros * y**mixed * z**elevens
                        for s, (_, (x, y, z)) in zip(single, laws, strict=True)
                    ],
                )


def posterior(mass):
    return Q(sum(h * m for (_, h), m in zip(STATES, mass, strict=True)), 4 * sum(mass))


def summarize(risk):
    half = [r for (_, h), r in zip(STATES, risk, strict=True) if h == 2]
    return {"risk": risk, "mean": sum(risk) / len(risk), "half": sum(half) / len(half)}


def design(singles, pairs):
    total = 32**singles * 256**pairs
    mass = [0] * len(STATES)
    losses = [Q(0)] * len(STATES)
    improvement = Q(0)
    for _, weights in histograms(singles, pairs):
        estimate = posterior(weights)
        improvement += sum(weights) * (estimate - Q(1, 2)) ** 2
        for i, ((_, h), weight) in enumerate(zip(STATES, weights, strict=True)):
            mass[i] += weight
            losses[i] += weight * (estimate - Q(h, 4)) ** 2
    if any(m != total for m in mass):
        raise ArithmeticError("Histogram mass")
    if sum(losses) + improvement != total * sum(IGNORE):
        raise ArithmeticError("Posterior variance decomposition")
    risk = [loss / total for loss in losses]
    by_state = list(zip(risk, IGNORE, strict=True))
    return {
        "budget": singles + 2 * pairs,
        "singles": singles,
        "pairs": pairs,
        **summarize(risk),
        "vsIgnore": {
            "lower": sum(r < b for r, b in by_state),
            "equal": sum(r == b for r, b in by_state),
            "higher": sum(r > b for r, b in by_state),
        },
    }


def optima(rows):
    """Keep all mean-risk ties. At budget two no mixed design exists."""
    pure = [r for r in rows if not (r["singles"] and r["pairs"])]
    mixed = [r for r in rows if r["singles"] and r["pairs"]]

    def best(group):
        minimum = min(r["mean"] for r in group)
        return [r["pairs"] for r in group if r["mean"] == minimum]

    winners = best(rows)
    pure_winners = best(pure)
    return {
        "budget": rows[0]["budget"],
        "bestPairs": winners,
        "bestPurePairs": pure_winners,
        "bestMixedPairs": best(mixed) if mixed else [],
        "mixedBeatsPure": not set(winners).intersection(pure_winners)
        if mixed
        else None,
    }


def run():
    rows, winners = [], []
    for budget in (2, 4, 8, 16):
        group = [design(budget - 2 * p, p) for p in range(budget // 2 + 1)]
        rows.extend(group)
        winners.append(optima(group))
    return {
        "experiment": "GIMBAL",
        "environments": [{"a": Q(a, 8), "h": Q(h, 4)} for a, h in STATES],
        "ignore": summarize(IGNORE),
        "rows": rows,
        "optima": winners,
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, default=str, separators=(",", ":")))
