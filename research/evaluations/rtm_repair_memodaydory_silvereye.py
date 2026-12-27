"""SILVEREYE. Exact audit decisions after one-setting or two-setting training."""

import json
from collections import Counter
from itertools import product
from math import comb, fsum

LAWS = ("symmetric", "constant", "difference", "product")
SETTINGS = ((1, 1, 1, -1, 1), (-1, 1, -1, 1, 1))
POLICIES = ("symmetric", "mixture", "map", "oracle")
OBS = tuple(product((-3, -1, 1, 3), repeat=2))  # command means in quarters
TEST_SIZE = 32 * len(OBS)
HIT_DEN = 1024 * TEST_SIZE


def eighths(h):
    """The four source means at h in eighths."""
    a = sum(h)
    return a, a + 2, a + h[3] - h[4], a + 2 * h[1] * h[2]


HISTORIES = Counter(eighths(h) for h in product((-1, 1), repeat=5))


def counts(h, n):
    # For source mean t/8, a noisy positive flag has probability (32 + 3t)/64.
    probs = [32 + 3 * t for t in eighths(h)]
    return [
        tuple(comb(n, k) * p**k * (64 - p) ** (n - k) for p in probs)
        for k in range(n + 1)
    ]


def training(n, design):
    """Joint count likelihoods in law order. Common denominator 64**(2*n)."""
    sizes = {"both": (n, n), "first": (2 * n, 0)}[design]
    tables = [counts(h, k) for h, k in zip(SETTINGS, sizes, strict=True)]
    for a, b in product(*tables):
        yield tuple(x * y for x, y in zip(a, b, strict=True))


def decision(numer, denom, u, v):
    """Source mean numer/denom, command means u/4 and v/4.

    The signed target masses for a negative and a positive audit outcome
    have common denominator 64*denom. The no-audit mass is their sum.
    """
    x, y = (denom - numer) * u, (denom + numer) * v
    neg, pos = 7 * x + y, x + 7 * y
    if abs(neg) + abs(pos) - abs(neg + pos) > 2 * denom:
        return True, 1 if neg >= 0 else -1, 1 if pos >= 0 else -1
    answer = 1 if neg + pos >= 0 else -1
    return False, answer, answer


def coefficients(numer, denom):
    """Sum signed prediction margins over command pairs, affine in true t/8.

    Both checked and unchecked answers can be scored on the same two
    potential audit outcomes. Unchecked answers ignore the outcome.
    """
    intercept = slope = buys = 0
    for u, v in OBS:
        paid, neg, pos = decision(numer, denom, u, v)
        x, y = (7 * neg + pos) * u, (neg + 7 * pos) * v
        intercept += 8 * (x + y)
        slope += y - x
        buys += paid
    return intercept, slope, buys


def scores(weights):
    """Test all true laws with one policy, without access to the actual law."""
    total = sum(weights)
    denom = 8 * total
    squared = [0] * 4
    margins = [0] * 4
    paid = 0
    for values, count in HISTORIES.items():
        numer = sum(t * w for t, w in zip(values, weights, strict=True))
        base, slope, buys = coefficients(numer, denom)
        paid += count * buys
        for i, t in enumerate(values):
            squared[i] += count * (numer - total * t) ** 2
            margins[i] += count * (base + slope * t)
    return [
        (squared[i] / (32 * denom**2), HIT_DEN // 2 + margins[i], paid)
        for i in range(4)
    ]


def collect(n, design, pure):
    total = 64 ** (2 * n)
    rows = []
    samples = list(training(n, design))
    assert all(sum(col) == total for col in zip(*samples, strict=True))
    subsets = [[] for _ in LAWS]
    for weights in samples:
        winner = weights.index(max(weights))
        mixed = scores(weights)
        for i, likelihood in enumerate(weights):
            subsets[i].append((likelihood, winner, likelihood / sum(weights), mixed[i]))
    for policy in POLICIES:
        group = []
        for i, law in enumerate(LAWS):
            hits = buys = identified = 0
            errors, masses = [], []
            for weight, winner, mass, mix in subsets[i]:
                selected = {
                    "symmetric": 0,
                    "oracle": i,
                    "map": winner,
                    "mixture": winner,
                }[policy]
                mse, hit, buy = mix if policy == "mixture" else pure[selected][i]
                identified += weight * (selected == i)
                masses.append(
                    (weight / total)
                    * (mass if policy == "mixture" else int(selected == i))
                )
                errors.append((weight / total) * mse)
                hits += weight * hit
                buys += weight * buy
            # One purchase costs 1/64 or 16 units in the hit numerator per observation.
            assert hits - 16 * buys <= total * (pure[i][i][1] - 16 * pure[i][i][2])
            group.append(
                {
                    "law_accuracy": identified / total,
                    "true_law_mass": fsum(masses),
                    "prior_mse": fsum(errors),
                    "success": hits / (total * HIT_DEN),
                    "buy": buys / (total * TEST_SIZE),
                    "net": (hits - 16 * buys) / (total * HIT_DEN),
                }
            )
        average = {key: fsum(r[key] for r in group) / 4 for key in group[0]}
        for law, row in zip((*LAWS, "all"), [*group, average], strict=True):
            rows.append(
                {
                    "n": n,
                    "design": design,
                    "training_cost": 2 * n / 64,
                    "policy": policy,
                    "law": law,
                    **row,
                }
            )
    return rows


def study():
    pure = [scores(tuple(int(i == j) for i in range(4))) for j in range(4)]
    rows = []
    for n, design in product((0, 2, 8, 32, 64), ("both", "first")):
        rows.extend(collect(n, design, pure))
    return {
        "law_accuracy": "top law, ties by listed order; mixture predicts with full posterior",
        "law_order": LAWS,
        "prior_mse": "mean squared error of E[S|H]",
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
