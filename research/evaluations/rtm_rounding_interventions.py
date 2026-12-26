"""R5768. Exact probe budgets for eight native decimal policies."""

import decimal
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, pairwise, product
from pathlib import Path

import numpy as np
from rtm_carry_online_budget_confirmation_source_frontier import store_results

REG = "2d595269b737475fb230750ef52589569924930d"
DEST = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "rtm-autoresearch-5768-rounding-budget.json"
)
MODES = (
    decimal.ROUND_DOWN,
    decimal.ROUND_UP,
    decimal.ROUND_CEILING,
    decimal.ROUND_FLOOR,
    decimal.ROUND_HALF_EVEN,
    decimal.ROUND_HALF_DOWN,
    decimal.ROUND_HALF_UP,
    decimal.ROUND_05UP,
)
INPUTS = tuple(
    f"{sign}{d}.{f}" for sign, d, f in product(("", "-"), (0, 1, 2, 5), (2, 5, 8))
)
RATES = (F(1, 8), F(1, 2), F(9, 10), F(99, 100))
FEE = F(1, 50)
KEYS = ("run", "registration", "modes", "inputs", "rates", "fee")


def observe(mode, text):
    context = decimal.Context(prec=16, rounding=mode)
    number = decimal.Decimal(text)
    result = context.quantize(number, decimal.Decimal(1))
    bit = abs(int(result)) - abs(int(number))
    if bit not in (0, 1):
        raise ArithmeticError("Not a neighboring integer")
    return str(result), bit


def table():
    rows = [observe(m, x) for m in MODES for x in INPUTS]
    shape = (len(MODES), len(INPUTS))
    return tuple(np.array(items).reshape(shape) for items in zip(*rows, strict=True))


def design(bits):
    """Keep the first input for each distinct binary response column."""
    n = len(bits)
    if bits.ndim != 2 or n < 2 or not np.isin(bits, (0, 1)).all():
        raise ValueError("Expected binary probe matrix")
    representatives = {}
    for j, column in enumerate(bits.T):
        key = tuple(column.tolist())
        representatives.setdefault(key, j)
    probes = tuple(representatives.values())
    if len(np.unique(bits, axis=0)) != n:
        raise ValueError("Indistinguishable causes")
    support = tuple(range(n))

    def split(state, j):
        return tuple(tuple(i for i in state if bits[i, j] == b) for b in (0, 1))

    @lru_cache(None)
    def visit(state):
        if len(state) == 1:
            return (0, -1)
        return min(
            (1 + max(visit(a)[0], visit(b)[0]), j)
            for j in probes
            for a, b in (split(state, j),)
            if a and b
        )

    depth, first = visit(support)
    fixed = next(
        subset
        for length in range(depth, len(probes) + 1)
        for subset in combinations(probes, length)
        if len(np.unique(bits[:, subset], axis=0)) == n
    )
    return probes, depth, first, fixed


def solve(bits, probes, prior, fee=FEE):
    """Unnormalized Bayes costs. Only transitions with two possible replies are useful."""
    n = len(prior)
    if sum(prior) != 1 or min(prior) <= 0 or n != len(bits):
        raise ValueError("Expected a positive probability for every mode")

    @lru_cache(None)
    def best(state, budget):
        mass = sum(prior[i] for i in state)
        error = mass - max(prior[i] for i in state)
        optimum = (error, F(0), -1, error)
        if budget and len(state) > 1:
            for j in probes:
                branches = [
                    tuple(i for i in state if bits[i, j] == b) for b in range(2)
                ]
                if not all(branches):
                    continue
                left, right = (best(part, budget - 1) for part in branches)
                count = mass + left[1] + right[1]
                err = left[3] + right[3]
                optimum = min(optimum, (err + fee * count, count, j, err))
        return optimum

    return tuple(best(tuple(range(n)), k) for k in range(6))


def report():
    results, bits = table()
    probes, depth, first, fixed = design(bits)
    values = []
    for rate in RATES:
        outcomes = []
        for m in range(8):
            weights = tuple(rate if j == m else (1 - rate) / 7 for j in range(8))
            opt = solve(bits, probes, weights)
            assert opt[0][0] == 1 - rate
            for row in opt:
                assert row[0] == row[3] + FEE * row[1]
            assert all(a[0] >= b[0] for a, b in pairwise(opt))
            outcomes.append(opt)
        values.append(outcomes)
    exact = np.asarray(values, dtype=str)
    costs = np.asarray(values, dtype=float)
    means = costs[..., [0, 1, 3]].mean(axis=1)
    starts = costs[..., 2].astype(int)
    return {
        "run": 5768,
        "registration": REG,
        "modes": MODES,
        "inputs": INPUTS,
        "rates": list(map(str, RATES)),
        "fee": float(FEE),
        "calls": bits.size,
        "uniqueColumns": len(probes),
        "fixedDepth": len(fixed),
        "fixed": list(fixed),
        "adaptiveDepth": depth,
        "first": first,
        "depthPrediction": 3 < depth <= len(fixed) <= 5,
        "means": means.tolist(),
        "stops": (starts == -1).sum(axis=1).tolist(),
        "axes": {
            "means": "rate, budget 0 to 5, mean loss / probes / classification error",
            "exact": "rate, old mode, budget, loss / probes / first action (-1 stop) / classification error",
            "bits": "mode, probe; 1 when magnitude rounds up",
        },
    }, {
        "results": results,
        "bits": bits,
        "probes": probes,
        "fixed": fixed,
        "exact": exact,
        "firstAction": starts,
        "means": means,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
