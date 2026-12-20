"""R6038. Exact cost limits for eight-item groups and the shared deferral pool."""

import json
from fractions import Fraction
from itertools import product
from math import comb, prod


def _group(numerator):
    """Enumerate all ordered outcomes for both signs of physical role times event.

    Zero is a successful loop. Signs -1 and +1 are AB and BA. The first
    failure is recovered by the extra probe and is never itself a prediction.
    Averaging over the two orientations makes the always-BA rule uninformative.
    """
    weight = unchecked = copy = perfect = ignore = 0
    for orientation in (-1, 1):
        ba = numerator if orientation == 1 else 14 - numerator
        counts = {0: 6, 1: ba, -1: 14 - ba}
        preferred = 1 if ba > 7 else -1
        for path in product((0, -1, 1), repeat=8):
            mass = prod(counts[value] for value in path)
            weight += mass
            failures = [value for value in path if value]
            if not failures:
                continue
            first = failures[0]
            rest = failures[1:]
            unchecked += mass * len(rest)
            copy += mass * rest.count(-first)
            perfect += mass * rest.count(-preferred)
            ignore += mass * rest.count(-1)
    if weight != 2 * 20**8:
        raise ArithmeticError("Incomplete orientation or state support")
    return {
        k: Fraction(x, weight)
        for k, x in (
            ("unchecked", unchecked),
            ("first", copy),
            ("perfect", perfect),
            ("ignore", ignore),
        )
    }


def _pool(budget):
    """Expected numbers of deferred failures and probes used on successes."""
    deferred = unused = total = 0
    for n in range(193):
        weight = comb(192, n) * 7**n * 3 ** (192 - n)
        total += weight
        deferred += weight * max(n - budget, 0)
        unused += weight * max(budget - n, 0)
    if (
        total != 10**192
        or deferred - unused != (Fraction(7, 10) * 192 - budget) * total
    ):
        raise ArithmeticError("Malformed failure pool")
    return Fraction(deferred, total), Fraction(unused, total)


def report():
    """Return a JSON-ready theoretical diagnostic, independent of fitted outputs."""
    numerators = (1, 5, 9, 13)
    groups = [_group(q) for q in numerators]
    pools = {b: _pool(b) for b in (40, 56, 68, 80)}
    # Every policy uses exactly 80 probes in addition to the 384 loop or
    # single-endpoint probes. A surplus probe has no benefit but is still paid.
    fee = Fraction(6, 100) * (384 + 80)
    hold = Fraction(65, 100)
    # Each q occurs in six low-penalty groups, three per family. In groups
    # without sharing, the fixed sender check chooses conversion in either
    # branch and fails on AA or BB, which together carry probability .30.
    all_errors = {
        method: 6 * sum(g[method] for g in groups)
        for method in ("first", "perfect", "ignore")
    }
    no_share_error = 8 * Fraction(3, 10)
    strong_errors = 6 * (groups[0]["first"] + groups[3]["first"]) + 12 * no_share_error

    def cost(errors, budget):
        return (fee + errors + hold * pools[budget][0]) / 384

    costs = {key + "40": cost(x, 40) for key, x in all_errors.items()}
    costs.update(
        first56=cost(all_errors["first"], 56),
        strong68=cost(strong_errors, 68),
        none80=cost(24 * no_share_error, 80),
    )
    gains = {k: costs["first40"] - costs[k] for k in ("first56", "strong68", "none80")}
    upper = costs["first40"] - costs["perfect40"]
    return {
        "q": [q / 14 for q in numerators],
        "qNumerators": list(numerators),
        "statesPerOrientation": 3**8,
        "perGroup": {key: [float(g[key]) for g in groups] for key in groups[0]},
        "deferred": {str(b): float(row[0]) for b, row in pools.items()},
        "surplus": {str(b): float(row[1]) for b, row in pools.items()},
        "feePerTarget": float(fee / 384),
        "cost": {k: float(v) for k, v in costs.items()},
        "perfectSavingUpper": float(upper),
        "reallocationSaving": {k: float(v) for k, v in gains.items()},
        "perfectMinusReallocation": {k: float(v - upper) for k, v in gains.items()},
        "firstVsIgnoreSaving": float(costs["ignore40"] - costs["first40"]),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
