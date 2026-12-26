"""SHROUD. Exact finite calibration for a two-observation decision tree.

A single bit means no call. In 'left/right', the first observation selects
the branch. One bit stops there, two bits select by the second observation.
A returned 1 reverses the semantic guess. Only the intersection count in
independent calibration cases is sampled. There are no device observations.
"""

import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import comb

SEMANTIC = F(1, 4)
DRIFT = F(3, 8)
COST = F(1, 64)
ALPHA = F(1, 40)
FIRST = "0/1"
CANDIDATE = "01/1"
X_VALUES = (F(0), F(1, 32), F(3, 32), F(1, 4))
SIZES = (8, 32, 128, 512, 2048)


def trees():
    branches = ("0", "1", "00", "01", "10", "11")
    return ("0", "1", *(a + "/" + b for a, b in product(branches, repeat=2)))


def decision(tree, z1=None, z2=None):
    if "/" not in tree:
        return int(tree), 0
    branch = tree.split("/")[z1]
    if len(branch) == 1:
        return int(branch), 1
    return int(branch[z2]), 2


def channel(d):
    """P(Z1,Z2 | D=d). The second sensor may reuse the first sensor's error."""
    masses = Counter()
    for first, copy, fresh in product((0, 1), repeat=3):
        probability = F((3, 1)[first] * (1, 3)[copy] * (7, 1)[fresh], 128)
        masses[d ^ first, d ^ (first if copy else fresh)] += probability
    return masses


def score(tree, x):
    """Return exact utility and expected calls for fixed x=P(E=1,D=1)."""
    if not 0 <= x <= SEMANTIC:
        raise ValueError("Infeasible association")
    joint = ((1 - SEMANTIC - DRIFT + x, DRIFT - x), (SEMANTIC - x, x))
    hits = calls = F(0)
    for d in (0, 1):
        for (z1, z2), p in channel(d).items():
            flip, requests = decision(tree, z1, z2)
            # flip = E xor D iff correct. Calls depend on D but not E given D.
            hits += p * joint[flip ^ d][d]
            calls += p * (joint[0][d] + joint[1][d]) * requests
    return hits - COST * calls, calls


@dataclass(frozen=True)
class Line:
    intercept: F
    slope: F
    calls: F

    def value(self, x):
        return self.intercept + self.slope * x

    def worst(self):
        return min(self.intercept, self.value(SEMANTIC))


def line(tree):
    lo, calls = score(tree, F(0))
    hi, other = score(tree, SEMANTIC)
    if calls != other:
        raise ArithmeticError("D marginal changed")
    return Line(lo, (hi - lo) / SEMANTIC, calls)


def choose(lines, x=None):
    """If x is omitted, maximize the minimum over all feasible couplings."""

    def rank(tree):
        item = lines[tree]
        value = item.worst() if x is None else item.value(x)
        return -value, item.calls, tree

    return min(lines, key=rank)


def superiority(lines, controls):
    """Intersect strict half-spaces. Both preregistered endpoints are interior."""
    target = lines[CANDIDATE]
    lower, upper = F(0), SEMANTIC
    for tree in controls:
        other = lines[tree]
        slope = target.slope - other.slope
        if slope > 0:
            lower = max(lower, (other.intercept - target.intercept) / slope)
        elif slope < 0:
            upper = min(upper, (other.intercept - target.intercept) / slope)
        elif target.intercept <= other.intercept:
            raise ArithmeticError("Dominated at every coupling")
    if not 0 < lower < upper < SEMANTIC:
        raise ArithmeticError("Expected an interior open interval")
    return lower, upper


def binomial(n, p):
    """Integer mass numerators with one common denominator, including p=0."""
    if n < 0 or not 0 <= p <= 1:
        raise ValueError("Invalid binomial")
    a = p.numerator
    b = p.denominator - a
    denominator = p.denominator**n
    weights = [comb(n, k) * a**k * b ** (n - k) for k in range(n + 1)]
    if sum(weights) != denominator:
        raise ArithmeticError("Probability mass changed")
    return weights, denominator


def switch_limits(n, lower, upper):
    """Inclusive count limits for the two *strict*, inclusive-tail tests.

    At the lower null boundary the right tail must be below alpha.
    At the upper null boundary the left tail must be below alpha.
    An empty interval means that no observed count authorizes a switch.
    """
    low_weights, low_total = binomial(n, lower)
    high_weights, high_total = binomial(n, upper)
    lo, hi = n + 1, -1
    right = left = 0
    for k in range(n + 1):
        right += low_weights[n - k]
        left += high_weights[k]
        if right * ALPHA.denominator < low_total * ALPHA.numerator:
            lo = n - k
        if left * ALPHA.denominator < high_total * ALPHA.numerator:
            hi = k
    return lo, hi


def summarize(selected, denominator, values, controls):
    counts = {tree: mass for tree, mass in sorted(selected.items()) if mass}
    if sum(counts.values()) != denominator:
        raise ArithmeticError("Missing decision probability")
    expected = sum(values[tree] * mass for tree, mass in counts.items()) / denominator
    threshold = max(values[t] for t in controls)
    changed = {t: m for t, m in counts.items() if t != FIRST}
    return {
        "selection": {t: m / denominator for t, m in counts.items()},
        "switch": sum(changed.values()) / denominator,
        "harmfulVsFirst": sum(
            m for t, m in changed.items() if values[t] < values[FIRST]
        )
        / denominator,
        "notStrictlyAboveAllControls": sum(
            m for t, m in changed.items() if values[t] <= threshold
        )
        / denominator,
        "expectedNet": float(expected),
        "expectedNetExact": str(expected),
    }


def finite(n, lines, controls, interval):
    lo, hi = switch_limits(n, *interval)
    plug = [choose(lines, min(SEMANTIC, F(k, n))) for k in range(n + 1)]
    trials = {}
    for x in X_VALUES:
        weights, total = binomial(n, x)
        point = Counter()
        conservative = Counter()
        for k, mass in enumerate(weights):
            point[plug[k]] += mass
            conservative[CANDIDATE if lo <= k <= hi else FIRST] += mass
        values = {t: item.value(x) for t, item in lines.items()}
        trials[str(x)] = {
            "point": summarize(point, total, values, controls),
            "conservative": summarize(conservative, total, values, controls),
        }
    return {
        "switchCounts": [lo, hi] if lo <= hi else None,
        "minimumCountForLowerTest": lo,
        "maximumCountForUpperTest": hi,
        "byIntersection": trials,
    }


def report():
    lines = {tree: line(tree) for tree in trees()}
    if len(lines) != 38:
        raise ArithmeticError("Missing decision tree")
    independent = choose(lines, SEMANTIC * DRIFT)
    robust = choose(lines)
    controls = (FIRST, independent, "0", "1")
    interval = superiority(lines, controls)
    if interval != (F(7, 1888), F(9, 160)):
        raise ArithmeticError("Incorrect switching interval")
    worst = lines[robust].worst()
    if max(item.value(interval[1]) for item in lines.values()) != worst:
        raise ArithmeticError("No matching upper bound for randomized policies")
    by_x = {}
    for x in X_VALUES:
        values = {}
        for t, item in lines.items():
            net, calls = score(t, x)
            if net != item.value(x) or calls != item.calls:
                raise ArithmeticError("Affine score check failed")
            values[t] = net
        best = choose(lines, x)
        by_x[str(x)] = {
            "best": best,
            "oracleNet": str(values[best]),
            "independentNet": str(values[independent]),
            "robustNet": str(values[robust]),
            "candidateNet": str(values[CANDIDATE]),
            "treeNet": {t: str(v) for t, v in values.items()},
        }
    return {
        "independent": independent,
        "robust": robust,
        "worstNet": str(worst),
        "candidate": CANDIDATE,
        "strictInterval": [str(x) for x in interval],
        "oneSidedAlpha": str(ALPHA),
        "calls": {t: str(v.calls) for t, v in lines.items()},
        "knownParameters": by_x,
        "calibration": {str(n): finite(n, lines, controls, interval) for n in SIZES},
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
