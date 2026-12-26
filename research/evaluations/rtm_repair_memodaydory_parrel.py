"""PARREL. Tool-level association of semantic error and copied observations.

At fixed tool rates, the two noise bits are independent of the true error
bit E. Classify their pair as both correct, both wrong or different. The
two disagreement directions have equal probability at both copying rates.
Thus the error count and the three category totals suffice. After mixing
tools they need not be independent. Every policy is evaluated under the
same full-history distribution, even when its own fit discards information.
"""

import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import comb

import rtm_repair_memodaydory_rowlock as rowlock

# Error numerators over 16. Noise categories over 128 at r=0 and 7/8:
# (9+3r,1+3r,6-6r)/16. Disagreement is split evenly at prediction time.
ERROR = (3, 6)
NOISE = ((72, 8, 48), (93, 29, 6))
DEN = 16 * 128
SIZES = (0, 1, 2, 4, 8, 16, 32)
SIGN = (-3, 0, 3)  # four times the prior correlation
METHODS = (
    "joint",
    "marginalMeans",
    "independent",
    "reversed",
    "firstOnly",
    "disagreementOnly",
)


def histories(n):
    """Yield j and the two integer likelihoods with all count multiplicities."""
    for j in range(n + 1):
        reduced = tuple(comb(n, j) * d**j * (128 - d) ** (n - j) for _, _, d in NOISE)
        totals = [0, 0]
        full = []
        for w in range(n - j + 1):
            g = n - j - w
            multiplicity = comb(n, j) * comb(n - j, w)
            weights = tuple(multiplicity * a**g * b**w * d**j for a, b, d in NOISE)
            totals[0] += weights[0]
            totals[1] += weights[1]
            full.append(weights)
        if tuple(totals) != reduced:
            raise ArithmeticError("Insufficient coarsened mass")
        yield j, reduced, full


def error_counts(n):
    for k in range(n + 1):
        yield tuple(comb(n, k) * p**k * (16 - p) ** (n - k) for p in ERROR)


def posterior(errors, noise, delta):
    """Unnormalized weights in low-low, low-high, high-low, high-high order."""
    x, y = errors
    a, b = noise
    return (
        x * a * (4 + delta),
        x * b * (4 - delta),
        y * a * (4 - delta),
        y * b * (4 + delta),
    )


def factor(weights):
    """Remove the dependence only *after* updating both marginals."""
    a, b, c, d = weights
    return ((a + b) * (a + c), (a + b) * (b + d), (c + d) * (a + c), (c + d) * (b + d))


def predictive(weights):
    """Masses [00,E=0/1, 01,E=0/1, 11,E=0/1]; 10 duplicates 01."""
    a, b, c, d = weights
    low0, low1 = 13 * a + 10 * c, 3 * a + 6 * c
    high0, high1 = 13 * b + 10 * d, 3 * b + 6 * d
    return (
        72 * low0 + 93 * high0,
        8 * low1 + 29 * high1,
        24 * low0 + 3 * high0,
        24 * low1 + 3 * high1,
        8 * low0 + 29 * high0,
        72 * low1 + 93 * high1,
    )


def _branch(a, b, c, d, allow_second):
    """Conditional reward scaled by 64, still weighted by the first reading."""
    low, high = a + c, b + d
    stop = rowlock.SCALE * max(low, high)
    if allow_second:
        ask = rowlock.SCALE * (max(a, b) + max(c, d)) - low - high
        if ask > stop:
            return str(int(b > a)) + str(int(d > c)), ask
    return str(int(high > low)), stop


def policy(cells, allow_second=True):
    """ROWLOCK tree syntax. Ties prefer stopping, then keeping the answer."""
    a, b, c, d, e, f = cells
    left, u = _branch(a, b, c, d, allow_second)
    right, v = _branch(c, d, e, f, allow_second)
    low, high = a + 2 * c + e, b + 2 * d + f
    if u + v - low - high <= rowlock.SCALE * max(low, high):
        return str(int(high > low))
    return left + "/" + right


def score(tree, cells):
    """Hits, first requests and additional requests, in prediction mass units."""
    a, b, c, d, e, f = cells
    rows = (((a, b), (c, d)), ((c, d), (e, f)))
    branches = tree.split("/")
    hits = first = second = 0
    for z, row in enumerate(rows):
        branch = branches[z] if len(branches) == 2 else tree
        for t, pair in enumerate(row):
            hits += pair[int(branch[t] if len(branch) == 2 else branch)]
            if len(branches) == 2:
                first += sum(pair)
            if len(branch) == 2:
                second += sum(pair)
    return hits, first, second


def _zero():
    return [0] * 6


def _record(acc, choices, cells, history_mass):
    reference = choices[0]
    for (by_tree, changed), tree in zip(acc, choices, strict=True):
        bucket = by_tree[tree]
        for i, x in enumerate(cells):
            bucket[i] += x
        if tree != reference:
            changed[tree] += history_mass


def _summarize(acc, denominator):
    expected = denominator * DEN
    reports = {}
    for name, (by_tree, changed) in zip(METHODS, acc, strict=True):
        hits = first = second = total = 0
        distribution = {}
        for tree, cells in sorted(by_tree.items()):
            h, u, v = score(tree, cells)
            mass = sum(cells) + cells[2] + cells[3]
            total += mass
            distribution[tree] = float(F(mass, expected))
            hits += h
            first += u
            second += v
        if total != expected or not 0 <= second <= first <= total:
            raise ArithmeticError("Invalid integrated prediction mass")
        value = rowlock.Value(F(hits, total), F(first, total), F(second, total))
        if name == "joint":
            reference = value
        summary = value.public(reference)
        summary.update(
            cost=float((value.first + value.second) * rowlock.COST),
            differentTree=float(F(sum(changed.values()), denominator)),
            strictLoss=value.net < reference.net,
            treeProbability=distribution,
        )
        reports[name] = summary
    return reports


def study(n):
    if n < 0:
        raise ValueError("Negative sample count")
    acc = {delta: [(defaultdict(_zero), Counter()) for _ in METHODS] for delta in SIGN}
    error_mass = list(error_counts(n))
    groups = 0
    for _, reduced, full in histories(n):
        for errors in error_mass:
            coarse = {
                delta: policy(predictive(posterior(errors, reduced, delta)))
                for delta in SIGN
            }
            for noise in full:
                groups += 1
                weights = {delta: posterior(errors, noise, delta) for delta in SIGN}
                cells = {d: predictive(w) for d, w in weights.items()}
                exact = {d: policy(c) for d, c in cells.items()}
                for d in SIGN:
                    counts = weights[d]
                    mean_rule = policy(predictive(factor(counts)))
                    if d == 0 and mean_rule != exact[d]:
                        raise ArithmeticError("Independent posterior did not factor")
                    choices = (
                        exact[d],
                        mean_rule,
                        exact[0],
                        exact[-d],
                        policy(cells[d], False),
                        coarse[d],
                    )
                    _record(acc[d], choices, cells[d], sum(counts))
    if groups != (n + 1) * comb(n + 2, 2):
        raise ArithmeticError("Unexpected number of calibration count combinations")
    return {str(F(d, 4)): _summarize(acc[d], 16 * DEN**n) for d in SIGN}


def report():
    by_size = {str(n): study(n) for n in SIZES}
    associated = [(n, str(F(d, 4))) for n in SIZES for d in SIGN if d]
    comparison = {}
    for name in METHODS[1:]:
        cases = [by_size[str(n)][key][name] for n, key in associated]
        comparison[name] = {
            "strictLosses": sum(x["strictLoss"] for x in cases),
            "ties": sum(not x["strictLoss"] for x in cases),
            "allStrict": all(x["strictLoss"] for x in cases),
        }
    return {
        "costPerRequest": str(rowlock.COST),
        "errorRates": [str(F(p, 16)) for p in ERROR],
        "copyRates": ["0", "7/8"],
        "noiseCountsPer128": NOISE,
        "associatedCases": len(associated),
        "versusJointForNonzeroCorrelation": comparison,
        "bySize": by_size,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
