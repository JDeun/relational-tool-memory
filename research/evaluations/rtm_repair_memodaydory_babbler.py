"""BABBLER: projection reads preserving full decisions on a reliability grid."""

import json
from fractions import Fraction
from itertools import product
from math import comb, prod

import rtm_repair_memodaydory_pitta as p


def likelihood(observed, means, coefficients):
    """All correlations are in eighths. Each likelihood denominator is 16."""
    return prod(
        8 + x * m * c for x, m, c in zip(observed, means, coefficients, strict=True)
    )


def states():
    for b0, b1, r, c in product(p.SIGNS, p.SIGNS, p.SIGNS, (1, -1, 0)):
        prior = 3 if c else 2
        target = b1 if r == 1 else b0
        signals = (b0, b1, r, r, r, c)
        later = (b1 * (c == 1), b0 * (c == 1), -b1 * (c == -1), -b0 * (c == -1))
        yield prior, target, signals, later


def completions(initial, a, b, multiplicity):
    """a and b denote quarter units. The latent prior denominator is 8*8."""
    observed = (2 * a, 2 * a, 4, 4, 4, 3)
    later = (2 * b,) * 4
    evidence = [
        (multiplicity * prior * likelihood(initial, core, observed), target, axes)
        for prior, target, core, axes in states()
    ]
    for readings in product(p.SIGNS, repeat=4):
        votes = {-1: 0, 1: 0}
        for weight, target, axes in evidence:
            votes[target] += weight * likelihood(readings, axes, later)
        yield readings, *p.full_decision(votes[-1], votes[1])


def initial_groups():
    # The three t reports are exchangeable conditional on R. Permuting them
    # preserves every completion's mass, including all read-order comparisons.
    for x0, x1, j in product(p.SIGNS, repeat=3):
        for n in range(4):
            t = (1,) * n + (-1,) * (3 - n)
            yield (x0, x1, *t, j), comb(3, n)


def evaluate(a, b):
    initial_fixed = adaptive = (0,) * 5
    by_order = dict.fromkeys(p.ORDERS, initial_fixed)
    mass = hits = mismatches = 0
    for initial, multiplicity in initial_groups():
        table = tuple(completions(initial, a, b, multiplicity))
        mass += sum(row[2] for row in table)
        hits += sum(row[3] for row in table)
        fixed, dynamic, errors = p.read_histograms(table, p.ORDERS)
        mismatches += errors * multiplicity
        for order, hist in fixed.items():
            by_order[order] = p.add(by_order[order], hist)
        initial_fixed = p.add(initial_fixed, min(fixed.values(), key=p.cost))
        adaptive = p.add(adaptive, dynamic)
    assert mass == 64 * 16**10
    order = min(by_order, key=lambda key: p.cost(by_order[key]))
    global_fixed = by_order[order]
    assert p.cost(adaptive) <= p.cost(initial_fixed) <= p.cost(global_fixed)
    gain = Fraction(p.cost(initial_fixed) - p.cost(adaptive), mass)
    return {
        "a": Fraction(a, 4),
        "b": Fraction(b, 4),
        "full_accuracy": str(Fraction(hits, mass)),
        "best_global_order": [p.NAMES[i] for i in order],
        "global_fixed": p.summary(global_fixed, mass),
        "initial_fixed": p.summary(initial_fixed, mass),
        "adaptive": p.summary(adaptive, mass),
        "adaptive_savings": gain,
        "adaptive_strictly_better": gain > 0,
        "decision_mismatches": mismatches,
    }


def study():
    rows = {f"{a}{b}": evaluate(a, b) for a, b in product((1, 2, 3), repeat=2)}
    wins = [key for key, row in rows.items() if row["adaptive_strictly_better"]]
    return {"rows": rows, "strict_wins": wins, "strict_count": len(wins)}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
