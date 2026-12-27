"""PITTA: shortest zero-disagreement reads of a full binary Bayes decision."""

import json
from fractions import Fraction
from functools import cache
from itertools import permutations, product
from math import prod

SIGNS = (-1, 1)
NAMES = ("V0", "V1", "W0", "W1")
ORDERS = tuple(permutations(range(len(NAMES))))


def latent_events():
    for b0, b1, r, c in product(SIGNS, SIGNS, SIGNS, (1, -1, 0)):
        target = b1 if r == 1 else b0
        prior = 2 if c == 1 else 1
        core = (b0, b1, r, r, r, c)
        v = (b1, b0) if c == 1 else (0, 0)
        w = (-b1, -b0) if c == -1 else (0, 0)
        yield prior, target, core, v + w


def likelihood(observed, means):
    return prod(16 + 9 * x * s for x, s in zip(observed, means, strict=True))


def full_decision(negative, positive):
    return (
        (1 if positive >= negative else -1),
        negative + positive,
        max(negative, positive),
    )


def completions(initial):
    """All completions have positive mass, including the irrelevant axes."""
    evidence = [
        (prior * likelihood(initial, means), target, later)
        for prior, target, means, later in latent_events()
    ]
    for readings in product(SIGNS, repeat=len(NAMES)):
        votes = {-1: 0, 1: 0}
        for weight, target, later in evidence:
            votes[target] += weight * likelihood(readings, later)
        answer, mass, correct = full_decision(votes[-1], votes[1])
        yield readings, answer, mass, correct


def cost(hist):
    return sum(i * n for i, n in enumerate(hist))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def read_histograms(table, orders):
    """Optimize a tree conditional on one initial observation.

    A node consists of all complete rows consistent with the reads so far.
    Fixed orders may stop but never skip a position and continue. Adaptive
    nodes minimize the sum of child costs using the true joint masses.
    """
    width = len(table[0][0])
    policy = {}

    @cache
    def visit(indices, order, depth):
        answer = table[indices[0]][1]
        if all(table[i][1] == answer for i in indices):
            mass = sum(table[i][2] for i in indices)
            return (0,) * depth + (mass,) + (0,) * (width - depth)
        best = None
        choices = order[:1] if order is not None else range(width)
        for j in choices:
            left = tuple(i for i in indices if table[i][0][j] < 0)
            right = tuple(i for i in indices if table[i][0][j] > 0)
            if not left or not right:
                continue  # Previously read. A new axis always has both signs.
            tail = order[1:] if order is not None else None
            candidate = add(visit(left, tail, depth + 1), visit(right, tail, depth + 1))
            if best is None or cost(candidate) < cost(best):
                best = candidate
                policy[indices, order] = j
        assert best is not None
        return best

    root = tuple(range(len(table)))
    fixed = {order: visit(root, order, 0) for order in orders}
    adaptive = visit(root, None, 0)
    mass = sum(row[2] for row in table)
    assert sum(adaptive) == mass
    assert all(sum(hist) == mass and hist[0] == adaptive[0] for hist in fixed.values())
    assert cost(adaptive) <= min(map(cost, fixed.values()))
    mismatches = 0
    for order, expected in [*fixed.items(), (None, adaptive)]:
        actual = [0] * (width + 1)
        for row in table:
            node, tail, reads = root, order, 0
            while (node, tail) in policy:
                j = policy[node, tail]
                node = tuple(i for i in node if table[i][0][j] == row[0][j])
                reads += 1
                if tail is not None:
                    assert j == tail[0]
                    tail = tail[1:]
            mismatches += table[node[0]][1] != row[1]
            actual[reads] += row[2]
        assert tuple(actual) == expected
    assert not mismatches
    visit.cache_clear()
    return fixed, adaptive, mismatches


def summary(hist, total):
    assert sum(hist) == total
    fractions = [Fraction(n, total) for n in hist]
    return {
        "mean_reads": Fraction(cost(hist), total),
        "read_histogram": fractions,
        "zero_reads": fractions[0],
        "all_reads": fractions[-1],
    }


def study():
    empty = (0,) * (len(NAMES) + 1)
    by_order = dict.fromkeys(ORDERS, empty)
    initial_order = adaptive = empty
    total = hits = mismatches = 0
    for initial in product(SIGNS, repeat=6):
        table = tuple(completions(initial))
        total += sum(row[2] for row in table)
        hits += sum(row[3] for row in table)
        fixed, optimal, errors = read_histograms(table, ORDERS)
        mismatches += errors
        for order, hist in fixed.items():
            by_order[order] = add(by_order[order], hist)
        initial_order = add(initial_order, min(fixed.values(), key=cost))
        adaptive = add(adaptive, optimal)
    assert total == 32**11
    best = min(by_order, key=lambda key: cost(by_order[key]))
    assert cost(adaptive) <= cost(initial_order) <= cost(by_order[best])
    return {
        "full_accuracy": Fraction(hits, total),
        "best_global_order": [NAMES[i] for i in best],
        "global_fixed": summary(by_order[best], total),
        "initial_fixed": summary(initial_order, total),
        "adaptive": summary(adaptive, total),
        "adaptive_strictly_better": cost(adaptive) < cost(initial_order),
        "adaptive_savings": Fraction(cost(initial_order) - cost(adaptive), total),
        "global_orders_tested": len(by_order),
        "decision_mismatches": mismatches,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
