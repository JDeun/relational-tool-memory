"""WOODQUAIL. Compare projection policies on a grid of signal strengths."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import prod

import rtm_repair_memodaydory_greenfinch as g

LEVELS = (1, 2, 3)
LIMITS = (2, 3)


def latent(a, b, b0, b1, r, c):
    """Use only GREENFINCH's target and directions. Means are in eighths."""
    _, answer, signs = g.case(b0, b1, r, c)
    strengths = (2 * a, 2 * a, 4, 4, 4, 3, 2 * b, 2 * b, 2 * b, 2 * b)
    means = tuple(x * y for x, y in zip(signs, strengths, strict=True))
    return (3 if c else 2), answer, means


def likelihood(reports, means):
    return prod(8 + x * y for x, y in zip(reports, means, strict=True))


def complete(prefix, states):
    partial = [
        (prior * likelihood(prefix, means[: g.PREFIX]), answer, means[g.PREFIX :])
        for prior, answer, means in states
    ]
    table = {}
    for tail in product(g.SIGNS, repeat=len(g.NAMES)):
        counts = {-1: 0, 1: 0}
        for weight, answer, means in partial:
            counts[answer] += weight * likelihood(tail, means)
        table[tail] = (counts[-1], counts[1])
    return table


def witness(table, names, left):
    """Recover an optimal tree for a single example by explicit branching."""
    masses = tuple(map(sum, zip(*table.values(), strict=True)))
    answer, best = g.decision(masses)
    tree = answer
    if left:
        for i, name in enumerate(names):
            children = {}
            hits = 0
            for sign in g.SIGNS:
                sub = {
                    bits[:i] + bits[i + 1 :]: scores
                    for bits, scores in table.items()
                    if bits[i] == sign
                }
                score, children[sign] = witness(
                    sub, names[:i] + names[i + 1 :], left - 1
                )
                hits += score
            if hits > best:
                tree = {"read": name, "branches": children}
                best = hits
    return best, tree


def compare(a, b, examples):
    states = [
        latent(a, b, *bits) for bits in product(g.SIGNS, g.SIGNS, g.SIGNS, (1, -1, 0))
    ]
    fixed = Counter()
    initial = Counter()
    adaptive = Counter()
    total = full_hits = 0
    for prefix in product(g.SIGNS, repeat=g.PREFIX):
        table = complete(prefix, states)
        mass = sum(map(sum, table.values()))
        total += mass
        full_hits += sum(g.decision(pair)[1] for pair in table.values())
        subsets, scores = g.frontier(table)
        fixed.update(subsets)
        for k in LIMITS:
            best = max((s for s in subsets if len(s) <= k), key=subsets.get)
            initial[k] += subsets[best]
            adaptive[k] += scores[k]
            if scores[k] > subsets[best] and k not in examples:
                hits, tree = witness(table, g.NAMES, k)
                assert hits == scores[k]
                examples[k] = {
                    "combination": f"{a}{b}",
                    "prefix": prefix,
                    "initial_subset": [g.NAMES[i] for i in best],
                    "initial": Q(subsets[best], mass),
                    "adaptive": Q(hits, mass),
                    "tree": tree,
                }
    assert total == 64 * 16 ** (g.PREFIX + len(g.NAMES))
    assert full_hits == fixed[tuple(range(len(g.NAMES)))]
    budgets = {}
    for k in LIMITS:
        best = max((s for s in fixed if len(s) <= k), key=fixed.get)
        assert fixed[best] <= initial[k] <= adaptive[k] <= full_hits
        budgets[k] = {
            "fixed": Q(fixed[best], total),
            "fixed_subset": [g.NAMES[i] for i in best],
            "initial": Q(initial[k], total),
            "adaptive": Q(adaptive[k], total),
            "gain": Q(adaptive[k] - initial[k], total),
        }
    return {
        "a": Q(a, 4),
        "b": Q(b, 4),
        "full_accuracy": Q(full_hits, total),
        "budgets": budgets,
    }


def study():
    examples = {}
    rows = {f"{a}{b}": compare(a, b, examples) for a, b in product(LEVELS, repeat=2)}
    wins = {
        k: [key for key, row in rows.items() if row["budgets"][k]["gain"] > 0]
        for k in LIMITS
    }
    return {
        "rows": rows,
        "wins": wins,
        "counts": {k: len(wins[k]) for k in LIMITS},
        "examples": {k: examples.get(k) for k in LIMITS},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
