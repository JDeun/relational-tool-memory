"""Enumerate all finite histories and information classes from docs/paired-evidence.md."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from unittest import TestCase

BITS = (0, 1)


def call(s, u, h, x):
    return h ^ x ^ s[u]


def sample(s, edge, h, x):
    u, v = edge
    return (call(s, u, h, 0), x, call(s, v, h, x))


def relation(observed):
    p, x, q = observed
    return p ^ x ^ q


def marginal(history):
    return tuple(tuple(sorted(column)) for column in zip(*history, strict=True))


def answer(s, h):
    return call(s, 2, h, call(s, 0, h, 0))


def optimum(table):
    return Fraction(
        sum(max(outcomes.values()) for outcomes in table.values()),
        sum(sum(outcomes.values()) for outcomes in table.values()),
    )


def histories():
    for a, b, c, x, y, order0, order1 in product(BITS, repeat=7):
        s = (a, b, c)
        left = tuple(sample(s, (0, 1), h ^ order0, x) for h in BITS)
        right = tuple(sample(s, (1, 2), h ^ order1, y) for h in BITS)
        yield s, left, right


class PairedEvidence(TestCase):
    def test_hidden_composition(self):
        groups = [defaultdict(Counter) for _ in range(5)]
        for s, left, right in histories():
            target = answer(s, 0)
            self.assertEqual(target, answer(s, 1))
            self.assertEqual(target, relation(left[0]) ^ relation(right[0]))
            keys = [
                (marginal(left), marginal(right)),
                (left, marginal(right)),
                (marginal(left), right),
                (left, right),
                (relation(left[0]), relation(right[0])),
            ]
            for tab, key in zip(groups, keys, strict=True):
                tab[key][target] += 1
        self.assertEqual(list(map(optimum, groups)), [Fraction(1, 2)] * 3 + [1, 1])

    def test_intervention_choice(self):
        # No hidden bit, mechanism or target is passed in any observation key.
        decisions = defaultdict(Counter)
        counts = Counter()
        firsts = defaultdict(Counter)
        seconds = defaultdict(Counter)
        singles = [defaultdict(Counter) for _ in range(3)]
        for old, left, right in histories():
            a, b = relation(left[0]), relation(right[0])
            for cause in (None, 0, 1):
                s = tuple(v ^ (i == cause) for i, v in enumerate(old))
                for h0, h1, x, y in product(BITS, repeat=4):
                    first = sample(s, (0, 1), h0, x)
                    context = (left, right, first)
                    target = answer(s, 0)
                    decisions[context][target] += 1
                    follow = sample(s, (1, 2), h1, y)
                    firsts[context, sample(s, (0, 1), h1, y)][target] += 1
                    seconds[context, follow][target] += 1
                    for k, t in enumerate(singles):
                        t[context, y, call(s, k, h1, y)][target] += 1
                    e = relation(first)
                    redo = e != a
                    prediction = e ^ (relation(follow) if redo else b)
                    self.assertEqual(prediction, target)
                    counts["n"] += 1
                    counts["old"] += (a ^ b) == target
                    counts["partial"] += (e ^ b) == target
                    counts["calls"] += 2 * redo
        n = counts["n"]
        self.assertEqual(n, 6144)
        for tab in (decisions, firsts, *singles):
            self.assertEqual(optimum(tab), Fraction(2, 3))
        self.assertEqual(optimum(seconds), 1)
        self.assertEqual(counts["partial"], counts["old"])
        self.assertEqual(Fraction(counts["old"], n), Fraction(2, 3))
        ambiguous = sum(sum(v.values()) for v in decisions.values() if len(v) > 1)
        self.assertEqual(counts["calls"], 2 * ambiguous)
        self.assertEqual(Fraction(counts["calls"], n), Fraction(4, 3))
