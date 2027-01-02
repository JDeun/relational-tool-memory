"""Exact checks with explicit enumeration of the competing generative modes."""

import unittest
from fractions import Fraction
from itertools import combinations
from math import gcd, prod

import rtm_repair_memodaydory_basin_prior as prior


def encode(n, rule, phase):
    mask, parity = rule
    bits = []
    for i in range(-1, n):
        b = (phase + i) % 2
        bits.extend((str(b), str((b + parity + (i in mask)) % 2)))
    return "".join(bits)


def example(n, changes):
    return {
        "n": n,
        "support": [
            [encode(n, h, i), encode(n, j, i + 1)] for i, (h, j) in enumerate(changes)
        ],
    }


def reference(n, changes, peak):
    masks = [m for k in (1, 2) for m in combinations(range(n), k)]
    fresh = [(m, q) for m in masks for q in range(2)]

    def possibilities(old, current):
        h, p = old
        swapped = [(m, p) for m in masks if len(m) == len(h) and set(m).isdisjoint(h)]
        modes = [[old], [(h, 1 - p)], fresh, swapped]
        return [Fraction(mode.count(current), len(mode)) for mode in modes]

    likelihoods = [possibilities(h, j) for h, j in changes]

    def distribution(d):
        return [Fraction(peak if d == m else 1, peak + 3) for m in range(4)]

    answer = [Fraction(0)] * 4
    for d in range(4):
        probs = distribution(d)
        posterior = (
            prod(
                sum(p * l for p, l in zip(probs, obs, strict=True))
                for obs in likelihoods
            )
            / 4
        )
        for mode, p in enumerate(probs):
            answer[mode] += posterior * p
    return tuple(v / sum(answer) for v in answer)


A = ((0,), 0)
B = ((1, 2), 1)
CHANGES = [
    (A, A),
    (B, ((1, 2), 0)),
    (A, ((2,), 0)),
    (B, ((0, 3), 1)),
    (B, ((0, 1), 1)),
    (A, ((1,), 1)),
    (A, ((1, 2), 0)),
    (B, B),
]


class BasinPrior(unittest.TestCase):
    def test_exact_prediction(self):
        for n in (4, 5, 6, 7):
            row = example(n, CHANGES)
            self.assertEqual(prior.counts(row), (2, 1, 3, 2))
            for peak in (1, 5, 7):
                weights = prior.weights(row, peak)
                self.assertEqual(gcd(*weights), 1)
                self.assertTrue(all(type(w) is int and w > 0 for w in weights))
                self.assertEqual(
                    tuple(Fraction(w, sum(weights)) for w in weights),
                    reference(n, CHANGES, peak),
                )

    def test_overlap_and_swap_multiplicity(self):
        only_keep = example(4, [(A, A)] * 8)
        keep, inv, fresh, swap = prior.weights(only_keep, 7)
        self.assertGreater(keep, fresh)
        self.assertGreater(fresh, inv)
        self.assertEqual(inv, swap)
        one, two = [example(4, [c] * 8) for c in CHANGES[2:4]]
        self.assertEqual(prior.counts(one), prior.counts(two))
        self.assertNotEqual(prior.weights(one, 5), prior.weights(two, 5))

    def test_only_support_and_n_matter(self):
        first = example(6, CHANGES)
        second = example(6, list(reversed(CHANGES)))
        second.update(old=None, initial=None, options=None, anchor=None, x=None)
        self.assertNotEqual(first["support"], second["support"])
        self.assertEqual(prior.weights(first, 5), prior.weights(second, 5))
        self.assertEqual(prior.counts(first), prior.counts(second))

    def test_malformed_inputs(self):
        good = example(4, CHANGES)
        for bad in (
            {},
            {**good, "n": True},
            {**good, "support": []},
            *(
                {"n": 4, "support": [pair] * 8}
                for pair in (
                    None,
                    [],
                    ["0", "0"],
                    ["0" * 10, "0" * 10],
                    ["1" * 9 + "x", "1" * 10],
                    ["0001010101", "0" * 10],
                )
            ),
        ):
            for fn in (prior.counts, lambda x: prior.weights(x, 5)):
                with self.assertRaises(ValueError):
                    fn(bad)
        for peak in (0, -1, True, 5.0):
            with self.assertRaises(ValueError):
                prior.weights(good, peak)
