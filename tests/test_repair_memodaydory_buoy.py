"""BUOY. Check against ordered raw histories, with a signal outside the study grid."""

import unittest
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_buoy as b

D = F(1, 3)
C = F(1, 13)
ROWS = tuple(product((0, 1), repeat=3))


def direct(flipped):
    # Uniform convention, symmetric error. Work with all eight ordered reports
    # rather than only unanimity. Price a call after observing the current row.
    def joint(structure, row, value):
        def prob(target, error):
            p = F(1)
            for x in row:
                p *= 1 - error if x == target else error
            return p

        if structure:
            return prob(value, F(1, 10) + F(4, 5) * D) / 2
        return ((1 - D) * prob(value, F(1, 10)) + D * prob(1 - value, F(1, 10))) / 2

    pair = {(s, x): tuple(joint(s, x, y) for y in (0, 1)) for s in (0, 1) for x in ROWS}
    hits = calls = loss = mass = F(0)
    for a, z, x in product(ROWS, repeat=3):
        past = [sum(pair[s, a]) * sum(pair[s, z]) / 2 for s in (0, 1)]

        def blend(reverse, past=past, x=x):
            return [
                sum(past[s] * pair[s ^ reverse, x][y] for s in (0, 1)) for y in (0, 1)
            ]

        belief = blend(False)
        truth = blend(flipped)
        mass += sum(truth)
        # For a binary symmetric observation, the best probability of success
        # after the call is max(prior confidence, observation reliability).
        check = F(9, 10) - max(belief) / sum(belief) > C
        if check:
            calls += sum(truth)
        for response in (0, 1) if check else (None,):
            w = [
                F(1) if not check else F(9 if y == response else 1, 10) for y in (0, 1)
            ]
            p = belief[1] * w[1] / (belief[0] * w[0] + belief[1] * w[1])
            guess = int(p > F(1, 2))
            hits += truth[guess] * w[guess]
            loss += sum(truth[y] * w[y] * (y - p) ** 2 for y in (0, 1))
    if mass != 1:
        raise AssertionError
    return {
        "accuracy": hits,
        "calls": calls,
        "brier": loss,
        "utility": hits - C * calls,
    }


class Buoy(unittest.TestCase):
    def test_raw_paths(self):
        for flipped in (False, True):
            self.assertEqual(b.exact(D, 2, C, flipped)["adaptive"], direct(flipped))

    def test_restore(self):
        mem = b.History()
        mem.set("a", [1, 1, 1])
        ref = mem.belief(D)
        mem.set("b", [1, 0, 0])
        first = mem.belief(D)
        for pattern in ROWS:
            mem.set("b", pattern)
            self.assertEqual(mem.counts, (2, int(len(set(pattern)) > 1)))
            self.assertEqual(mem.withdraw("b"), pattern)
            self.assertEqual(mem.belief(D), ref)
            mem.set("b", [1, 0, 0])
            self.assertEqual(mem.belief(D), first)
        with self.assertRaises(ValueError):
            mem.set("b", [0, 3, 1])
        self.assertEqual(mem.belief(D), first)
        self.assertEqual(mem.withdraw("b"), (1, 0, 0))

    def test_counts(self):
        self.assertEqual(b.split_probabilities(D), (F(27, 100), F(209, 300)))
        self.assertEqual(b.posterior(D, 1, 1), F(209, 290))
        self.assertEqual(b.posterior(D, 0, 0), F(1, 2))
        self.assertLess(b.posterior(D, 1, 0), F(1, 2))
        for invalid in ((1, 2), (True, 0), (-1, -1)):
            with self.assertRaises(ValueError):
                b.posterior(D, *invalid)

    def test_no_gain(self):
        for row in b.exact(D, 3, 1).values():
            self.assertEqual(row["calls"], 0)
        self.assertEqual(b.exact(D, 0, C)["adaptive"], b.exact(D, 0, C)["reset"])

    def test_tie_skips(self):
        # Error 1/2 on a single old report gives no information on C.
        for row in b.exact(F(1, 2), 3, F(2, 5)).values():
            self.assertEqual(row["calls"], 0)
            self.assertEqual(row["accuracy"], F(1, 2))
            self.assertEqual(row["brier"], F(1, 4))
