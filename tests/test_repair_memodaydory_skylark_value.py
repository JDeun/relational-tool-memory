import unittest
from itertools import product

import rtm_repair_memodaydory_skylark_value as s


def explicit(first, known, end, prior, z, channel, xs, robust):
    """Small independent enumeration of latent bits, responses and outcomes."""
    passive = (0.375, 0.625) if z else (0.625, 0.375)
    pz = (1 - prior) * passive[0] + prior * passive[1]

    def joint(x, action, law):
        a, b = (x, known) if first else (known, x)
        out = [[0.0, 0.0], [0.0, 0.0]]
        for r, i, j, bit, y in product((0, 1), repeat=5):
            p = (0, law[r], (1 + 6 * i) / 8, (1 + 6 * j) / 8)[action]
            prob = passive[r] / pz
            for value, rate in (
                (r, prior),
                (i, a),
                (j, b),
                (bit, p),
                (y, end[j if r else i]),
            ):
                prob *= rate if value else 1 - rate
            out[bit][y] += prob
        return out

    def conditional(p, c):
        # Intersection from maximally reversed and aligned event intervals.
        return max(0, p - (1 - c)) / p, min(p, c) / p

    corners = list(
        product(*(conditional(p, c) for p, c in zip(passive, channel, strict=True)))
    )
    results = []
    for act in range(4):
        decisions = [[int(y > n) for n, y in joint(x, act, channel)] for x in xs]
        rates = []
        for law in corners if robust and act == 1 else [channel]:
            rates.append(
                sum(
                    row[d]
                    for x, pair in zip(xs, decisions, strict=True)
                    for row, d in zip(joint(x, act, law), pair, strict=True)
                )
                / len(xs)
            )
        results.append(min(rates) - int(act != 0) / 64)
    return results


class Hand(unittest.TestCase):
    def test_distribution_and_ties(self):
        d = s.bank([0.5, 0, 1, 0.5])
        self.assertEqual(d.xs, (0, 0.5, 1))
        self.assertEqual(d.mean, 0.5)
        self.assertEqual(d.decision(-1, 1), (-0.5, 0))
        self.assertEqual(d.decision(1, -1), (0, -0.5))
        self.assertEqual(d.decision(0, 0), (-0.5, -0.5))
        self.assertRaises(ValueError, s.bank, [])
        self.assertRaises(ValueError, s.bank, [float("nan")])

    def test_compare_with_latent_enumeration(self):
        xs = [0, 0.125, 0.125, 0.5, 1]
        d = s.bank(xs)
        for args in (
            (0, 0.25, (0, 1), 0.375, 1, (0.125, 0.75)),
            (1, 0.75, (1, 0.25), 0.625, 0, (0.875, 0.25)),
        ):
            for robust in (True, False):
                expected = explicit(*args, xs, robust)
                actual = s._values(*args, d, robust)
                for a, b in zip(actual, expected, strict=True):
                    self.assertAlmostEqual(a, b, places=14)
                self.assertEqual(
                    s.choose(*args, d, robust), expected.index(max(expected))
                )

    def test_source_requires_strict_advantage(self):
        # After z=1, the source is balanced. With opposite commands a source
        # probe improves independent accuracy to 5/8. Under dependence both
        # source classes can give identical probe responses conditional on z.
        args = (0, 0, (0, 1), 0.375, 1, (0.375, 0.625), s.bank([1]))
        self.assertEqual(s.choose(*args), 1)
        self.assertEqual(s.choose(*args, robust=True), 0)
        self.assertEqual(s.choose(*args[:5], (1, 0), args[-1], robust=True), 1)

    def test_ties_and_physical_action(self):
        # A deterministic source and an ambiguous active command.
        for first in (0, 1):
            self.assertEqual(
                s.choose(first, 0.5, (0, 1), first, 0, [0, 1], s.bank([1])), 2 + first
            )
        self.assertEqual(
            s.choose(0, 0.5, (0, 1), 0.375, 1, (0.5, 0.5), s.bank([0.5])), 2
        )
        self.assertEqual(s.choose(0, 0.5, (0.5, 0.5), 0, 0, (0, 1), s.bank([1])), 0)
