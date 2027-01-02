import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_halo as h


class Threshold:
    """Toy F policy with just the fixed report cost."""

    mass = 1

    def __init__(self, cutoff=Q(1, 2)):
        self.cutoff = cutoff

    def raw(self, q):
        hit = (128, 0, 0, 127)
        miss = (0, 0, 0, -1)
        return hit + miss if q >= self.cutoff else miss + hit


class HaloTests(unittest.TestCase):
    def test_pooled_belief_in_uniform_cell(self):
        # First bin has posterior 4/11, above the threshold 1/3. Its
        # midpoint and the unweighted mean of posteriors both fall below.
        words = [(0, 1), (4, 6), (8, 2)]
        book = Threshold(Q(1, 3))
        cuts = h.uniform(words, 2)
        self.assertEqual(cuts, [0, 2, 3])
        r = h.metrics(h.intervals(words, book), cuts, book)
        self.assertEqual(r["H"], Q(12, 21))
        self.assertEqual(r["net"], Q(12, 21) - Q(1, 128))
        self.assertEqual(r["accuracy"], Q(15, 21))
        self.assertEqual(r["brier"], (Q(28, 11) + Q(16, 10)) / 21)

    def test_uniform_endpoints_and_empty_bins(self):
        words = [(0, 1), (1, 9), (1, 1), (7, 1), (1, 0)]
        self.assertEqual(h.uniform(words, 8), [0, 2, 3, 5])
        self.assertEqual(h.uniform(words, 1), [0, 5])

    def test_divergent_objectives(self):
        # Net separates the two MAP classes. Squared error instead joins
        # the neighboring 49% and 51% beliefs.
        words = [(0, 100), (49, 51), (51, 49)]
        rows = h.evaluate(words, Threshold(), [1, 2, 3])
        r = {v["method"]: v for v in rows if v["states"] == 2}
        self.assertEqual(r["net"]["cuts"], [0, 2, 3])
        self.assertEqual(r["brier"]["cuts"], [0, 1, 3])
        self.assertEqual(r["net"]["net_gap"], 0)
        self.assertEqual(r["brier"]["net_gap"], Q(2, 300))
        self.assertEqual(r["brier"]["brier_gap"], Q(1, 15000))

    def test_equal_beliefs_may_split(self):
        table = h.intervals([(1, 1), (2, 2), (4, 4)], Threshold())
        for brier in (True, False):
            p = h.optimize(table, [2, 3], brier=brier)
            self.assertEqual(p[2], [0, 1, 3])
            self.assertEqual(p[3], [0, 1, 2, 3])

    def test_exact_comparison_below_fixed_point_resolution(self):
        # Both partitions tie after flooring cell losses. Joining the
        # first two beliefs is strictly better by 3/(2*mass).
        mass = 1 << 200
        table = h.intervals([(u, mass - u) for u in (1, 2, 4)], Threshold())
        self.assertEqual(
            h.error(table, [0, 1, 3]) - h.error(table, [0, 2, 3]),
            Q(3, 2 * mass),
        )
        self.assertEqual(h.optimize(table, [2], brier=True)[2], [0, 2, 3])

    def test_incomplete_partition(self):
        table = h.intervals([(0, 1), (1, 0)], Threshold())
        for bad in ([0, 1], [0, 1, 1, 2]):
            with self.assertRaises(ValueError):
                h.metrics(table, bad, Threshold())
