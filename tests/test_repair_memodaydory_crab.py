import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_crab as c


class PotentialSigns(unittest.TestCase):
    def test_marginals(self):
        row = c.joint("B", Q(9, 16))
        self.assertEqual(row[1, 1] + row[-1, 1], Q(7, 8))
        self.assertEqual(row[1, 1] + row[1, -1], Q(5, 8))

    def test_invalid_coupling(self):
        for t in (Q(7, 16), Q(11, 16)):
            with self.assertRaises(ValueError):
                c.joint("A", t)

    def test_bad_source(self):
        with self.assertRaises(ValueError):
            c.opposite("other")

    def test_equal(self):
        law = {(-1, -1, -1): Q(1, 3), (-1, 1, -1): Q(2, 3)}
        self.assertEqual(c.pair_matches(law), Q(1, 3))

    def test_tie(self):
        self.assertEqual(set(c.winners(c.scores(Q(3, 4)))), {"defer", "copy"})

    def test_robust(self):
        z = c.extrema([{"scores": c.scores(v)} for v in (Q(1, 8), Q(7, 8))])
        self.assertEqual(z["maximin"], ["defer"])
        self.assertEqual(set(z["optimistic"]), {"copy", "invert"})
