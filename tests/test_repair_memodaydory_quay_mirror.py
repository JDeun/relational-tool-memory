import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_quay_mirror as m


class Mirror(unittest.TestCase):
    def test_conjugate(self):
        pair = (F(1, 11), F(3, 5))
        self.assertEqual(m.penalty(pair, 1, F(1, 3), F(2, 3)), 0)
        self.assertGreater(m.penalty(pair, 1, F(1, 3), F(1, 3)), 0)

    def test_constant(self):
        rows = [{"old": [[[[0, 0, 1], [0, 1, 1]]]] * 2, "links": [[0, 0]] * 3}] * 128
        out = m.aggregate(rows, "0" * 7168, [0.8] * 7168, None)["all"]
        self.assertEqual(out["pairs"], 1792)
        self.assertEqual(out["sameAction"], 1792)
        self.assertEqual(out["sameSide"], 1792)
        self.assertAlmostEqual(out["lanePenalty"], 0.09)
        self.assertEqual(out["common"], out["fix0"])

    def test_missing(self):
        with self.assertRaises(ValueError):
            m.aggregate([], "", [], None)
