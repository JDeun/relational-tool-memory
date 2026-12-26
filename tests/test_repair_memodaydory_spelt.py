import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_spelt as s


class Estimator(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(s.moment("001230111", 8), 0)
        self.assertEqual(s.moment("001233", 6), Q(4, 3))
        with self.assertRaises(ValueError):
            s.moment("4", 1)

    def test_pool_before_truncating(self):
        rows = [
            {"passive": "0011", "swap": "0110", "fresh": a}
            for a in ("0000", "0111", "1001")
        ]
        out = s.estimate(rows, 4)
        self.assertEqual(out["fresh"], [1, 0, 0])
        self.assertEqual(out["pooled"], [Q(2, 3)] * 3)
        self.assertEqual(out["passive"], [0] * 3)
        self.assertEqual(out["difference"], [1] * 3)
        with self.assertRaises(ValueError):
            s.estimate(rows, 3)
