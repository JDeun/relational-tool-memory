import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_firecrest as f


class Hand(unittest.TestCase):
    def test_one_pair(self):
        # Both sensors err at rate 3/8. A disagreement excludes exact overlap.
        self.assertEqual(f.noise(6, False), (100, 60, 60, 36))
        self.assertEqual(f.noise(6, True), (160, 0, 0, 96))
        self.assertEqual(sorted(f.likelihoods(6, 1)), [(36, 96), (100, 160), (120, 0)])
        self.assertEqual(f.likelihoods(6, 0), ((1, 1),))

    def test_update_and_reset(self):
        self.assertEqual(f.posterior((3, 1), (1, 2), 1), ((5, 6), False))
        self.assertEqual(f.posterior((3, 1), (1, 2), 2), ((1, 2), False))
        self.assertEqual(f.posterior((1, 0), (1, 0), 4), ((1, 0), True))
        den, _, reset = f.evidence(6, 1, 4, history=1)
        self.assertEqual(F(reset[0], den), F(1, 2) * F(120, 256) ** 2)
        self.assertEqual(reset[1], 0)

    def test_rule_and_zero_evidence(self):
        self.assertEqual(f.policy(6, 6, (1, 7)), (0, 0))
        self.assertEqual(f.policy(6, 6, (1, 3)), (0, 3))
        result = f.pair(6, 6, 0, 2, history=1)
        self.assertEqual(result["retained"], result["reversed"])
        self.assertEqual(result["retained"]["net"], F(1385 + 1265, 4096))
        self.assertEqual(result["retained"]["paid"], F(15, 32))

    def test_amortization(self):
        self.assertEqual(f.payback(2, F(1, 64)), 2)
        self.assertEqual(f.payback(1, F(1, 128) + F(1, 256)), 2)
        self.assertIsNone(f.payback(8, F(0)))
        self.assertEqual(f.payback(0, F(0)), 0)
