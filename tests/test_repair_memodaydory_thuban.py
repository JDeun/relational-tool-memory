import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_thuban as t


class PredictCause:
    @staticmethod
    def evaluate(q):
        return max(q, 1 - q), 0, 0, max(q, 1 - q)


class Cases(unittest.TestCase):
    def test_transition(self):
        self.assertEqual(t.advance(7, 1, Q(1, 8)), (Q(25, 4), Q(7, 4)))
        self.assertEqual(t.advance(7, 1, Q(7, 8)), (Q(7, 4), Q(25, 4)))

    def test_same_even_parity(self):
        cells = t.groups(t.MASKS, 8)
        self.assertIn(0, cells[0])
        self.assertIn(68 | 80, cells[0])
        self.assertIn(1, cells[1])
        self.assertIn(64, cells[6])

    def test_two_without_one(self):
        u, d = (1, 0), (0, 1)
        r = t.compare(PredictCause(), [u, d, d, u], (), 2, 100)
        self.assertEqual(r["no_single_mass"], 1)
        self.assertEqual(r["one"]["reads"], 0)
        self.assertEqual(r["two"]["reads"], 2)
        self.assertEqual(r["two"]["net"], Q(4999, 5000))

    def test_adaptive_first(self):
        # Low bit chooses whether the answer is the oldest or middle bit.
        u, d = (1, 0), (0, 1)
        r = t.compare(PredictCause(), [d, d, d, u, u, d, u, u], (1,), 3, 0)
        self.assertEqual(r["fixed"]["accuracy"], Q(3, 4))
        self.assertEqual(r["one"]["first"], [1, 2])
        self.assertEqual(r["one"]["accuracy"], 1)
        self.assertEqual(r["second_gain"], 0)

    def test_skip_on_tie(self):
        r = t.compare(PredictCause(), [(1, 0), (0, 1)], (), 1, 500000)
        self.assertEqual(r["two"]["reads"], 0)
        self.assertEqual(r["fixed"]["position"], 0)

    def test_selective_skip(self):
        u, d = (1, 0), (0, 1)
        r = t.compare(PredictCause(), [d, d, d, u], (1,), 2, 100)
        self.assertEqual(r["optional"]["reads"], Q(1, 2))
        self.assertEqual(r["fixed"]["reads"], 1)
        self.assertEqual(r["optional"]["net"] - r["fixed"]["net"], Q(1, 20000))
