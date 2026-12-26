import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_altair as a


class Example(unittest.TestCase):
    def setUp(self):
        # State is the AND of both bits. Cell zero has U mass 7 out of 9.
        self.table = a.l.Table((((0, 1),), ((0, 0), (0, 1))), (Q(7, 9), Q(0)))
        self.law = [((0, 0), 6, 0), ((0, 1), 0, 2), ((1, 0), 1, 0), ((1, 1), 0, 3)]
        self.groups = a.organize(self.table, self.law)

    def test_clean_mass(self):
        weights, mode, prob = a.infer(self.groups[0, 0])
        self.assertEqual(weights, {0: 7, 1: 3})
        self.assertEqual(mode, 0)
        self.assertEqual(prob, Q(7, 10))

    def test_ambiguity(self):
        out = a.ambiguity(self.groups)
        self.assertEqual((out["inputs"], out["ambiguous"]), (4, 2))
        self.assertEqual(out["ambiguous_mass"], Q(21, 24))
        self.assertEqual(out["best_restore"], Q(18, 24))
        self.assertEqual(out["ignore_restore"], Q(15, 24))

    def test_counterexample(self):
        w = a.witness((0, 0), self.groups[0, 0])
        self.assertEqual(w["position"], 1)
        self.assertEqual([row["stored"] for row in w["examples"]], ["10", "01"])
        self.assertEqual([row["target"] for row in w["examples"]], [0, 1])
        with self.assertRaises(ValueError):
            a.witness((1, 0), self.groups[1, 0])

    def test_tie(self):
        _, mode, prob = a.infer([(1, (1,), 1, 0), (0, (0,), 0, 1)])
        self.assertEqual(mode, 0)
        self.assertEqual(prob, Q(1, 2))

    def test_invertible(self):
        table = a.l.Table((((0, 1),), ((0, 1), (1, 0))), (Q(1, 3), Q(2, 3)))
        stats = a.ambiguity(a.organize(table, self.law))
        self.assertEqual(stats["ambiguous"], 0)
        self.assertEqual(stats["best_restore"], 1)
        self.assertEqual(stats["ignore_restore"], 0)
        self.assertIsNone(stats["witness"])

    def test_price(self):
        class Book:
            mass = 1

            def raw(self, q):
                hit = (128, 0, 0, 127)
                miss = (0, 0, 0, -1)
                return hit + miss if q >= Q(1, 2) else miss + hit

        out = a.measure(Book(), self.table, self.groups, 24)
        self.assertEqual(out["full"]["net"], Q(127, 128))
        self.assertEqual(out["replay"]["H"], Q(10, 12))
        self.assertEqual(out["posterior"]["accuracy"], Q(16, 24))
