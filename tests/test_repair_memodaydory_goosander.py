import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_goosander as g


class Check(unittest.TestCase):
    def test_unit_circle(self):
        self.assertEqual(g.point(0), (1, 0))
        self.assertEqual(g.point(-4), (Q(12, 13), Q(-5, 13)))
        self.assertEqual(g.kernel((1, 0), g.point(4)), Q(625, 676))

    def test_one_feature(self):
        x = (1, 0)
        a = g.solve([x], 1, Q(1))
        b = g.solve([x], 2, Q(1))
        self.assertEqual(len(b), 2)
        self.assertEqual(b[0][1], [Q(1, 3)])
        self.assertEqual(g.readout(a, x), (Q(1, 2),))
        self.assertEqual(g.readout(b, x), (Q(2, 3),))
        self.assertEqual(g.readout(b, (0, 1)), (Q(1, 6),))
        self.assertEqual(g.readout(b, x), g.readout(g.solve([x], 1, Q(1, 2)), x))
        self.assertEqual(g.readout(a, x), g.readout(g.solve([x], 2, Q(2)), x))

    def test_signed_readout(self):
        model = g.solve([(1, 0), (0, 1)], 1, Q(1))
        self.assertEqual(
            g.score(g.readout(model, (Q(3, 5), Q(4, 5))), (1, -1)), -Q(17, 175)
        )
        self.assertEqual(g.score(g.readout(model, (1, 0)), (1, 1)), Q(5, 9))

    def test_tie(self):
        model = g.solve([(1, 0), (-1, 0)], 2, Q(1, 1000))
        v = g.score(g.readout(model, (0, 1)), (1, -1))
        self.assertEqual(v, 0)
        self.assertEqual(g.classify(v), 0)
        values = {"original": 0, "duplicated": Q(1, 4), "half": Q(1, 4), "corrected": 0}
        self.assertEqual(g.compare(values)["toPositive"], 1)
        values["corrected"] = Q(-1, 2)
        with self.assertRaises(ArithmeticError):
            g.compare(values)
