import unittest
from fractions import Fraction as F

import numpy as np
import rtm_repair_memodaydory_rosefenchat as a


class TestValue(unittest.TestCase):
    def test_route(self):
        q = a.witness()
        self.assertEqual(q["delta"], F(12467290777032419, 16730479601646289920))
        self.assertEqual(
            q["w"],
            [F(288072755956211, 410146249466080), F(4211254700161, 27383019101600)],
        )
        self.assertTrue(F(5, 10**9) < q["reachable"] < F(6, 10**9))

    def test_marginal(self):
        p = a.mass(0.41, 0.39, 0.25)
        values = a.expand(p)[0, 15]
        np.testing.assert_allclose(values, [981, 975.3, 965.7, 981.25])
        self.assertEqual(a.best(values), 3)
        self.assertEqual(a.separate(values), 1)

    def test_corner(self):
        for raw in np.eye(4):
            x, y, z = raw[2] + raw[3], raw[1] + raw[3], raw[3]
            q = a.surplus(*a.contrasts(x, y, z))
            self.assertAlmostEqual(
                4 / 9 + q / 192**2, a.expand(raw).max(-1).sum() / 192**2
            )

    def test_independent(self):
        x = np.arange(11) / 10
        y = x[::-1]
        f = lambda u: 2 / 3 + np.maximum(7 - 15 * u, 0) / 192
        np.testing.assert_allclose(
            4 / 9 + a.surplus(*a.contrasts(x, y, x * y)) / 192**2, f(x) * f(y)
        )

    def test_tie(self):
        self.assertEqual(a.classify(0, 0, 0, 3, 3), 0)
        self.assertEqual(a.classify(1, 1, 30, 3, 3), 0)

    def test_scaling(self):
        x, y, z = 0.2, 0.6, 0.17
        u = a.contrasts(x, y, z)
        v = a.contrasts(x * 7, y * 7, z * 7, 7)
        self.assertAlmostEqual(a.surplus(*v), a.surplus(*u) * 7)

    def test_noncopy(self):
        x = a.probe(F(1, 2), 2)
        self.assertEqual(x["variance"], 0)
        self.assertEqual(x["gain"], 0)
