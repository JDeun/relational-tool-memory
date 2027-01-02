import unittest
from fractions import Fraction as F

import numpy as np
import rtm_repair_memodaydory_rimeheron as a


class TestKnown(unittest.TestCase):
    def test_switch(self):
        for d in (F(0), F(8279, 20448), F(12247, 29664), F(43, 96), F(1, 2)):
            q = a.exact(d)
            self.assertEqual(
                F(q["active"][0]) > F(q["passive"][0]), d < F(12247, 29664)
            )
            self.assertEqual(F(q["passive"][0]) > F(2, 3), d < F(43, 96))

    def test_fixed(self):
        t = a.exact(F(1, 20))
        w, l = map(F, t["repair"])
        self.assertAlmostEqual(float(w - l), 0.00305521647135416)
        self.assertAlmostEqual(float(w + l), 0.08914164225260415)

    def test_causality(self):
        for copy in [0, 1]:
            t = a.Tool(
                np.random.default_rng(149945001), (80, 2), a.Params(copy, copy, 0, 0), 1
            )
            _x, b = t.read(0)
            np.testing.assert_array_equal(t.do(0, ~b), ~b if copy else b)
            np.testing.assert_array_equal(t.do(0, b), b)

    def test_threshold(self):
        x = np.ones(3, dtype=bool)
        y = a.answer(np.array([0.1, 7 / 15, 0.9]), x, x)
        self.assertTrue(y[0] > 0.5 > y[2])
        self.assertAlmostEqual(y[1], 0.5)

    def test_filter(self):
        t = a.run_pair(149945002, a.Params(delta=0.5), 128)
        self.assertEqual(t["active"], t["passive"])
        self.assertEqual(t["change"], [[0, 0]] * 3)

    def test_ports(self):
        t = a.Tool(np.random.default_rng(149945003), (16, 2), a.Params(), 1)
        before = t.read(0)
        t.swap = not t.swap
        t.flip = t.flip[::-1]
        t.observed[0] = t.observed[0][::-1]
        np.testing.assert_array_equal(before, t.read(0))

    def test_passive(self):
        a0, b0 = [np.array(l, bool) for l in [[0, 1, 1, 0], [1, 0, 1, 0]]]
        w = [
            a.update(0.5, *a.likelihood(a0, b0, b0, v, 0.125), a.Params())
            for v in [b0, ~b0]
        ]
        np.testing.assert_allclose(*w, atol=1.0e-15, rtol=0)
