import unittest

import numpy as np
import rtm_repair_memodaydory_wheatjacana as m


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0.7, 1.8, 560).reshape(16, 35)
        self.parts = np.eye(35)[[22, 12, 3, 27]]
        self.w = np.array([0.25, 0.35, 0.18, 0.22])

    def test_formula(self):
        self.assertEqual(len(set(m.ARMS)), 30)
        p = self.parts
        for v in (p, (*p[:3], p[2]), (*p[:3], p[2].copy())):
            for w in (self.w, np.array([1.0, 0.0, 0.0, 0.0])):
                for rule in ([0, 1, 2, 1], [2, 1, 0, 2], [2] * 4, [0] * 4, [1] * 4):
                    c = np.empty(16)
                    a, r, k = m.decide(m.data(v, w, self.x), rule, c)
                    b, s, j = m.literal(v, w, self.x, rule)
                    np.testing.assert_allclose(a, b, atol=1.0e-12, rtol=0.0)
                    np.testing.assert_array_equal(c, 0.5 * j)
                    np.testing.assert_array_equal(r, s)
                    np.testing.assert_array_equal(k, j)
                    np.testing.assert_allclose(a.sum(1), 1.0)

    def test_exclusion(self):
        rule = [0, 1, 1, 2]

        def read(x):
            return m.decide(m.data(self.parts, self.w, x), rule)

        a = read(self.x)
        for i in range(len(self.x)):
            x = self.x.copy()
            x[i] = self.x[i, ::-1]
            for u, v in zip(a, read(x), strict=True):
                np.testing.assert_allclose(u[i], v[i], atol=1.0e-13, rtol=0.0)

    def test_strata(self):
        p = np.eye(35)[[22, 2, 3, 17]]
        w = np.array([0.0, 1.0, 0.0, 0.0])
        sub = np.ones_like(self.x)
        for peak, expected in ((1.0, 0), (2.0, 2), (34.0, 2), (35.0, 3)):
            sub[0, 2] = peak
            r = m.data(p, w, sub)[2]
            self.assertEqual(r[0], 0)
            self.assertTrue((r[1:] == expected).all())
        sub[0, 2] = 0.0
        sub[0, 9] = 50.0
        a, r, _k = m.decide(m.data(p, w, sub), [2] * 4)
        self.assertTrue((r[1:] == 1).all())
        self.assertTrue((a[1:, 9] > 0.5).all())
        with self.assertRaises(ValueError):
            m.data(p, w, sub * 0.0)

    def test_rule(self):
        empty = np.zeros((24, 3), int)
        self.assertEqual(m.learn_region(empty)["choice"], 0)
        a = empty.copy()
        a[0, 2] = 4
        self.assertEqual(m.learn_region(a)["choice"], 0)
        a[1, 2] = 4
        self.assertEqual(m.learn_region(a)["choice"], 2)
        a[:, 1] = 2
        self.assertEqual(m.learn_region(a)["choice"], 1)

    def test_aggregation(self):
        v = np.zeros((24, 3))
        v[0, 2] = 3
        v[2, 2] = 1
        q = m.learn_region(v)
        self.assertEqual(q["winner"], 2)
        self.assertAlmostEqual(q["limit"][0], np.sqrt(24.0) * np.std(v[:, 2], ddof=1))
