import unittest

import numpy as np
import rtm_repair_memodaydory_mahoganypipit as m


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0.7, 1.8, 560).reshape(16, 35)
        self.parts = np.eye(35)[[22, 12, 3, 27]]
        self.w = np.array([0.25, 0.35, 0.18, 0.22])

    def test_formula(self):
        self.assertEqual(len(set(m.ARMS)), 35)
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

    def test_exhaustive(self):
        rng = np.random.default_rng(141746001)
        for _ in range(10):
            a = rng.integers(0, 11, (24, 4, 3))
            values = np.stack([np.delete(a, i, 0).sum(0) for i in range(24)])
            scores = (values - values[:, :, 1:2]).min(0)
            expected = [int(v.argmax()) if max(v) > 0 else 1 for v in scores]
            self.assertEqual(expected, m.anchor.optimize({"paired": a.tolist()}))

    def test_sparse(self):
        a = np.zeros((24, 4, 3), int)
        a[1, 1, 2] = 5
        a[3:6, 2, 2] = 1
        a[0:2, 3, 0] = 2
        a[0:2, 3, 2] = 2
        self.assertEqual(m.anchor.optimize({"paired": a}), [1, 1, 2, 0])

    def test_acquisition(self):
        s = [0, 1, 2, 0]
        h = [1] * 4
        p = {"answer": s, "robust": [0] * 4, "switch": {}}
        for k in ("memory", "external", "full", "table", "output"):
            self.assertEqual(m.policies(p, k), (h, s))
        self.assertEqual(m.policies(p, "learn_both"), (s, s))
        self.assertEqual(m.policies(p, "learn_action"), (s, h))
        self.assertEqual(m.policies(p, "soft"), (h, h))
        self.assertEqual(m.policies(p, "prior_both"), ([0] * 4, [0] * 4))
