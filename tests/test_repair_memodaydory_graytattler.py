import unittest

import numpy as np
import rtm_repair_memodaydory_graytattler as m


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0.7, 1.8, 560).reshape(16, 35)
        self.parts = np.eye(35)[[22, 12, 3, 27]]
        self.w = np.array([0.25, 0.35, 0.18, 0.22])

    def test_formula(self):
        self.assertEqual(len(set(m.ARMS)), 37)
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
        rng = np.random.default_rng(142146001)
        for _ in range(8):
            a = rng.integers(0, 8, (24, 4, 3, 3))
            left = np.stack([np.delete(a, i, 0).sum(0) for i in range(24)])
            scores = (left - left[:, :, :, 1:2]).min(axis=(0, 2))
            expected = [int(v.argmax()) if max(v) > 0 else 1 for v in scores]
            self.assertEqual(expected, m.consensus(a))

    def test_single_policy_reversal(self):
        a = np.zeros((24, 4, 3, 3), int)
        a[:3, 0, :, 2] = 1
        a[:3, 1, :2, 2] = 2
        a[0, 2, :, 2] = 7
        a[:2, 3, :, 0] = a[:2, 3, :, 2] = 3
        self.assertEqual(m.consensus(a), [2, 1, 1, 0])
        a[3, 0, 2, 1] = 2
        self.assertEqual(m.consensus(a), [1, 1, 1, 0])

    def test_actions(self):
        c = [0, 1, 2, 1]
        s = [2, 1, 1, 2]
        h = [1] * 4
        p = {"answer": s, "cross": c, "switch": {}}
        for k in ("memory", "external", "table", "full"):
            self.assertEqual(m.policies(p, k), (h, c))
        self.assertEqual(m.policies(p, "soft"), (h, h))
        self.assertEqual(m.policies(p, "standard"), (h, s))
        self.assertEqual(m.policies(p, "together"), (c, c))
