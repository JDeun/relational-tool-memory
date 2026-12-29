import unittest

import numpy as np
import rtm_repair_memodaydory_silvercreekrail as m


class SingleSwitch(unittest.TestCase):
    def test_paths(self):
        self.assertTrue(all(len(set(x)) == 3 for x in m.paths()))
        for x in zip(*m.paths(), strict=True):
            self.assertEqual(set(x), set(range(23, 35)))

    def test_same(self):
        a = np.array([[[True, False], [True, True]], [[False, True], [True, True]]])
        out = [a, a.copy()]
        req = [np.array([0, 1]), np.array([0, 0])]
        self.assertEqual(m.contrast(out, req, 0, 1), [1, 0, 0, 0, 0, 0])
        out[1][0] = out[1][0, ::-1].copy()
        self.assertEqual(m.contrast(out, req, 0, 1), [1, 2, 1, 1, 1, 1])

    def test_edge(self):
        a = np.zeros((24, 4, 3), int)
        a[0, 0, 2] = 8
        a[:2, 1, 1] = 4
        a[:3, 2, 2] = [1, 2, 4]
        a[0, 2, 0] = 3
        s = {"paired": a, "pooled": {"choice": 0}, "rule": [2, 1, 2, 1]}
        self.assertEqual(m.screen(s), [0, 1, 0, 0])
        a[0, 2, 0] = 2
        self.assertEqual(m.screen(s), [0, 1, 2, 0])

    def test_reverse(self):
        a = np.zeros((24, 4, 3), int)
        a[:3, 0, 0] = 1
        a[:3, 1, 2] = 1
        a[:3, 2, 1] = 1
        s = {"paired": a, "pooled": {"choice": 1}, "rule": [0, 2, 2, 0]}
        self.assertEqual(m.screen(s), [0, 2, 1, 1])

    def test_loo(self):
        a = (np.arange(24 * 4 * 3).reshape(24, 4, 3) ** 2) % 11
        for k in range(3):
            s = {"paired": a, "pooled": {"choice": k}, "rule": [2, 1, 2, 0]}
            for j, p in enumerate(m.screen(s)):
                q = s["rule"][j]
                vec = [np.delete(a[:, j], i, 0).sum(0) for i in range(24)]
                self.assertEqual(p, q if all(r[q] > r[k] for r in vec) else k)

    def test_direction(self):
        x = (np.arange(560, dtype=float).reshape(16, 35) % 17) + 0.1
        x[1, :3] = 0.0
        p = np.eye(35)[3]
        reg = np.arange(16) % 4
        values = (m.run.one_absent(x)[0], p, reg)

        def solve(key):
            return m.run.dissonance(values, x, [0, 1, 2, 1], policy=key)

        base, _, k = solve("flat")
        plus = solve("target")[0]
        minus = solve("reverse")[0]
        symmetric = m.run.symmetric(values, x, [0, 1, 2, 1])[0]
        width, sd, errs, tv, bound = m.direction(x, p, k, base, plus, minus, symmetric)
        self.assertTrue((tv <= bound + 1.0e-12).all())
        self.assertLess(max(errs), 1.0e-12)
        self.assertGreater(sd.max(), 0.0)
        for i in range(len(k)):
            if k[i]:
                self.assertAlmostEqual(np.ptp(np.log(symmetric[i] / base[i])), width[i])
            else:
                self.assertEqual(width[i] + sd[i], 0.0)

    def test_sharp(self):
        for d in (0.01, 0.15, 1.25, 6.0):
            p = 1.0 / (1.0 + np.exp(0.5 * d))
            q = p * np.exp(d) / (1.0 + p * np.expm1(d))
            self.assertAlmostEqual(q - p, np.tanh(d / 4.0))
