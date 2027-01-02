"""Test training normalization, causal schedules and displacement of the eighth reply."""

import unittest

import numpy as np
import rtm_trust_joint_sites as study


class Sites(unittest.TestCase):
    def test_scaled_units(self):
        rng = np.random.default_rng(131701)
        a, v = rng.random((2, 128, 32))
        x = study.blend(a, v, [a.mean(), v.mean()])
        y = study.blend(a * 500, v / 33, [500 * a.mean(), v.mean() / 33])
        for k in study.MIX:
            np.testing.assert_allclose(x[k], y[k], rtol=0, atol=1e-12)
            self.assertAlmostEqual(float(x[k].mean()), 1.0)

    def test_future(self):
        rng = np.random.default_rng(131702)
        first, prior = rng.dirichlet(np.ones(5), 2)
        rows = []
        for t in range(64):
            base = rng.uniform(0.02, 0.1, (5, 4))
            obs = base.copy()
            if t % 2 == 0:
                obs[:, :2] = 0
            rows.append((obs, base, 1, None if t % 2 else 1))
        args = (first, prior, rows, 0.01)
        h = np.full((2, 64), 0.05)
        price = {k: np.full((32, 9), 0.005) for k in study.ARMS}
        source = {t: 1 for t in range(0, 64, 2)}
        for k in study.ARMS:
            a, x = study.schedule(args, h, source, k, price, [0.1, 0.1])
            t = list(a)[3]
            changed = {s: int(s < t) for s in source}
            b, y = study.schedule(args, h, changed, k, price, [0.1, 0.1])
            self.assertEqual(list(a)[:4], list(b)[:4])
            np.testing.assert_array_equal(x[:t], y[:t])
            limited = dict(list(a.items())[:7])
            c, z = study.schedule(args, h, limited, k, price, [0.1, 0.1], 0)
            self.assertEqual(list(a), list(c))
            np.testing.assert_array_equal(x[: list(a)[7]], z[: list(a)[7]])
