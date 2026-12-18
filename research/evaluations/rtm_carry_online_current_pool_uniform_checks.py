"""R2592 controls. The rate is raised even when the forecast drops."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_uniform_score as run


class Uniform(unittest.TestCase):
    def test_constant_fit(self):
        a = np.array([0.0, 0.5, 1.0])
        c = np.array([0.1, 0.25, 1.0])
        d = np.array([0.25, -0.5, 1.0])
        w = np.array([0.1, 0.5, 0.4])
        residual = -0.6 * (1 - a) * d
        r = run.uniform.constants(a, c, d, residual, w)
        self.assertAlmostEqual(r["best"], 0.4)
        self.assertAlmostEqual(
            r["match"], 0.1 * w[0] * d[0] ** 2 / (w @ (d**2 * (1 - a)))
        )

    def test_limits(self):
        d = np.ones(3)
        for y, wanted in [(d, 1.0), (-2 * d, 0.0)]:
            r = run.uniform.constants(0 * d, 0 * d, d, y, d)
            self.assertEqual(r["best"], wanted)
        r = run.uniform.constants(d, d, d, d, d)
        self.assertEqual(r["best"], 0)
        self.assertEqual(r["match"], 0)

    def test_rate_sign(self):
        q = run.increase(
            {"direct": np.array([0.3, 0.6]), "internal": np.array([0.7, 0.1])},
            {"match": 0.5, "best": 0.0},
        )
        np.testing.assert_allclose(q["internal"], [0.7, 0.6])
        np.testing.assert_array_equal(q["both"], [0.7, 0.1])
        np.testing.assert_allclose(q["match"], [0.65, 0.8])
        np.testing.assert_array_equal(q["best"], q["direct"])
        np.testing.assert_allclose(0.8 - 0.5 * q["internal"], [0.45, 0.5])

    def test_all_gates(self):
        rows = {i: {"lower": 0.01} for i in range(60)}
        p = {
            i: {"protected": {k: {"mean": 0.0} for k in run.score.PROTECT}}
            for i in range(2)
        }
        self.assertTrue(run.qualified(rows, p))
        rows[0]["lower"] = None
        self.assertFalse(run.qualified(rows, p))
        rows[0]["lower"] = 1.0
        p[1]["protected"]["novel"]["mean"] = -1.0e-10
        self.assertFalse(run.qualified(rows, p))


if __name__ == "__main__":
    unittest.main()
