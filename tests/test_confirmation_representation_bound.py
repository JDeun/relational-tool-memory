import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_representation_bound as s


class Representation(unittest.TestCase):
    def test_known_bound(self):
        q = np.ones((1, 5)) * 0.4
        z = s.bound(np.eye(5), q, 1)
        self.assertLessEqual(z["lower"], 0.6 + 1e-12)
        self.assertGreaterEqual(z["upper"], 0.6 - 1e-12)
        self.assertLess(z["upper"] - z["lower"], 1e-8)
        with self.assertRaises(ValueError):
            s.certificate(np.eye(5), q, np.ones((1, 6)))

    def test_singular_certificate(self):
        rng = np.random.default_rng(5595)
        u = rng.normal(size=(8, 25))
        h = u.T @ u
        q = (u.T @ rng.normal(size=8)).reshape(5, 5)
        r = s.bound(h, q, 4, limit=17)
        self.assertLessEqual(r["lower"], r["upper"] + 1e-12)
        self.assertAlmostEqual(
            s.certificate(h, q, np.array(r["primal"]))[0] / 4, r["lower"]
        )
        self.assertAlmostEqual(
            s.certificate(h, q, np.array(r["tangent"]))[1] / 4, r["upper"]
        )
        for _ in range(100):
            x = rng.dirichlet(np.ones(6), 5)
            self.assertLessEqual(s.value_gradient(h, q, x)[0] / 4, r["upper"] + 1e-12)

    def test_no_effect(self):
        z = s.bound(np.zeros((5, 5)), np.zeros((1, 5)), 1)
        self.assertEqual(z["upper"], 0.0)
        self.assertEqual(z["lower"], 0.0)

    def test_stage(self):
        x = s.stage_basis(np.array([[0.0, 1.0, 0.0]]))
        np.testing.assert_array_equal(x[0, :, :2], [[1, 0], [0, 1], [1, 0]])
        self.assertFalse(x[..., 2:].any())
