import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_guard as s


class TestGuard(unittest.TestCase):
    def test_feasible_mixtures(self):
        c = np.array([[0.0, 0.0], [-0.1, 0.1], [0.1, -0.1]])
        w, err = s.optimize(c, np.array([0.0, 0.5, 1.0]), cap=0.01)
        np.testing.assert_allclose(
            w, [[0.9, 0.1, 0], [1, 0, 0], [0.9, 0, 0.1]], rtol=0, atol=1e-13
        )
        self.assertLess(err, 1e-12)

    def test_known_optimum(self):
        w, _ = s.optimize(np.array([[0.0, 0.0], [-0.2, -0.1], [-0.2, -0.1]]))
        np.testing.assert_array_equal(w[:, 1], 1.0)
        with self.assertRaises(ValueError):
            s.optimize(np.ones((4, 2)))

    def test_dual_random(self):
        rng = np.random.default_rng(569800)
        for _ in range(25):
            x = np.vstack((np.zeros(2), rng.uniform(-0.05, 0.05, (20, 2))))
            w, gap = s.optimize(x)
            self.assertLess(gap, 1e-12)
            self.assertTrue((w @ x <= s.CAP + 1e-13).all())
            self.assertTrue(((w > 0).sum(1) <= 2).all())

    def test_one_hot(self):
        rng = np.random.default_rng(569801)
        r = np.array([0.2, 0.8])
        theta = np.array([0.1, 0.5, 0.9])
        a = rng.uniform(size=(21, 4, 2, 2))
        mix = np.zeros((2, 21, 21))
        mix[:, :, 4] = 1.0
        x = s.compare(a, a[4], a, mix, r, theta)
        self.assertEqual(x.shape, (2, 3, len(s.ARMS)))
        for j in (1, 3, 4, 5, 6, 7):
            np.testing.assert_allclose(x[..., 0], x[..., j], rtol=0, atol=1e-13)

    def test_worst_case(self):
        x = np.full((2, 3, 2, 7, 8), 0.23)
        x[..., 0] = 0.22
        np.testing.assert_array_equal(s.gates(x), True)
        x[0, 1, 1, 0, 0] = 0.24
        np.testing.assert_array_equal(
            s.gates(x)[0, 1], [True, True, False, False, True, True]
        )
