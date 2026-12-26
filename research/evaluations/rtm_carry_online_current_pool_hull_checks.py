"""Independent checks of the two-metric hindsight certificates."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_hull as run


class Hull(unittest.TestCase):
    def test_conflicting_ends(self):
        a = np.array([[[[1.0, 0.0], [0.0, 0.0]]], [[[0.0, 0.0], [0.0, 1.0]]]])
        for ref, status in [(0.2, "excluded"), (0.25, "open"), (0.3, "possible")]:
            result = run.solve(a, np.full(2, ref))
            self.assertEqual(result["verdict"], status)
            self.assertAlmostEqual(result["lower"], ref - 0.25, places=11)
            self.assertAlmostEqual(result["upper"], ref - 0.25, places=11)

    def test_tangent_is_upper_for_any_mixture(self):
        rng = np.random.default_rng(261101)
        v = rng.normal(size=(2, 3, 6, 4))
        g = v.swapaxes(-2, -1) @ v
        target = rng.random(2)
        w = rng.dirichlet(np.ones(4), 3)
        _, bound = run.certificate(g, target, w, 0.48)
        mixtures = rng.dirichlet(np.ones(4), (1000, 3))
        all_gains = target - np.einsum("bgi,agij,bgj->ba", mixtures, g, mixtures)
        self.assertLessEqual(all_gains.min(1).max(), bound)
        w[0] *= 2
        with self.assertRaises(AssertionError):
            run.certificate(g, target, w, 0.48)

    def test_duplicate_and_empty(self):
        y = np.array([0.0, 1.0, 0.0])
        err = np.array([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0]]) - y[:, None]
        g = run.gram(err, np.array([0.25, 0.50, 0.25]), np.array([0, 0, 0]), 2)
        np.testing.assert_array_equal(g[1], 0.0)
        r = run.solve(np.stack([g, g]), np.array([0.5, 0.5]))
        self.assertAlmostEqual(r["lower"], 0.25)
        self.assertAlmostEqual(r["upper"], 0.25)

    def test_boundary_and_missing(self):
        x = np.zeros((4, 8))
        x[:, 2] = 1
        x[:, 7] = 1
        x[:, 3] = np.array([0, 0, 7, 8]) / 64
        keys = run.partitions(x, np.array([False, True, True, True]))
        np.testing.assert_array_equal(keys["early"], [0, 7, 7, 6])
        np.testing.assert_array_equal(keys["cross"], [0, 3, 3, 3])


if __name__ == "__main__":
    unittest.main()
