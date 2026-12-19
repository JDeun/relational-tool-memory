import unittest

import numpy as np
import rtm_carry_online_budget_stream_refit as fit


class RefitTests(unittest.TestCase):
    def test_zero_path_becomes_live(self):
        h = np.array([0, 1, 0])
        b = np.array([0, 0, 1])
        panel = np.array([[[0.0, 1.0], [0.5, 0.5]], [[0.7, 0.3], [0.0, 1.0]]])
        mass = np.broadcast_to([0.1, 0.6, 0.3], (2, 2, 3))
        both = fit.allocate(panel, mass, h, b)
        self.assertEqual(both.shape, (2, 3, 3))
        np.testing.assert_allclose(both.sum(1), panel[:, h, b])
        np.testing.assert_array_equal(both[0, :, 0], 0)
        np.testing.assert_allclose(both[1, :, 0], [0.07, 0.42, 0.21])
        with self.assertRaises(ValueError):
            fit.allocate(-panel, mass, h, b)

    def test_training_error(self):
        rng = np.random.default_rng(5313)
        k = rng.integers(24, size=37)
        direct, fixed, y, w = rng.random((4, 37))
        stats = fit.prior.moments(k, direct, fixed, y, w)[None]
        before = rng.random((1, 24))
        after = fit.pooled(stats)

        def loss(t):
            return w @ ((fixed + t[0, k] * (direct - fixed) - y) ** 2)

        self.assertAlmostEqual(
            fit.benefit(stats, before, after)[0], loss(before) - loss(after)
        )
        np.testing.assert_array_equal(fit.benefit(stats, after, after), [0])
