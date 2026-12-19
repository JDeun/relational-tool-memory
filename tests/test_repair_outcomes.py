import unittest

import numpy as np
import rtm_carry_online_budget_repair_outcomes as trial


class TestOutcomes(unittest.TestCase):
    def test_expected_losses(self):
        rng = np.random.default_rng(17)
        p = rng.random((3, 2, 4, 7))
        g = -((1 - p) ** 2)
        probability = rng.random((5, 4, 7, 3))
        direction = rng.integers(1, 3, probability.shape)
        delta, hit = trial.differences(g, probability, direction)
        for (m, h, b, r), a in np.ndenumerate(probability):
            to = (r + direction[m, h, b, r]) % 3
            expected = (1 - a) * g[r, :, h, b] + a * g[to, :, h, b] - g[r, :, h, b]
            np.testing.assert_allclose(delta[r, m, :, h, b], expected, atol=1e-14)
            self.assertAlmostEqual(hit[r, m, h, b], a * (int(to == 0) - int(r == 0)))
        np.testing.assert_allclose(delta[:, 5], g[0] - g)
        np.testing.assert_array_equal(delta[:, 6], 0)

    def test_harmful_inverse(self):
        gain = np.array([0.0, 0.1, -0.2]).reshape(3, 1, 1, 1)
        p = np.ones((1, 1, 1, 3))
        move = np.full_like(p, 2, dtype=int)
        diff, hit = trial.differences(gain, p, move)
        self.assertEqual(hit[1].item(), 1.0)
        self.assertAlmostEqual(diff[1, 0].item(), -0.1)
