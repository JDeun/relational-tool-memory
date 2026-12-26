import unittest

import numpy as np

from research.runtime.rtm_delayed_posterior import RATES, posterior


class TestPosterior(unittest.TestCase):
    def test_causal(self):
        t = [[0.99, 0.01], [0.23, 0.77]]
        x = np.tile([16, 0], (2, 6, 1))
        x[1, 3] = [12, 4]
        z = posterior(x, t)
        np.testing.assert_array_equal(z[0, :4], z[1, :4])
        self.assertGreater(z[1, 4] @ RATES, z[0, 4] @ RATES)
        np.testing.assert_allclose(z.sum(-1), 1)
        np.testing.assert_allclose(posterior(x, t, 1), 1 / len(RATES))

    def test_exact_update(self):
        t = np.array([[0.8, 0.1, 0.09, 0.01], [0.2, 0.2, 0.3, 0.3]])
        x = np.array([[[10, 2, 3, 1], [16, 0, 0, 0]]])
        smooth = t * (1 - 1e-6) + 1e-6 / 4
        probs = RATES[:, None] * smooth[1] + (1 - RATES[:, None]) * smooth[0]
        w = (probs ** x[0, 0]).prod(1)
        np.testing.assert_allclose(posterior(x, t, 0)[0, 1], w / w.sum(), atol=1e-15)
        np.testing.assert_allclose(
            posterior(x, t)[0, 1], 0.875 * w / w.sum() + 0.125 / len(RATES)
        )

    def test_impossible_event(self):
        x = np.tile([0, 16], (3, 16, 1))
        np.testing.assert_allclose(posterior(x, [[1, 0], [1, 0]]), 1 / len(RATES))

    def test_fail_closed(self):
        for x in ([[[15, 0]]], [[[17, -1]]], [[[15.5, 0.5]]]):
            with self.assertRaises(ValueError):
                posterior(x, [[1, 0], [0, 1]])
        with self.assertRaises(ValueError):
            posterior([[[8, 8]]], [[0, 0], [1, 0]])
