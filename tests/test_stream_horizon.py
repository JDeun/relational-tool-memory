import unittest

import numpy as np
import rtm_carry_online_budget_stream_horizon as m


class Horizon(unittest.TestCase):
    def test_tradeoff(self):
        x = np.array([[[[0.5, 0.25, 0.25, 0.25]]]])
        p = np.stack([np.zeros_like(x), x])
        w, s = m.decide(p, np.array([[[61, 57, 61, 61]]]))
        np.testing.assert_array_equal(w[0].ravel(), [0, 1, 0.5, 0.5])
        np.testing.assert_array_equal(w[1].ravel(), [1, 0, 0.5, 0.5])
        np.testing.assert_allclose(s[0].ravel(), [0.5, 3, 0.25, 0.5, 3 / 16])
        self.assertEqual(s[1, ..., 3].item(), 1)

    def test_linear_differs(self):
        x = np.array([[[[0.5, 0.25]]]])
        p = np.stack([np.zeros_like(x), x])
        w, _ = m.decide(p, np.array([[[61, 59]]]))
        np.testing.assert_array_equal(w[:, 0, 0, 0, 0], [1, 1, 0, 0, 0.5])

    def test_bad_inputs(self):
        for t in (62, -1, 0.5):
            with self.assertRaises(ValueError):
                m.decide(np.zeros((2, 1, 1, 1, 2)), np.full((1, 1, 2), t))
        with self.assertRaises(ValueError):
            m.decide(np.full((2, 1, 1, 1, 2), np.nan), np.ones((1, 1, 2), int))
