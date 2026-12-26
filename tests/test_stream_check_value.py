import unittest

import numpy as np
import rtm_carry_online_budget_stream_check_value as m
import torch


class Learned(unittest.TestCase):
    def test_ridge(self):
        x = np.array([[2.0, 0], [-2.0, 0]])
        y = np.array([[1.0], [-1.0]])
        a, s = m.ridge(x, y)
        np.testing.assert_allclose(a, [[0.5 / 1.1, 0]])
        np.testing.assert_array_equal(s, [2, 1])
        np.testing.assert_allclose(a, m.ridge(-x, -y)[0])

    def test_features(self):
        t = torch.tensor
        a, b, h = t([0.75, 0.25]), t([0.25, 0.75]), t([2.0, 3.0])
        x = m.CheckValue(np.eye(9))(a, b, h).numpy()
        np.testing.assert_array_equal(x[0], [0.5, 2, 0.5, 0.25, -0.5, 1, 1, 0.5, -1])
        self.assertEqual(x[1, -1], 1.5)
        with self.assertRaises(ValueError):
            m.inputs(a, b, h - 2)

    def test_pairs(self):
        x = np.arange(16).reshape(2, 4, 2)
        np.testing.assert_array_equal(m.differences(x), np.full((4, 2), -2))

    def test_swapped(self):
        scores = np.array([0.0, 0.0, 1.0, 2.0])
        w = m.routes.fb.pairs.allocation(scores)
        np.testing.assert_array_equal(w, [0.5, 0.5, 0, 1])
        np.testing.assert_array_equal(
            w, m.routes.fb.pairs.allocation(scores[::-1])[::-1]
        )
