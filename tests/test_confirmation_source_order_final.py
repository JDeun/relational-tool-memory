import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_final as s


class TestFinal(unittest.TestCase):
    def test_mass(self):
        old = np.array([[7, 3], [10, 8], [1, 5], [1, 3]])
        current = np.array([8, 10, 9, 2])
        label = np.array([[7, 8], [10, 1], [9, 9], [1, 2]])
        p = np.array([[0.0, 1.0], [0.4, 0.4], [0.5, 0.5], [0.0, 0.0]])[
            :, None, None, None, :
        ]
        loss, top = s.sparse_score(p, old, current, label)
        np.testing.assert_allclose(
            loss[:, 0, 0, 0], [0.0, 0.76, 0.5, 1.0], rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            top[:, 0, 0, 0], [1.0, 0.5, 0.0, 0.5], rtol=0, atol=1e-14
        )

    def test_shape(self):
        with self.assertRaises(ValueError):
            s.sparse_score(np.zeros(3), np.zeros((3, 2)), np.zeros(3), np.zeros((3, 2)))

    def test_duplicate_support(self):
        p = np.full((10, 2, 3, 2, 2), 0.33)
        old = np.zeros((10, 2), int)
        score, acc = s.sparse_score(p, old, np.zeros(10, int), old)
        np.testing.assert_allclose(score, 0, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(acc, 1)
