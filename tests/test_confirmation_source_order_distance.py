import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_distance as s


class TestDistance(unittest.TestCase):
    def test_directed(self):
        parts = np.array([3.0, 1.0, -0.3, 3.7])
        np.testing.assert_allclose(s.weights(parts), [2, 4])
        self.assertLess(s.exhaustive(parts, 4.0, 3), 1e-12)
        with self.assertRaises(ValueError):
            s.weights(np.array([1.0, np.nan, 0.0, 0.0]))

    def test_no_symmetry_assumption(self):
        d = s.weights(np.array([[[-1.0, -0.5, 0.8, -2.0]]])).reshape(1, 1, 1, 2)
        old = np.array([[[1, 0], [0, 0], [1, 1], [1, 0], [1, 1]]])
        link = s.compare(d, old)
        x = np.array([[2.8, 0.5], [0, 0.5]])
        expected = np.exp(x) / np.exp(x).sum(1, keepdims=True)
        np.testing.assert_allclose(link[0, 0, 0, 0], expected, rtol=0, atol=1e-12)

    def test_same_outputs(self):
        response = np.array([["", ""], ["", ""]])[None]
        old = np.zeros((1, 5, 2), int)
        now = np.array([[0, 1]])
        uniform = s.compare(np.ones((1, 1, 1, 2)), old)
        action = s.choose(old, now, uniform)
        np.testing.assert_array_equal(action, -1)
        a, b = s.forecasts(
            old, now, uniform, action, response, (("a", "b"), ("a", "b"))
        )
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(b, 0.25)
        old[:, [2, 4]] = 1
        confident = s.compare(np.full((1, 1, 1, 2), 10.0), old)
        action = s.choose(old, now, confident)
        np.testing.assert_array_equal(action.ravel(), [0, 1])
        with self.assertRaises(ValueError):
            s.forecasts(old, now, confident, action, response, (("a", "b"), ("a", "b")))
