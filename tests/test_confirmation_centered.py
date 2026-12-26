import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_centered as c


class TestCenter(unittest.TestCase):
    def test_zero_effect(self):
        p, q, b = np.random.default_rng(5494).random((3, 31))
        np.testing.assert_array_equal(c.inputs(p, q, b, b)[1], p)
        np.testing.assert_allclose(c.inputs(p, q, p, b)[1], b, atol=1e-15)

    def test_ranges(self):
        x = np.array([0.0, 1.0])
        np.testing.assert_array_equal(c.inputs(x, x, 1 - x, x)[1], x)

    def test_cells(self):
        p = np.full(4, 0.5)
        q = np.full(4, 0.75)
        v = np.array([1, 1, 0, 0])
        alt = np.array([1, 0, 1, 0])
        np.testing.assert_array_equal(c.partition(p, q, q, v, alt), np.arange(4))
