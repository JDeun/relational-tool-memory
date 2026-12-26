import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_span as m


class SpanTest(unittest.TestCase):
    def test_direction(self):
        a = np.array([0.5, 0.6, 0.7, 0.1])
        u = np.array([0.4, 0.7, 0.2, 0.3])
        v = np.array([0.6, 0.3, 0.2, 0.4])
        x, z = m.span(a, u, v, np.array([2.0, 3.0, 100.0, -1.0]))
        np.testing.assert_allclose(x, [0.6, 0.3, 0.7, 0.1])
        np.testing.assert_allclose(z, [0.9, 0, 0.7, 0])
        np.testing.assert_array_equal(m.span(a, v, u, 0.0)[0], a)

    def test_symmetry(self):
        rng = np.random.default_rng(5524)
        a = rng.random((3, 10))
        u, v = rng.random((2, 10))
        t = rng.normal(size=a.shape)
        left = m.span(a, u, v, t)[0]
        np.testing.assert_allclose(left, m.span(a, v, u, -t)[0])
        self.assertTrue((left <= np.maximum(a, np.maximum(u, v))).all())
        self.assertTrue((left >= np.minimum(a, np.minimum(u, v))).all())

    def test_odds(self):
        w = np.array([-1000.0, 0.0, 1000.0])
        np.testing.assert_allclose(m.blend(0.2, 0.8, w), [0.2, 0.5, 0.8])
        with self.assertRaises(ValueError):
            m.blend(0.2, 0.8, np.array([np.nan]))
        with self.assertRaises(ValueError):
            m.span(0.0, 0.4, 1.1, 0.0)
