"""Check direction convention, boundary cases, and projection invariance."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_direction as method


class Direction(unittest.TestCase):
    def test_identified(self):
        a = np.array([[0.5, 0, 0, 0], [0, 0, 0.5, 0]])
        d, errors = method.verify(a, np.array([0.25, 0, 0.25, 0]))
        np.testing.assert_array_equal(d, [-0.5, 0, 0.5, 0])
        np.testing.assert_array_equal(errors, 0)

    def test_degenerate(self):
        a = np.array(
            [
                [[0.5, 0.5, 0, 0], [0, 0, 0, 0]],
                [[0, 0, 0, 0], [0, 1, 0, 0]],
                [[0.25, 0.25, 0, 0], [0.25, 0.25, 0, 0]],
            ]
        )
        with np.errstate(all="raise"):
            d, _ = method.verify(a, np.zeros((3, 4)))
            np.testing.assert_array_equal(d, 0)

    def test_common_shift(self):
        rng = np.random.default_rng(2363)
        a = rng.dirichlet(np.ones(8), size=128).reshape(128, 2, 4)
        d, _ = method.verify(a, method.info.value(a))
        scores = rng.normal(size=d.shape)
        np.testing.assert_allclose(
            (d * scores).sum(-1), (d * (scores + 10)).sum(-1), atol=1e-13, rtol=0
        )

    def test_malformed(self):
        for mass in (-0.1, 0.1, np.nan):
            with self.assertRaises(AssertionError):
                method.direction(np.array([[mass, 0, 0, 0], [0, 1, 0, 0]]))
