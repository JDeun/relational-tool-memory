import unittest

import numpy as np
import rtm_repair_axis_verify as v


class TestAxis(unittest.TestCase):
    def test_select(self):
        score = np.array([[[[-2.0, 0.25, 2.0]]]])
        x = v.plan.select(
            score, np.array([[[0.5]]]), np.array([0, 1, 2]), np.array([0.0, 0.5, 1.0])
        )
        np.testing.assert_equal(
            x[0, 0, :, 0],
            np.array([[False, True, True], [False, False, True], [False, True, True]]),
        )

    def test_mask(self):
        mask = np.arange(128) % 4 == np.arange(4)[:, None]
        w = np.zeros((2, 6, 128), int)
        w[:, 1::2] = 1
        prior = np.full((2, 6, 4, 128, 3), 1 / 3)
        np.testing.assert_allclose(v.risk.mass.joint(prior, mask, w), 0.125)

    def test_floor(self):
        normal = np.array([[0, 0.5], [0.25, 0.25]])
        weights = np.array([[[[0.0, 0.0, 0.75], [0.0, 0.0, 0.0]]]])
        choices = np.zeros((1, 1, 1, 2, 3), bool)
        floor, extra, cost = v.risk.costs(normal, weights, choices)
        np.testing.assert_allclose(floor, 0.035 + 0.75 * 0.25)
        np.testing.assert_allclose(extra[..., 2], 0.375)
        np.testing.assert_allclose(cost, 0.035 + 0.75 * 0.75)
