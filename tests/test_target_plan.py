"""Synthetic tests for matched-count targeting and precommitted reliability."""

import unittest

import numpy as np
import rtm_target_plan as plan
import rtm_target_score as score


class TargetTests(unittest.TestCase):
    @staticmethod
    def axes():
        return np.ones((3, 96, 2))

    def test_conflict_in_either_axis(self):
        for axis in range(2):
            x = self.axes()
            x[2, 0, axis] = -0.5
            v = plan.decide(x, 0.5, 0.875, 0.8, 8)
            self.assertFalse(v["agree"][0])
            self.assertTrue(v["agree"][1:].all())
            np.testing.assert_array_equal(v["sender"][0], v["sender"][4])
            np.testing.assert_array_equal(v["sender"][0, :, 0], np.full(4, 0.5))
            np.testing.assert_array_equal(
                v["decisions"][0, :, 1:], v["decisions"][1, :, 1:]
            )

    def test_sign_and_confidence(self):
        x = self.axes()
        x[:, :, 0] *= -1
        x[:, 2, 1] = 0
        v = plan.decide(x, 0.6, 6 / 7, 0.8, 8)
        y = v["sender"]
        np.testing.assert_allclose(
            y[0, :, 0], 0.5 - (6 / 7 - 0.5) * (2 * plan.d.policy.Q - 1)
        )
        np.testing.assert_array_equal(y[:, :, 2], 0.5)
        np.testing.assert_allclose(y[3], y[7])
        np.testing.assert_allclose(y[3], y[8])
        x[1, 4, 1] = np.nan
        with self.assertRaises(ValueError):
            plan.decide(x, 0.6, 6 / 7, 0.8, 8)

    def test_random_expectation_and_ties(self):
        costs = np.ones((2, 2, 9, 3, 24)) * 0.5
        freq = np.zeros((*costs.shape, 4))
        mask = np.ones((2, 2, 24), dtype=bool)
        mask[0, :, 0] = False
        costs[0, :, [0, 2], :, 0] = 0.25
        v = {"pair": costs, "freq": freq, "agree": mask}
        result = score.analyze(v)
        np.testing.assert_array_equal(result["tail"], [[1, 576], [1, 1]])
        np.testing.assert_allclose(result["cost"][0, 9], 0.5 - 0.25 / 576)
        self.assertFalse(result["keep"].any())
        v["pair"][1, 0, 0, 1, 1] = 1
        with self.assertRaises(AssertionError):
            score.analyze(v)

    def test_order(self):
        np.testing.assert_array_equal(np.sort(plan.mix()), np.arange(96))
        np.testing.assert_array_equal(np.sort(plan.text.order()), np.arange(192))
