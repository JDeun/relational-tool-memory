"""Check prefix matching, duplicates and paired sign convention."""

import unittest

import numpy as np
import rtm_carry_transfer_twins_trial as study


class TwinsChecks(unittest.TestCase):
    def test_prior_selection(self):
        # The final bit is still in the future at times 3 and 4.
        paths = np.array([[0, 4, 12, 8]])
        steps = np.array([[0, 1, 3, 5]])
        slot = np.array([[[0, 1, 1, 1, 1, 0]] * 4])
        slot[0, 1:3, 4] = 2
        pairs, total = study.twins.pairs(paths, steps, slot)
        self.assertEqual(total, 4)
        np.testing.assert_array_equal(pairs, [[0, 3, 0, 2, 0, 1, 1, 1]])

    def test_shared_history_weighting(self):
        draws = np.array([[2, 1], [0, 3], [3, 0]])
        draws = np.pad(draws, ((0, 0), (0, 126)))
        ids = np.array([0, 0, 1])
        row = study.effect(ids, np.array([1.0, 1.0, -1.0]), draws)
        self.assertAlmostEqual(row["mean"], 1 / 3)
        self.assertEqual(row["valid"], 3)
        np.testing.assert_allclose(
            row["bounds"], np.quantile([0.6, -1, 1], [0.025, 0.975])
        )

    def test_intervention(self):
        pred = np.full((2, 1, 2, 2), 0.5)
        pred[0, 0, :, 1] = [0.75, 0.25]
        pair = np.array([[0, 1, 0, 1, 0, 1, 1, 0]])
        row = study.contrast(pred, np.ones((1, 2)), pair, np.ones((4, 128)), 0)
        self.assertAlmostEqual(row["difference"]["mean"], 0.5)
        pred[0, 0, 1, 0] = 0.3
        with self.assertRaises(AssertionError):
            study.contrast(pred, np.ones((1, 2)), pair, np.ones((4, 128)), 0)
