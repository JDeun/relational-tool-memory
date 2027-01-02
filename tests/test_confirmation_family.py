import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_family as study


class FamilyTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((2, 4, 4, 2, 2, 2, 26))
        k = np.arange(4)[None, None, :, None, None, None]
        self.x[..., 8] = k + 2
        self.x[..., 25] = 2
        self.x[..., 15] = 7
        self.x[..., 0] = k + 4
        self.x[..., 4] = 5

    def test_omit(self):
        metrics = study.examine(self.x)["metrics"]
        np.testing.assert_allclose(
            metrics["smallUse"]["without"][0][1], [2, 5 / 3, 4 / 3, 1]
        )
        np.testing.assert_allclose(metrics["remainingUse"]["family"], 4)
        np.testing.assert_allclose(metrics["vsUnsplitMatched"]["mean"], -1.5)

    def test_preaverage(self):
        self.x[0, 0, 2, 0, 0, 1, 7] = 1e-8
        self.x[0, 1, 2, 0, 0, 1, 7] = -1e-8
        with self.assertRaises(ValueError):
            study.examine(self.x)

    def test_axes(self):
        self.x[1, 3, 3, 1, 0, 1, 25] = 0.0
        diff = np.array(
            study.examine(self.x)["metrics"]["smallUse"]["family"]
        ) - np.arange(4)
        self.assertEqual(np.count_nonzero(diff), 1)
        self.assertAlmostEqual(diff[1, 1, 3], 2 / 16)

    def test_invalid(self):
        for y in (np.nan, 0.1):
            self.x[..., 20] = y
            with self.assertRaises(ValueError):
                study.examine(self.x)
        with self.assertRaises(ValueError):
            study.examine(self.x[0])
