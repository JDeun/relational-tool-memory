import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_profile_score as study


class TestProfileScore(unittest.TestCase):
    def test_scores(self):
        y = np.arange(32) % 2
        data = np.full((3, 4, 2, 5, 10, 32), 0.5)
        data[:, :, 0, :, 0] = y
        data[:, 3, 1, :, 0] = study.cost.controls(y)[1]
        d, s = study.summarize(data, y)
        self.assertEqual(s.shape, (3, 4, 12, 5, 32, 2, 4))
        self.assertTrue(all(d["stable"]) and all(d["improves"]) and all(d["unique"]))
        self.assertTrue(
            np.allclose(np.asarray(d["mean"])[:, 3, 0], np.asarray(d["mean"])[:, 0, -1])
        )
        data[1, 3, 0, 2, 0, 0] = 1.0
        self.assertEqual(study.summarize(data, y)[0]["stable"], [True, False, True])

    def test_axis_guards(self):
        with self.assertRaises(ValueError):
            study.summarize(np.zeros((3, 4, 2, 5, 32, 10)), np.arange(32) % 2)
        with self.assertRaises(ValueError):
            study.summarize(np.full((3, 4, 2, 5, 10, 32), np.nan), np.arange(32) % 2)

    def test_tied_direct(self):
        y = np.arange(32) % 2
        data = np.full((3, 4, 2, 5, 10, 32), 0.5)
        d, _ = study.summarize(data, y)
        self.assertFalse(any(d["stable"]) or any(d["improves"]) or any(d["unique"]))
