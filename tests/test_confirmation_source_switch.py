import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_switch as trial


class SwitchTest(unittest.TestCase):
    def test_selection_axes_and_ties(self):
        scores = np.arange(2 * 3 * 4 * 5 * 17 * 3).reshape(2, 3, 4, 5, 17, 3)
        x = np.broadcast_to(
            np.array([0.5, 1.5, 2.5, 3.5, 16.0]) / 16, (2, 3, 4, 3, 7, 5, 5)
        )
        idx, a = trial.choose(scores, x)
        np.testing.assert_array_equal(idx[1, 2, 3, 1, 5, 4], [0, 2, 2, 4, 16])
        self.assertEqual(a.shape, (*x.shape, 3))
        for i in (0, 1):
            for b in (1, 3):
                for k in (0, 4):
                    np.testing.assert_array_equal(
                        a[i, 1, b, 2, 5, k], scores[i, 1, b, k, [0, 2, 2, 4, 16]]
                    )

    def test_same_repetition_and_guarded_only(self):
        v = np.full((3, 4, 4, 3, 64, 7, 2, 3), 0.25)
        idx = np.zeros(v.shape[:-1], int)
        base = np.full((3, 4, 4, 3), 0.25)
        v[..., 0, 0, :2] = 0.24
        v[0, 0, 0, -1, :4, 0, 0, 1] = 0.252
        v[0, 1, 1, -1, 4, 0, 0, 0] = 0.252
        d, m = trial.summarize(v, idx, base, base)
        self.assertFalse(d["transfer"])
        self.assertEqual(d["counts"][0][-1][0], [64, 59, 59, 59])
        self.assertEqual(d["counts"][0][-1][1], [0, 64, 0, 0])
        self.assertTrue(m["both"][1, :, :, 0, 0].all())
        v[0, 1, 1, -1, 4, 0, 0, 0] = 0.24
        v[0, :, :, -1, 5, 6, 0, 0] = 0.24
        d, _ = trial.summarize(v, idx, base, base)
        self.assertTrue(d["transfer"])
        self.assertFalse(d["unique"])
