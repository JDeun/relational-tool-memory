import unittest

import numpy as np
import rtm_repair_agepairs_score as scoring


class HistoryGrade(unittest.TestCase):
    def test_known_s_is_never_a_competitor(self):
        tickets = np.zeros((2, 6, 7, 5, 64))
        tickets[:, 0, :, 3] = 0.7
        tickets[:, 2, :, 1] = 0.6
        tickets[:, :, :, 4] = 1
        pair = np.column_stack((np.arange(64) % 8, (np.arange(64) + 1) % 8))
        score = scoring.screen(tickets, pair)
        np.testing.assert_allclose(score["gap"], 0.1)
        np.testing.assert_allclose(score["leave"], 0.1)
        self.assertTrue(score["candidate"].all())
        tickets[:, 3, :, 3] = 0.8
        self.assertFalse(scoring.screen(tickets, pair)["candidate"].any())

    def test_uniform_prior_without_history(self):
        x = scoring.src.histories()
        s = scoring.src.SWITCH
        for k in range(len(s)):
            w = scoring.weights(k, x, s)
            self.assertEqual(w[1, 0], 1)
            self.assertEqual(w[4, 577 + k], 1)
            self.assertFalse(w[2, 16:].any())
            self.assertFalse(w[3, :16].any())
