"""Arrival references must keep the episode fixed and use no future relation."""

import unittest

import numpy as np
import rtm_carry_online_current_arrival_score as score


class Arrival(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((1, 3, 4, 2, 8))
        self.use = np.array([[[0, 1, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]]], bool)
        self.x[0, 0, 1:, 1, 6] = np.arange(3) / 63
        self.x[0, 0, 1:, 1, 3] = [0.3, 0.1, 0.5]
        self.x[0, 1, 3, 1, 3] = 0.6

    def test_reference(self):
        x = score.trial.pairs(self.x, self.use).numpy()
        np.testing.assert_array_equal(x[:, 0], self.x[self.use])
        np.testing.assert_array_equal(x[:, 1, 1, 3], [0.3, 0.3, 0.3, 0.6])
        self.x[0, 0, 3, 1, 3] = -0.6
        y = score.trial.pairs(self.x, self.use).numpy()
        np.testing.assert_array_equal(x[:, 1], y[:, 1])
        np.testing.assert_array_equal(x[:2], y[:2])

    def test_reject_wrong_time_or_episode(self):
        self.x[0, 0, 2, 0, 1] = 1
        with self.assertRaises(AssertionError):
            score.trial.pairs(self.x, self.use)
        self.x[0, 0, 2, 0, 1] = 0
        self.x[0, 0, 1, 1, 6] = 1
        with self.assertRaises(AssertionError):
            score.trial.pairs(self.x, self.use)
        self.x[0, 0, 1, 1, 6] = 0
        self.use[0, 0, 2] = False
        with self.assertRaises(AssertionError):
            score.trial.pairs(self.x, self.use)

    def test_path_weights(self):
        possible = np.ones((1, 9, 1), bool)
        s = np.zeros_like(possible, float)
        s[0, 0] = 0.1
        s[0, 1] = -0.3
        s[0, 2] = 1e-14
        w = score.review.select.WEIGHT
        r = score.movement(s, possible)
        self.assertAlmostEqual(r["amplified"], w[0])
        self.assertAlmostEqual(r["attenuated"], w[1])

    def test_controls(self):
        rows = {
            k: {name: {"bounds": [1e-7, 0.1]} for name in ("all", "returnedRule")}
            for k in score.NAMES[1:]
        }
        rows["none"] = {k: {"mean": 0.0} for k in score.prior.previous.PROTECT}
        self.assertTrue(all(score.gates(rows).values()))
        for k in (*score.OLD, "scalar", "soft"):
            rows[k]["all"]["bounds"][0] = 0.0
            self.assertFalse(score.gates(rows)["extra"])
            rows[k]["all"]["bounds"][0] = 1e-7
