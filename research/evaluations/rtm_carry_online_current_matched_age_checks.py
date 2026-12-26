"""R2213–2216. Check training inputs and the extended adoption criteria."""

import unittest

import numpy as np
import rtm_carry_online_current_matched_age_score as score
import torch

trial = score.trial


class MatchedAge(unittest.TestCase):
    def test_align(self):
        x = np.zeros((1, 2, 5, 2, 8))
        use = np.array([[[0, 1, 1, 1, 1], [0, 0, 0, 0, 0]]], bool)
        x[0, 0, 1:, 1, 6] = np.arange(4) / 63
        x[0, 0, 1:, 1, 3] = [0.2, 0.4, 0.1, 0.2]
        x[0, 0, 1:, 0, 1] = 0.7
        a = trial.base.pairs(x, use)
        b = trial.pairs(x, use)
        torch.testing.assert_close(a[:, 0], b[:, 0])
        torch.testing.assert_close(b[:, 0, 1, 6], b[:, 1, 1, 6])
        torch.testing.assert_close(b[-1, 0], b[-1, 1])
        b[:, 1, 1, 6] = 0
        torch.testing.assert_close(a, b)

    def test_new_controls(self):
        rows = {
            k: {p: {"bounds": [1e-7, 0.1]} for p in ("all", "returnedRule")}
            for k in score.NAMES[1:]
        }
        rows["none"] = {k: {"mean": 0.0} for k in score.prior.prior.previous.PROTECT}
        self.assertTrue(all(score.gates(rows).values()))
        rows["arrivalInternal"]["returnedRule"]["bounds"][0] = 0
        self.assertFalse(score.gates(rows)["pairedReturn"])
        for k in score.ADDED:
            rows[k]["all"]["bounds"][0] = 0
            self.assertFalse(score.gates(rows)["paired"])
            rows[k]["all"]["bounds"][0] = 1e-7
