import unittest
from copy import deepcopy

import numpy as np
import rtm_carry_online_budget_confirmation_alternative_score as score
import torch


class AlternativeScore(unittest.TestCase):
    def test_match_before_original(self):
        idx = np.array([[0, 1, 1], [0, 2, 1]])
        match = np.array([1, 0, 1])
        old = np.array([4, 4])
        score.check_binding(idx, old[match], match, match[idx], old)
        with self.assertRaises(AssertionError):
            score.check_binding(idx, old[match], match, 1 - match[idx], old)
        with self.assertRaises(ValueError):
            score.check_binding(idx, old[match], match - 1, match[idx], old)

    def test_read_budget_and_restore(self):
        x = torch.arange(3 * 2 * 16).reshape(3, 2, 16)
        actual = [(x + i, x + 10 + i) for i in range(5)]
        match = np.array([0, 0, 1])
        other = [x[:, match] + 20 + i for i in range(4)]
        pairs = score.join(other, actual, match)
        for i in range(4):
            self.assertTrue(torch.equal(pairs[i][0], other[i]))
            self.assertTrue(torch.equal(pairs[i][1], actual[i][1][:, match]))
        self.assertTrue(torch.equal(pairs[4][0], x[:, match]))
        self.assertIs(pairs[4][1], pairs[0][1])
        with self.assertRaises(ValueError):
            score.join(other[:3], actual, match)

    def test_only_cause_can_move(self):
        ref = torch.zeros(3, 4, 54, dtype=torch.float64)
        x = ref.clone()
        x[..., 10:13] = 0.3
        score.Study.validate_raw(x, ref)
        with self.assertRaises(AssertionError):
            score.m.Study.validate_raw(x, ref)
        x[..., 14] = 0.01
        with self.assertRaises(AssertionError):
            score.Study.validate_raw(x, ref)
        x[..., 14] = 0
        x[..., 26:29] = 0.5
        with self.assertRaises(AssertionError):
            score.Study.validate_raw(x, ref)

    def test_historical_peak_and_equal_endpoints(self):
        a = {
            "guards": np.zeros((2, 2, 2, 6, 12)),
            "blocks": np.zeros((4, 2, 2, 2, 4, 12)),
            "means": [5, 2, 3, 1],
            "errors": {},
            "pass": True,
        }
        b = deepcopy(a)
        a["guards"][1, 0, 1, 1, 0] = 2.0
        score.compare(a, b, {"means": [6], "thresholdExcludingTarget": 4}, 1)
        self.assertEqual(a["faultChange"], 0.25)
        self.assertFalse(a["pass"])
        b["blocks"][0, 1, 0, 1, 1, -3] = 0.01
        with self.assertRaises(AssertionError):
            score.compare(a, b, {"means": [1], "thresholdExcludingTarget": 5}, 1)
