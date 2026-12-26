"""Check evidence sign counts and the frozen paired verification representation."""

import unittest

import numpy as np
import rtm_trust_cause_reply_score as score
import torch


class ReplyEvidence(unittest.TestCase):
    def test_zero_cases_separate(self):
        z = np.full((8, 5, 4, 2), 0.125)
        d = np.array([1.0, -1.0, 0.0, 0.0, 1.0])
        move = np.array([0.05, 0.05, -0.05, 0.0, 0.0])
        z[0, :, 1, 1] += move
        z[0, :, 2, 1] -= move
        counts = score.directions(z, d)
        self.assertEqual(counts["nonzero"], 3)
        self.assertEqual(
            counts["counts"]["internal"],
            {"same": 1, "reverse": 1, "abstain": 1, "moveWithZeroDelta": 1},
        )

    def test_held_only_prior_changes(self):
        fit = score.fit
        with np.load(fit.last.net.PATH, allow_pickle=False) as f:
            current = torch.from_numpy(f["joint"][-1].reshape(-1, 8)) / 2
        x = torch.cat((torch.zeros_like(current), current), dim=1)
        result = fit.transform(x)
        self.assertTrue(torch.equal(result[:, 8:], current))
        with np.load(fit.last.PATH, allow_pickle=False) as f:
            before = torch.from_numpy(f["latest"].ravel() < 0)
            alt = torch.from_numpy(f["without"].reshape(-1, 8))
        self.assertTrue(torch.equal(result[before, :8], current[before]))
        self.assertTrue(torch.equal(result[~before, :8] * 2, alt[~before]))
        x[0, 8] += 0.01
        with self.assertRaises(AssertionError):
            fit.transform(x)
