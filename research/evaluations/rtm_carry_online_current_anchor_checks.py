"""Check the anchored threshold, evidence attribution and cost placement."""

import unittest

import numpy as np
import rtm_carry_online_current_anchor_gap as gap
import torch


class Anchor(unittest.TestCase):
    def test_baseline(self):
        fit = gap.trial.run.fit
        x = torch.zeros((3, 2, 8), dtype=torch.float64)
        x[:, 0, 5] = torch.tensor([0.125, 0.25, 0.5])
        x[:, 1, 7] = torch.tensor([0.5, 0.125, 0.125])
        s = torch.zeros(3)
        self.assertEqual(fit.choose(fit.logits(x, s, 0.25, True)).item(), 1)
        self.assertEqual(fit.choose(fit.logits(x, s, 0.25)).item(), 0)

    def test_contribution(self):
        delta = np.zeros((1, 9, 64))
        choice = np.full((1, 9), -1)
        start = np.full((1, 9), 64)
        flips = np.zeros((1, 9), int)
        flips[0, 1:3] = [1, 2]
        start[0, :4] = [0, 0, 0, 63]
        choice[0, :4] = 0
        delta[0, :3, 2] = [1, 2, 4]
        parts = gap.split(delta, choice, start, flips)
        for name, expected in (
            ("clean_confirmed", 0.5),
            ("corrupt_corrected", 0.125),
            ("corrupt_confirmed", 0.25),
            ("brier", 0.875),
            ("cost", -0.6875 * gap.review.PRICE),
        ):
            self.assertAlmostEqual(parts[name].sum(), expected)
        self.assertEqual(parts["cost"][0, 63], -gap.review.PRICE / 16)
        delta[0, 0, 1] = 0.1
        with self.assertRaises(AssertionError):
            gap.split(delta, choice, start, flips)
