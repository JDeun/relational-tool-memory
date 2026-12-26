"""Ensure current confirmation is actionable and later ones cannot act early."""

import unittest

import numpy as np
import rtm_trust_sign_resets as resets


class ResetChecks(unittest.TestCase):
    def test_immediate_and_consecutive(self):
        flags = np.zeros(64, bool)
        flags[[15, 16, 17, 31, 47, 63]] = True
        self.assertEqual(
            list(resets.segments(flags, "expire")),
            [
                (16, 32, False),
                (32, 47, True),
                (47, 48, False),
                (48, 63, True),
                (63, 64, False),
            ],
        )
        self.assertEqual(
            list(resets.segments(flags, "reset")),
            [
                (16, 17, True),
                (17, 31, True),
                (31, 32, True),
                (32, 47, True),
                (47, 48, True),
                (48, 63, True),
                (63, 64, True),
            ],
        )

    def test_oracle(self):
        p = np.full((3, 1, 64), 0.5)
        p[0, :, 16:] = 0
        p[2, :, 16:] = 1
        y = np.zeros((1, 64))
        y[0, 24:32] = 1
        flags = np.zeros((1, 64), bool)
        flags[0, 24] = True
        out = resets.bounds(p, y, flags, 0.2)
        self.assertEqual(out["reset"]["brier"], 1 / 16)
        self.assertEqual(out["expire"]["brier"], 1 / 16 + 1 / 32)
        self.assertEqual(out["16"]["brier"], 1 / 8)
        self.assertEqual(out["reset"]["segments"], 4)
        self.assertEqual(out["expire"]["adjustable"], 40)
        self.assertEqual(out["reset"]["brier"], out["8"]["brier"])
