"""A known cause cannot alter completed spans or make an impossible cause likely."""

import unittest

import numpy as np
import rtm_carry_oracle as trial


class CauseChecks(unittest.TestCase):
    def test_unchanged_failed_support_and_completed(self):
        live = np.zeros((3, 2, 3, 3, 2))
        live[1, 0, 1, 1] = [0.1, 0.1]
        live[2, 0, 1, 1] = [0.12, 0.0]
        live[2, 1, 1, 1] = [0.0, 0.08]
        live[2, 0, 1, 2] = [0.02, 0.08]
        live[2, 1, 1, 2] = [0.2, 0.05]
        live[2, 1, 2, 2] = [0.0, 0.05]
        idle = np.array([[0.5, 0.5], [0.4, 0.4], [0.2, 0.2]])
        pred = trial.force(idle, live)
        # At the last step .33 is fixed. Only .35 of the mass can move.
        expected = [[0.5] * 3, [0.5] * 3, [0.46, 0.33 + 0.35 * 0.8, 0.33 + 0.35 * 0.2]]
        np.testing.assert_allclose(pred, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            trial.force(idle, live[:, ::-1]), pred[:, [0, 2, 1]], atol=1e-12, rtol=0
        )
