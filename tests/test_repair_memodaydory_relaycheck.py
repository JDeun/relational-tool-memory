"""Reduced analytic fixtures for the relay matrix audit."""

import unittest
from math import sqrt

import numpy as np
from rtm_repair_memodaydory_relaycheck import _check, _row, verify


class RelayCheck(unittest.TestCase):
    def test_initial_direction_and_gate(self):
        # A and B are separated by 60 degrees, and no later updates occur.
        factor = sqrt(2 * (1 + 1e-6))
        base = np.array([-0.025, 0.025]) / factor
        projected = base + np.array([0.05 * sqrt(3) / 2, 0]) / factor
        raw = base + np.array([0.05, 0.025]) / factor
        for high in (0, 1):
            row = (-1, 1, high, 1, 1, 1, 0, 0)
            scores, rollback, excess = _row(row)
            expected = np.stack(
                [base, projected, raw, projected, projected, [1, 1], projected]
            )
            if not high:
                expected[[2, 3, 4, 6]] = base
                expected[5] = (-1, 1)
            np.testing.assert_allclose(rollback, base, atol=1e-15, rtol=0)
            np.testing.assert_allclose(scores, expected, atol=1e-15, rtol=0)
            self.assertLess(excess, 1e-14)

    def test_oblique_updates_and_rollback(self):
        factor = 0.05 / sqrt(2 * (1 + 1e-6))
        c = 0.25 / (1 + 1e-6)
        for steps in (1, 4):
            row = (-1, 1, 1, 1, 0, 0, steps, 2)
            scores, restored, excess = _row(row)
            shift = scores[4] - restored
            self.assertAlmostEqual(shift[0], factor * (0.98 * (1 - c)) ** steps)
            self.assertAlmostEqual(shift[1], 0)
            self.assertLess(scores[3, 1], restored[1])
            if steps == 1:
                self.assertAlmostEqual(scores[3, 1] - restored[1], -factor * 0.98 * c)
            self.assertLess(excess, 1e-14)
            self.assertTrue(
                _check([row], scores[:, None], restored[None])["reproduced"]
            )
            with self.assertRaises(ValueError):
                _check([row], scores[:, None], restored[None] + 0.01)
            scores[1, 0] += 0.01
            with self.assertRaises(ValueError):
                _check([row], scores[:, None], restored[None])

    def test_matching_observation_and_bad_layout(self):
        row = (1, -1, 1, 1, 2, 2, 4, 7)
        scores, clean, _ = _row(row)
        for arm in (0, 1, 2, 3, 4, 6):
            np.testing.assert_allclose(scores[arm], clean, atol=1e-15, rtol=0)
        np.testing.assert_array_equal(scores[5], [1, -1])
        with self.assertRaises(ValueError):
            verify({"rows": np.asarray([row], dtype=np.int64)})
