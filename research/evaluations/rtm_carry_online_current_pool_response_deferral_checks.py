"""Timing checks for deferring verified records."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_deferral as study


class Deferral(unittest.TestCase):
    def test_clock(self):
        b = np.zeros(4)
        original = np.array([0, 0.5, 0.1, 0.4])
        active = np.arange(4) >= 1
        live = np.arange(4) >= 2
        for wrong in (True, False):
            keep, wait, match = study.decide(
                original, b, active, np.asarray(wrong), live
            )
            np.testing.assert_array_equal(keep, original)
            np.testing.assert_array_equal(wait, [0, 0, 0.1, 0.4])
            np.testing.assert_array_equal(match, keep if wrong else wait)
            self.assertEqual(match[0], b[0])
            np.testing.assert_array_equal(
                study.decide(
                    original, b, active, np.asarray(wrong), np.zeros_like(live)
                )[:, :2],
                np.stack([keep, wait, match])[:, :2],
            )

    def test_partition(self):
        idx = np.arange(6)
        wrong = (idx == 2) | (idx == 4)
        parts = study.partition(idx == 5, idx > 0, wrong, idx >= 3)
        np.testing.assert_array_equal(parts, np.eye(6))
        with self.assertRaises(AssertionError):
            study.partition(idx == 1, idx > 0, wrong, idx >= 3)
        with self.assertRaises(AssertionError):
            study.partition(idx == 4, idx > 0, wrong, idx >= 3)


if __name__ == "__main__":
    unittest.main()
