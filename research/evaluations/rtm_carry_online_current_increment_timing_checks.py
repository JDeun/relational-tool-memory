"""R3098. Verify observation boundaries and weighted withholding on known data."""

import unittest

import numpy as np
import rtm_carry_online_current_increment_timing as timing


class Timing(unittest.TestCase):
    def test_partition(self):
        steps = np.array([[1, 2, 5, 7], [1, 2, 3, 4]])
        stop = np.zeros((2, 9), int)
        stop[1] = 3
        flips = np.zeros_like(stop)
        flips[:, 0] = 4
        parts = timing.partition(steps, stop, flips, np.full_like(stop, 2))
        np.testing.assert_array_equal(parts.argmax(0)[0, 0, :7], [0, 0, 0, 2, 2, 4, 4])
        np.testing.assert_array_equal(
            parts.argmax(0)[1, 1, :8], [0, 0, 0, 0, 0, 0, 1, 1]
        )
        delta = (~parts[0]).astype(float)
        mask = np.zeros((2, 64), bool)
        mask[0, 3:6] = True
        result = timing.component(delta, parts, mask)
        self.assertAlmostEqual(result["hold"], 2 / 3)
        self.assertAlmostEqual(result["late"], 1 / 3)
        self.assertAlmostEqual(result["early"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
