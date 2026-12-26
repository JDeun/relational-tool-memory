"""R1134. Check abstention and the distinction between movement and proximity."""

import unittest

import numpy as np
import rtm_record_withdraw_direction as trial


class Withdrawal(unittest.TestCase):
    def test_overshoot(self):
        s = np.array([0.4, -0.2, 0.0, 0.1, 0.1, 0.25])
        d = np.array([0.1, -0.2, -0.3, 0.0, -0.1, 0.125])
        other = np.array([0.2, 0.2, 0.2, 0.2, 0.2, -0.1])
        q = trial.decisions(s, d, other)
        np.testing.assert_array_equal(q["toward"], [1, 1, 0, 0, 0, 1])
        np.testing.assert_array_equal(q["closer"], [0, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(q["away"], [0, 0, 0, 0, 1, 0])
        np.testing.assert_array_equal(q["filter"], [1, 0, 0, 1, 1, 0])

    def test_exact_endpoint_and_reversal(self):
        rng = np.random.default_rng(1134)
        a, z, c, d = rng.random((4, 4096))
        ref = trial.decisions(c - z, a - z, d - z)
        flip = trial.decisions((1 - c) - (1 - z), (1 - a) - (1 - z), (1 - d) - (1 - z))
        np.testing.assert_array_equal(ref["closer"], abs(c - a) < abs(z - a))
        for k, mask in ref.items():
            np.testing.assert_array_equal(mask, flip[k])
            self.assertFalse(trial.decisions(np.zeros_like(c), a - z, d - z)[k].any())
        self.assertFalse((ref["closer"] & ~ref["toward"]).any())
