"""R2424. Direction includes abstentions in the denominator, and uses path weights."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_port_score as score


class Agreement(unittest.TestCase):
    def test_neither(self):
        a = np.full((2, 9), 0.5)
        self.assertIsNone(score.direction(a, a)["agreement"])

    def test_exact_threshold_and_weights(self):
        a = np.array([[0.45, 0.55, 0.55, 0.5, 0.54, 0.5, 0.5, 0.5, 0.5]])
        b = np.array([[0.45, 0.45, 0.5, 0.55, 0.46, 0.5, 0.5, 0.5, 0.5]])
        d = score.direction(a, b)
        self.assertEqual(d["bothSame"], 0.5)
        self.assertEqual(d["active"], 0.5 + 3 / 16)
        self.assertEqual(d["opposite"], 1 / 16)
        self.assertEqual(d["oneOnly"], 2 / 16)
        self.assertEqual(d["agreement"], 8 / 11)
        self.assertEqual(d, score.direction(b, a))

    def test_invalid(self):
        with self.assertRaises(AssertionError):
            score.direction(np.zeros((1, 9)), np.full((1, 9), np.nan))


if __name__ == "__main__":
    unittest.main()
