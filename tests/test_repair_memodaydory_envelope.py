"""A row-level convex score mixture cannot escape unanimous errors."""

import unittest

import numpy as np
from rtm_repair_memodaydory_envelope import ceiling


class SignCeiling(unittest.TestCase):
    def test_endpoints_and_zero(self):
        x = np.array([[1.0, 0.0, -1.0, 0.0, -1.0], [-1.0, 0.0, -1.0, 1.0, 0.0]])
        truth = np.array([True, True, True, False, False])
        result = ceiling(x, truth, [0, 1])
        self.assertEqual(result["miss"], [1, 2])
        self.assertEqual(result["upper"], 3)
        for w in np.linspace(0, 1, 21):
            self.assertLessEqual(np.sum(((w * x[0] + (1 - w) * x[1]) > 0) == truth), 3)

    def test_invalid(self):
        x = np.ones((2, 3))
        y = np.ones(3, bool)
        for subset in ([], [-1], [2]):
            with self.assertRaises(ValueError):
                ceiling(x, y, subset)
        with self.assertRaises(ValueError):
            ceiling(x * np.nan, y, [0])
