import unittest

import numpy as np
import rtm_repair_retake_policy as p


class Rules(unittest.TestCase):
    def test_edits(self):
        x = np.array([True, True, False, False])
        c = np.array([0.5, 0.8, 0.5, 0.8])
        np.testing.assert_array_equal(
            p.rules(x, c), [[0, 0, 1], [0, 0, 0], [1, 1, 1], [0, 1, 0]]
        )

    def test_boundary(self):
        c = np.array([0.75 - 1e-12, 0.75 - 1.1e-12, 0.75])
        x = np.zeros(3, bool)
        np.testing.assert_array_equal(p.rules(x, c)[:, 0], [0, 1, 0])
        with self.assertRaises(ValueError):
            p.rules(x, c + 1)
