import unittest

import numpy as np
import rtm_repair_keycluster_score as s


class Counts(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(s.tail(np.zeros(32, int)), 2**32)
        self.assertEqual(s.tail(np.ones(32, int)), 1)
        self.assertEqual(s.tail(-np.ones(32, int)), 2**32)
        self.assertEqual(s.tail(np.r_[1, -1, np.zeros(30, int)]), 3 * 2**30)

    def test_holm(self):
        np.testing.assert_allclose(
            s.holm(np.array([0.6, 0.015, 0.01, 0.3])), [0.6, 0.045, 0.04, 0.6]
        )
