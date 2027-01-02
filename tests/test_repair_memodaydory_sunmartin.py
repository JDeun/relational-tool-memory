import unittest

import numpy as np
import rtm_repair_memodaydory_sunmartin as s


class Pair(unittest.TestCase):
    def test_even(self):
        self.assertEqual(len(set(s.K)), 32)
        np.testing.assert_array_equal(s.K, s.K[::-1])

    def test_rank(self):
        a = np.arange(1024).reshape(32, 32)
        np.testing.assert_allclose(s.approx(a, 2), a, atol=1.0e-10)
