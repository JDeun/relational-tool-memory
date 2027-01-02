import unittest

import numpy as np
import rtm_repair_memointentnoise_policy as p


class Accept(unittest.TestCase):
    def test_cutoff(self):
        x = np.full((2, 64, 2, 2, 6), 0.5)
        y = p.decide(x)
        self.assertEqual(y.shape, (2, 64, 2, 2, 3, 2, 5, 6))
        a = y[0, 0, 0, 0, 0]
        np.testing.assert_array_equal(a[0, :, 0], [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(a[1, :, 0], [0, 1, 1, 1, 1])
        np.testing.assert_array_equal(a[1, :, 4], a[1, ::-1, 0])
        np.testing.assert_array_equal(p.decide(-x), y)
        np.testing.assert_array_equal(p.decide(x * 10), p.decide(x * 2))

    def test_uncertain(self):
        y = p.decide(np.zeros((2, 64, 2, 2, 6)))
        np.testing.assert_array_equal(y[..., 0], True)
        np.testing.assert_array_equal(y[..., 2], False)
