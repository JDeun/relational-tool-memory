import unittest

import numpy as np
import rtm_repair_memosingle_policy as p


class TestUseful(unittest.TestCase):
    def test_tie(self):
        m = np.ones((32, 2, 8))
        m[0, 0, 1:4] = [-1.0, 1.0 - 0.5e-12, -1.01]
        m[0, 1, 5] = 1.1
        v = p.select(m)
        np.testing.assert_array_equal(v[0, :4, 0], [1, 1, 1, 2])
        np.testing.assert_array_equal(v[0, :, 5], 0)
        np.testing.assert_array_equal(v, p.select(-m))
        np.testing.assert_array_equal(v, 2 - p.select(m[:, ::-1]).transpose(0, 2, 1))

    def test_validation(self):
        with self.assertRaises(ValueError):
            p.select(np.full((32, 2, 8), np.nan))
