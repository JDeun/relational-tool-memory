"""Opportunity selection and negative controls."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_opportunity as study


class Opportunity(unittest.TestCase):
    def test_partition(self):
        rng = np.random.default_rng(3050)
        stop = np.array([0, 1, 2, 3])
        p = rng.random((4, 2, 4, 6))
        out = study.split(p, stop)
        b, v, c, f, g, h, j = out.transpose(2, 0, 1, 3)
        for left, right, target in ((f, g, v), (h, j, c)):
            np.testing.assert_array_equal(left[:3], target[:3])
            np.testing.assert_array_equal(left[3], b[3])
            np.testing.assert_array_equal(right[:3], b[:3])
            np.testing.assert_array_equal(right[3], target[3])
            np.testing.assert_allclose(left**2 + right**2, target**2 + b**2)

    def test_no_anticipation(self):
        p = np.full((1, 2, 4, 6), 0.42)
        p[:, :, :3, 4:] = 0.7
        a, b = (study.split(p, np.array([t])) for t in (0, 3))
        np.testing.assert_array_equal(a[..., :4], b[..., :4])
        self.assertTrue((a[..., 4:] != b[..., 4:]).any())


if __name__ == "__main__":
    unittest.main()
