import unittest

import numpy as np
import rtm_repair_memoreviseprobe_policy as p


class Tests(unittest.TestCase):
    def test_equal(self):
        a = np.ones((64, 2, 2, 2, 2))
        x = p.select(a)
        np.testing.assert_allclose(x[..., 0], x[..., 1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(x[..., 5], x[..., 6])
        a[..., 1] = 0
        np.testing.assert_allclose(p.select(a)[..., 0], 1)

    def test_bound(self):
        np.testing.assert_array_equal(
            p.prefer(np.array([1e-10, 2e-10, -2e-10])), [0.5, 1, 0]
        )
