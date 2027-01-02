import unittest

import numpy as np
import rtm_repair_writevalue_policy as p
from rtm_repair_writevalue_check import rebuild


class Routing(unittest.TestCase):
    def test_order_and_ties(self):
        rng = np.random.default_rng(7234)
        b = rng.standard_normal((3, 12, 2))
        d, a, c = rng.random((3, 4, 8))
        d = d * 2 - 1
        actual = p.choose(d, a, c, b)
        np.testing.assert_array_equal(actual, rebuild(-d, -a, c, b))
        np.testing.assert_array_equal(
            actual[:, ::-1], p.choose(d[::-1], a[::-1], c[::-1], b)
        )
        b.fill(0.0)
        b[0, 0, 1] = -1e-12
        b[1, 0, 1] = -2e-12
        b[2, 0] = -2e-12
        np.testing.assert_array_equal(p.choose(d, a, c, b)[:, 0, 0], [2, 1, 0])

    def test_development_lock(self):
        b = p.coefficients()
        self.assertTrue((b[:, 1, 1:6] == 0).all())
        self.assertTrue((b[:, 2, 6:] == 0).all())
