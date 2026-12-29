import unittest

import numpy as np
import rtm_repair_memodaydory_paleharborrobin as i


class Boundary(unittest.TestCase):
    def test_move(self):
        rng = np.random.default_rng(175956001)
        parts = rng.random((2, 14, 5))
        v = rng.random(14)
        np.testing.assert_allclose(
            i.shift(parts[1], parts, v), i.c.mix(parts, (v, 1 - v))
        )

    def test_no_change(self):
        v = np.eye(3)
        np.testing.assert_array_equal(i.shift(v, (v, v), np.arange(3)), v)

    def test_trial(self):
        trained = i.c.fit(175956002)
        params = i.calibrate(175956002, trained, 128)
        for k in range(8):
            i.trial(175956101 + k, k, trained, params, 64)
