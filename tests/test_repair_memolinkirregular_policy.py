import unittest

import numpy as np
import rtm_repair_memolinkirregular_policy as p


class Variation(unittest.TestCase):
    def test_profile(self):
        direction, bounds, rates = p.schedule(seed=101)
        self.assertTrue((abs(bounds - np.array([64, 128, 192])) <= 24).all())
        for side, end, path in zip(
            direction, bounds, rates.reshape(32, 256), strict=True
        ):
            for piece, rate in zip(np.split(path, end), [1, 4, 7, 1], strict=True):
                np.testing.assert_array_equal(piece, 8 - rate if side else rate)

    def test_matched(self):
        a, b = [p.world(s, seed=101) for s in (True, False)]
        for x, y in zip(a[0][:3], b[0][:3], strict=True):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a[1], b[1])
        self.assertTrue((a[3] != b[3]).any())
