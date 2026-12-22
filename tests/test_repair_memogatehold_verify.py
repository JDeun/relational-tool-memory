import unittest

import numpy as np
import rtm_repair_memogatehold_verify as v


class Proof(unittest.TestCase):
    def test_thresholds(self):
        g = np.full((2, 16, 5, 2, 19), 0.55)
        g[:, :, :, 0, 0] = 0.60
        g[0, :, :, 1, 0] = 0.53
        y = v.metrics(g, np.array([True, False]))
        np.testing.assert_array_equal(y["signal"], True)
        np.testing.assert_array_equal(y["keep"], [False, True])
        np.testing.assert_array_equal(y["superior"], False)

    def test_top_bound(self):
        r = [
            {
                "control": np.zeros((3, 2, 120, 4)),
                "maskedControl": np.zeros((2, 3, 2, 120, 4)),
            }
            for _ in range(2)
        ]
        for i, n in enumerate((6, 7)):
            r[i]["maskedControl"][0, :, :, 0:n, 3] = 1
            r[i]["maskedControl"][1, :, :, 3 : 3 + n, 3] = 1
        out = v.controls(r)
        np.testing.assert_array_equal(out["preserved"], [True, False])
        np.testing.assert_allclose(out["maxChanged"][:, 0, 0], [9 / 120, 10 / 120])
