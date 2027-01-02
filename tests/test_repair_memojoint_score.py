import unittest

import numpy as np
import rtm_repair_memojoint_score as s


class ScoreTest(unittest.TestCase):
    def test_extreme(self):
        m = np.zeros((2, 32, 2, 2, 2, 2, 6))
        m[..., 0] = [1, -1]
        m[..., 1] = [-1, 1]
        m[..., 2] = 1
        m[..., 3] = -1
        z = {"methods": np.asarray(s.p.METHODS), "votes": s.p.choose(m), "margin": m}
        result = s.evaluate(z)
        for k, value in (
            ("better", 512),
            ("worse", 0),
            ("opposed", 512),
            ("small", 0),
            ("distance", 1),
            ("valid", True),
        ):
            np.testing.assert_array_equal(result[k], value)
        z["margin"][..., 1] = 0
        with self.assertRaises(ValueError):
            s.evaluate(z)

    def test_tie(self):
        m = np.zeros((2, 32, 2, 2, 2, 2, 6))
        m[..., 0] = [1e-5, -1e-5]
        y = s.evaluate(
            {"methods": np.asarray(s.p.METHODS), "votes": s.p.choose(m), "margin": m}
        )
        for k, val in (
            ("small", 512),
            ("better", 256),
            ("distance", 0.5),
            ("opposed", 0),
        ):
            np.testing.assert_array_equal(y[k], val)
