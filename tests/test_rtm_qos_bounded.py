import unittest

import numpy as np
import rtm_qos_direct as d
from rtm_qos_bounded import adjust, both


class TestBounded(unittest.TestCase):
    def test_scale_and_cap(self):
        a, b, ok, stats = adjust(
            np.array([1.0, np.nan, 6.0, 7.0, 5.0]),
            np.zeros(5),
            np.array([0.0001, 0.1, 3.0, 0.0, 1.0]),
        )
        self.assertEqual(ok.tolist(), [True, False, True, False, True])
        np.testing.assert_equal(a, [10000.0, 0.0, 2.0, 0.0, 5.0])
        np.testing.assert_equal(b, [4.0, 0.0, 3.0, 0.0, 4.0])
        self.assertEqual(
            stats, {"usable": 3, "scale_bound": 2, "residual_bound": 2, "changed": 3}
        )

    def test_repeat_base(self):
        gen = np.random.default_rng(223)
        h = gen.normal(size=(20, 12, 12))
        h[:3, :, 4:] *= 1e-5
        pos = d.choose(h)
        obs = gen.normal(size=(20, 2))
        obs[0] = np.nan
        base = d.predict(h, pos, obs)
        x, y, m = both(h, pos, obs)
        self.assertGreater(m["changed"], 0)
        for k in x:
            np.testing.assert_equal(x[k], base[k])
            np.testing.assert_equal(y[k][0], base[k][0])
            self.assertLess(abs(y[k]).max(), 100.0)
