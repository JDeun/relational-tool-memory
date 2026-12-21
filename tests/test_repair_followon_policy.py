import unittest

import numpy as np
import rtm_repair_followon_policy as p


class Extension(unittest.TestCase):
    def test_state_order(self):
        self.assertEqual(len(p.METHODS), 55)
        rng = np.random.default_rng(7144)
        x = rng.normal(size=(40, 128, 2, 2))
        group = np.repeat(np.arange(8), 16)
        x[[34, 35, 39]] = x[19]
        x[34, group == 2] = x[20, group == 2]
        u = rng.normal(size=128)
        z, r, l, e = p.extend(x, group, u)
        np.testing.assert_array_equal(e, 0)
        m = p.base.margin(x)
        np.testing.assert_array_equal(
            z[4:], m[36] + u * np.array([1, 4, 16, 64])[:, None]
        )
        np.testing.assert_array_equal(r, p.base.vote(m[19:27]))
        np.testing.assert_array_equal(l, p.base.vote(m[[3, *range(27, 34)]]))
        x[34, 0, 0, 0] += 12
        self.assertGreater(p.extend(x, group, u)[3][0], 11.99)
        with self.assertRaises(ValueError):
            p.extend(x[:39], group, u)
