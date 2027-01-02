import unittest

import numpy as np
import rtm_repair_forwardhalf_policy as p


class Priority(unittest.TestCase):
    def test_exact(self):
        a = p.allocation()
        self.assertTrue((a >= 0).all() and (a <= 1).all())
        for n in range(17):
            x = n * a[1, max(0, n - 1)] + (16 - n) * a[0, min(15, n)]
            np.testing.assert_allclose(x, 8, atol=1e-12)

    def test_blind(self):
        d = p.io.load(p.src.DEST, p.PINS[7369])
        a, h, r = (d[k] for k in ("anchor", "historyExample", "receipt"))
        got = p.conflict(a, h, r)
        np.testing.assert_array_equal(got, np.tile([False, False, True, True], (16, 1)))
        r[0::2] *= -1
        np.testing.assert_array_equal(p.conflict(a, h, r), ~got)
        h[0, 1] = h[2, 1]
        with self.assertRaises(ValueError):
            p.conflict(a, h, r)
