import unittest

import numpy as np
import rtm_repair_memodaydory_stonepeakmerlin as t


class Envelope(unittest.TestCase):
    def test_knots(self):
        for b, s in (
            ([1.0, 0.0, 0.2, 0.2], [-1.0, 1.0, 0.0, 0.0]),
            ([1.0, 1.0, 0.0], [0.0, 0.0, 0.5]),
        ):
            b, s = map(np.asarray, (b, s))
            c, k, d = t.envelope(b, s)
            z = np.r_[0.0, c, 1.0]
            i = np.searchsorted(c, z)
            np.testing.assert_allclose(k[i] + d[i] * z, (b + z[:, None] * s).max(1))

    def test_tie(self):
        self.assertEqual(t.pick(np.array([[0.0], [1e-12]]))[0], 0)

    def test_equal(self):
        tr = t.c.fit(178756001)
        tab = t.compile_table(tr[1][2])
        for k in range(8):
            t.trial(178756101 + k, k, tr, tab, n=64)
