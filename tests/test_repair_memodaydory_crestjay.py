import unittest

import numpy as np
import rtm_repair_memodaydory_crestjay as r


class Direction(unittest.TestCase):
    def test_margins(self):
        p = np.array([0.82, 0.46, 0.72, 0.62, 0.2, 0.5, 0.3])
        for i in (0, 1):
            z, own = r.table(p, i)
            d = r.s.exact(p)
            expected = 2 * d[i + 1] / d[0]
            if i:
                expected = expected.T
            np.testing.assert_allclose(
                z.sum(2), expected[np.ix_(r.h.REP, r.h.REP)], atol=1.0e-12
            )
            self.assertEqual(own.shape, (32, 3))

    def test_direction(self):
        p = np.array([0.71, 0.51, 0.76, 0.45, 0.2, 0.5, 0.3])
        base = r.s.rule(p)
        x = r.assess(r.s.exact(p), *base, base)
        self.assertEqual(x[3:], [0.0] * 4)
