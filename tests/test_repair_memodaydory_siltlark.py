import unittest

import numpy as np
import rtm_repair_memodaydory_siltlark as t


class Risk(unittest.TestCase):
    def test_weighted(self):
        r, _ = t.c.wire(np.random.default_rng(87116), 5)
        part = int(r[1][0]) & -int(r[1][0])
        z, keys, weights = t.weighted(r, part)
        w = np.zeros_like(z)
        for h in t.c.candidates(r)[0]:
            for k, v in zip(keys, weights, strict=True):
                for j in range(8):
                    a, b = t.c.simulator(r, (h, k), j)
                    w[j, np.arange(6), t.c.READ[a], b] += v
        np.testing.assert_array_equal(z, w)

    def test_plain(self):
        r, _ = t.c.wire(np.random.default_rng(87117), 6)
        np.testing.assert_array_equal(t.weighted(r, 0)[0], t.g.r.small(r))
