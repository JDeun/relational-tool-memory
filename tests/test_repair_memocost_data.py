import unittest

import numpy as np
import rtm_repair_memocost_data as d


class SamplingTest(unittest.TestCase):
    def test_assignment(self):
        a = d.design()
        self.assertEqual(len(set(map(tuple, a[:, 1:]))), 32)
        self.assertTrue((a[:16, 1:].sum(0) == 8).all())
        self.assertTrue((a[16:, 1:].sum(0) == 8).all())

    def test_match(self):
        ids = d.displays()
        self.assertEqual(ids.shape, (32, 5, 2))
        self.assertTrue((ids[..., 1] == ids[..., 0] + 1).all())
        for row, ix in zip(d.design(), ids, strict=True):
            i, l, m, k, s, _w = row
            self.assertEqual((i, l, m, k, s, 0), tuple(d.prior.ROWS[ix[0, 0] - 384]))
            for n, base, z in [(1, 1408, k), (2, 1664, m)]:
                self.assertEqual(
                    (i, l, z, 0), np.unravel_index(ix[n, 0] - base, (32, 2, 2, 2))
                )
            for u in (0, 1):
                self.assertEqual(
                    (i, l, m, k, u, 0),
                    np.unravel_index(ix[3 + u, 0] - 1920, (32, 2, 2, 2, 2, 2)),
                )
