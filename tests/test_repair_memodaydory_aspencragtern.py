import unittest

import numpy as np
import rtm_repair_memodaydory_aspencragtern as x


class TestGeometry(unittest.TestCase):
    def test_curve(self):
        seed = 260166001
        params = x.fit(seed)
        counts, data, _ = params
        ref = x.utility.table(x.d.b.training(seed, counts), counts)
        for key, (curve, three, channels) in data.items():
            np.testing.assert_allclose(three, ref[key], atol=1e-12, rtol=0)
            self.assertEqual(channels.shape, (192, 2, 2))
            np.testing.assert_allclose(channels.sum(1), 1)
            self.assertTrue(np.all(three >= curve - 1e-12))
        for k in (0, 7):
            row = x.compare(seed, k, *params, x.ARMS, x.choose, "full")
            self.assertEqual(row["diag"]["live"], 23)

    def test_free_probe(self):
        grid = x.GRID
        allowed = np.maximum(grid, 1 - grid)
        union = np.maximum(allowed, 1.0)
        self.assertEqual(union[0], union[32])
        self.assertAlmostEqual(allowed[0] - allowed[32], 0.5)
