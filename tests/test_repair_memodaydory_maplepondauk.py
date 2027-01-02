import unittest

import numpy as np
import rtm_repair_memodaydory_maplepondauk as x


class TestIntermediate(unittest.TestCase):
    def test_witness(self):
        states = []
        grid = x.utility.GRID
        for means in [(0.5, 0.3), (-0.1, 0.9)]:
            s = np.zeros_like(x.u.start())
            for i, m in enumerate(means, 1):
                s[1, i, 0] = np.array([1 - m, 1 + m]) / 4
            chan = np.full((2, 2), 0.5)
            q = np.maximum(grid, 1 - grid)
            first, mat = x.basis(s, [0] * 21, q, chan)
            self.assertAlmostEqual(first, 0)
            states.append((x.teacher(s, [0] * 21, q, chan), mat))
        self.assertGreater(states[0][0], 0)
        self.assertLess(states[1][0], 0)
        np.testing.assert_allclose(states[0][1][1], states[1][1][1], atol=1e-12)
        self.assertGreater(np.max(np.abs(states[0][1][0] - states[1][1][0])), 0.1)

    def test_actual(self):
        seed = 258766001
        params = x.fit(seed)
        self.assertEqual(params[3].shape, (2, 91))
        for k in (0, 5):
            d = x.validate(seed, k, *params)["diag"]
            self.assertEqual(d["eligible"], 22)
            self.assertEqual(d["split"], d["pwin"] + d["jwin"])
