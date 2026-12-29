import unittest

import numpy as np
import rtm_repair_memodaydory_shalerobin as h


class Evidence(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(h.solve([]), 0.25)
        self.assertEqual(h.solve([-0.3, 0.3]), 0.25)
        self.assertEqual(h.solve([1.0] * 10), 0.75)
        self.assertEqual(h.solve([-1.0] * 10), 0.0)
        self.assertEqual(len(set(h.ARMS)), 36)

    def test_slope(self):
        p = np.array([0.1, 0.3, 0.4, 0.2])
        z = np.array([3.0, 1.0, 2.0, 0.5])
        a = h.predictive(1, p, z, p)
        r = [
            h.decode(
                h.transfer(h.base.encode(p), (np.ones(4), p, rate, (1, 1.0), True))
            )
            @ z
            for rate in (0.25, 0.0, 0.75)
        ]
        np.testing.assert_allclose(np.array(r) / r[0], [1, 1 - 0.25 * a, 1 + 0.5 * a])

    def test_interior(self):
        s = np.array([0.2, -0.1, 0.7])
        a = h.solve(s)
        self.assertAlmostEqual((s / (1 + (a - 0.25) * s)).sum(), 4 * (a - 0.25))
        self.assertGreater(a, 0.25)
        self.assertAlmostEqual(h.solve([0.5]), 0.25 + (-1 + np.sqrt(1.25)))

    def test_fixed_modes(self):
        w = np.array([0.1, 0.33, 0.43, 0.14])
        z = np.array([1.0, 0.9, 1.0, 2.0])
        for mode, dose in zip(("memory", "plain", "legacy"), h.LEVELS, strict=True):
            t = h.base.encode(w)
            p = h.base.next_odds(t, (z, w, 0.2, (1, 1.0), mode))
            np.testing.assert_allclose(h.transfer(t, (z, w, dose, (1, 1.0), True)), p)
        self.assertIs(h.Bank, h.build.__globals__["Bank"])
