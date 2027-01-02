import unittest

import numpy as np
import rtm_repair_forwardrisk_score as s


class Panel(unittest.TestCase):
    def test_sizes(self):
        panel = s.panels()
        self.assertEqual(len(set(map(tuple, panel))), 51)
        self.assertFalse(set(panel[:, 0]) & set(s.p.calibrate()[:, 0]))
        np.testing.assert_allclose(panel[-6:, :2].sum(1), 1)

    def test_loss(self):
        g = np.full((2, 45, 8, 10), 0.5)
        g[..., 4] = 0.53
        g[:, :, 0, 2] = 0.45
        f = s.decisions(g, np.array([True, False]))
        np.testing.assert_array_equal(f["priority"], [True, False])
        g[:, 1, :, 1] = 0.55
        self.assertFalse(s.decisions(g, np.ones(2, bool))["priority"].any())
