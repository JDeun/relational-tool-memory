import unittest

import numpy as np
import rtm_repair_ruletrust_score as s


class Aggregate(unittest.TestCase):
    def test_inactive(self):
        c = np.full((16, 4, 2), 3)
        aligned = np.broadcast_to(np.arange(4)[None, :, None], c.shape)
        f = s.p.plans(c, aligned)
        x = s.integrate(f)
        np.testing.assert_allclose(x["law"][..., 0], 1)
        np.testing.assert_allclose(
            x["mix"][:, 0, :, :, 0], s.world().transpose(0, 2, 1)
        )
        self.assertFalse(x["edit"].any())

    def test_peer_counts(self):
        c = np.zeros((16, 4, 2), int)
        c[:4] = 1
        c[4:7] = 2
        c[7:10] = 3
        f = s.p.plans(c, c)
        law = s.peers(f)
        modes = f["bins"][law[0].argmax(1)]
        np.testing.assert_array_equal(
            modes[[0, 4, 7, 15]], [[3, 3], [4, 2], [4, 3], [4, 3]]
        )

    def test_gates(self):
        g = np.full((2, 12, 8, 4, 251), 0.5)
        g[..., 0, 5] = 0.54
        passed = np.array([True, False])
        y = s.gates(g, passed)
        self.assertTrue(y["internal"][0].all())
        self.assertFalse(y["trust"][1].any())
        self.assertTrue(y["trust"][0].all())
        g[..., 1, 5] = 0.54
        np.testing.assert_array_equal(s.gates(g, passed)["trust"][0], [False, True])
