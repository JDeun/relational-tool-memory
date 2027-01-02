import unittest

import numpy as np
import rtm_repair_memodaydory_brownsnipe as g


class Changes(unittest.TestCase):
    def test_neutral(self):
        rng = np.random.default_rng(110599001)
        p = rng.dirichlet(np.ones(35), 16)
        l = np.full_like(p, 1 / 16)
        np.testing.assert_allclose(g.risk(p, l, 0.16), 0.16)
        np.testing.assert_allclose(
            g.scan(np.diag(p[0]), l, (0.5, 0.5), 0.16)[2], 0.0, atol=1e-12
        )

    def test_order(self):
        rng = np.random.default_rng(110599002)
        l = rng.uniform(0.02, 0.1, (64, 35))
        s = np.eye(35) / 35

        def probe():
            return g.scan(s, l, (0.8, 0.5), 0.08)[0]

        p = probe()
        l[20, 22] *= 3
        np.testing.assert_array_equal(p[:21], probe()[:21])
        self.assertGreater(abs(p[21] - probe()[21]).max(), 1e-6)
