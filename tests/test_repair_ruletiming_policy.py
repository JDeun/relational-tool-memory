import unittest

import numpy as np
import rtm_repair_ruletiming_policy as p


class Timing(unittest.TestCase):
    def test_inactive(self):
        c = np.full((16, 4, 2), 3)
        before = np.broadcast_to(np.arange(4)[None, :, None], c.shape)
        old = p.trust.p.plans(c, before)
        f = p.controls({**old, **p.once.p.restrict(old)})
        self.assertFalse(f["rates"].any())
        np.testing.assert_allclose(f["shuffled"], f["mix"], atol=1e-12, rtol=0)

    def test_ties(self):
        g = np.ones((2, 12, 8, 5, 251))
        g[:, :, :, 4, 249] += 1e-14
        g[1, :, :, 4, 250] += 1e-6
        np.testing.assert_array_equal(p.select(g), [6, 250])

    def test_random_timing(self):
        d = p.io.load(p.fresh.src.DEST, p.PINS[7354])
        blind = {k: d[k] for k in ("historyExample", "probes", "receipt", "observed")}
        y = p.controls(p.fresh.plans(blind))
        np.testing.assert_allclose(y["shuffled"].sum(2), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            y["edit"].mean(0), y["volume"].mean(0), atol=1e-12, rtol=0
        )
