import unittest

import numpy as np
import rtm_repair_memodaydory_garnetcrow as g


class Commitment(unittest.TestCase):
    def test_limit(self):
        rng = np.random.default_rng(79999011)
        dev = g.c.draw(rng, 24, 7)
        plan = g.fixed(24, 0, 5)
        a, b = [g.execute(dev, plan, p) for p in (0.9, 0.65)]
        self.assertTrue(
            all(np.array_equal(u, v) for u, v in zip(a[:3], b[:3], strict=True))
        )
        self.assertTrue(np.array_equal(b[3], np.where(b[3] == 0, 0, a[3])))

    def test_hidden(self):
        rng = np.random.default_rng(79999012)
        dev = g.c.draw(rng, 16, 10)
        q = g.fixed(16, 1, 7)
        v = dev.w.sensor.copy()
        v[:, 7, 1:3] *= -1
        alt = dev._replace(w=dev.w._replace(sensor=v))
        np.testing.assert_array_equal(g.execute(dev, q, 0.9), g.execute(alt, q, 0.9))
